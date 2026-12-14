"""
Offline correctness checks (no network, no downloads):
  1. cached-feature text path == full IndoBERT path (tiny random BERT)
  2. batched GAT == original per-graph loop
  3. collate keeps graphs aligned with their articles when some have no graph
  4. first-degree pruning differs from the legacy no-op and keeps main entities
  5. significance.compare runs and detects a planted difference

    python -m revision.tests.test_offline
"""

import sys
import tempfile
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from revision.analysis.significance import compare  # noqa: E402
from revision.training.data import _batch_graphs, centrality_pruning, collate, first_degree_pruning, to_tensors  # noqa: E402
from revision.training.models import KAPALM  # noqa: E402


def tiny_bert_dir():
    from transformers import BertConfig, BertModel
    d = Path(tempfile.mkdtemp()) / "tiny-bert"
    cfg = BertConfig(vocab_size=100, hidden_size=48, num_hidden_layers=3, num_attention_heads=4,
                     intermediate_size=96, max_position_embeddings=64)
    torch.manual_seed(0)
    BertModel(cfg).save_pretrained(d)
    return str(d)


def cfg_for(model_dir, **kw):
    return {"model_name": model_dir, "hidden_dim": 48, "gat_heads": 8, "gat_dropout": 0.3,
            "classifier_dropout": 0.3, "num_labels": 2, "pool_heads": 4, **kw}  # tiny model: 12-dim fine branch


def test_feature_cache_equivalence(model_dir):
    from transformers import AutoModel
    bert = AutoModel.from_pretrained(model_dir).eval()
    ids = torch.randint(1, 100, (3, 20))
    mask = torch.ones(3, 20, dtype=torch.long)
    mask[1, 12:] = 0
    mask[2, 5:] = 0
    with torch.no_grad():
        full = bert(input_ids=ids, attention_mask=mask, output_hidden_states=True)
        cached_in = full.hidden_states[bert.config.num_hidden_layers - 1]
        m = KAPALM(cfg_for(model_dir, text_only=True), use_feature_cache=True).eval()
        text = m.encode_text({"hidden": cached_in.half(), "attention_mask": mask})
    ref = full.pooler_output
    err = (text - ref).abs().max().item()
    assert err < 5e-3, err  # fp16 storage of the cached input
    print(f"[ok] cached last-layer path matches full model (max abs err {err:.2e})")


def random_graph(n, seed):
    G = nx.gnm_random_graph(n, 2 * n, seed=seed)
    return to_tensors(G)


def test_batched_gat(model_dir):
    torch.manual_seed(0)
    m = KAPALM(cfg_for(model_dir), use_feature_cache=True).eval()
    graphs = [random_graph(n, s) for s, n in enumerate([5, 9, 3, 12])]
    batch = _batch_graphs(list(enumerate(graphs)))
    with torch.no_grad():
        pooled = m.coarse_gat(batch["x"], batch["edge_index"], batch["batch"], batch["num_graphs"])
        for i, (x, ei) in enumerate(graphs):  # original: one graph at a time
            single = m.coarse_gat(x, ei, torch.zeros(x.size(0), dtype=torch.long), 1).mean(0)
            assert torch.allclose(single, pooled[i], atol=1e-5)
    print("[ok] batched GAT == per-graph GAT")


def test_attentive_pooling(model_dir):
    from revision.training.models import AttentiveGraphPooling
    torch.manual_seed(0)
    pool = AttentiveGraphPooling(16, 16, heads=8).eval()
    sizes = [5, 1, 9, 3]
    h = torch.randn(sum(sizes), 16)
    batch = torch.cat([torch.full((n,), g) for g, n in enumerate(sizes)])
    with torch.no_grad():
        out = pool(h, batch, len(sizes))
        start = 0
        for g, n in enumerate(sizes):  # reference: one graph at a time, as AttentiveGraphPooling.forward did
            x = h[start:start + n]
            ref = x.squeeze(0) if n == 1 else pool.attention(x[None], x[None], x[None])[0][0].mean(0)
            assert torch.allclose(out[g], pool.linear(ref), atol=1e-5), g
            start += n
        mean_only = pool(h, batch, len(sizes), attentive=False)
    assert not torch.allclose(out, mean_only)
    # full model: gradients reach the attention weights; runs on the accelerator
    from revision import config as Cfg
    dev = Cfg.get_device()
    m = KAPALM(cfg_for(model_dir), use_feature_cache=True).to(dev).train()
    g = _batch_graphs([(0, random_graph(6, 1)), (2, random_graph(1, 2))])
    g = {k: v.to(dev) if torch.is_tensor(v) else v for k, v in g.items()}
    hidden = torch.randn(3, 7, 48).half().to(dev)
    batch_in = {"hidden": hidden, "attention_mask": torch.ones(3, 7, dtype=torch.long, device=dev),
                "coarse": g, "fine": g}
    m(batch_in).sum().backward()
    assert m.fine_pooling.attention.in_proj_weight.grad.abs().sum() > 0
    print(f"[ok] attentive pooling: batched == per-graph, single-node skip, gradients flow (device={dev})")


def test_collate_alignment():
    g1, g3 = random_graph(4, 1), random_graph(7, 3)
    items = [{"id": i, "label": 0, "hidden": torch.zeros(3, 8, dtype=torch.float16), "coarse": c, "fine": c}
             for i, c in enumerate([None, g1, None, g3])]
    b = collate(items)
    assert b["coarse"]["owner"].tolist() == [1, 3]
    assert b["coarse"]["x"].size(0) == 11
    print("[ok] collate keeps graph->article alignment with missing graphs")


def test_first_degree():
    G = nx.Graph()
    G.add_node("Q1", type="main_entity")
    G.add_node("interaction_node", type="interaction")
    G.add_edge("Q1", "interaction_node")
    for i in range(5):
        G.add_node(f"R{i}", type="relationship")
        G.add_node(f"V{i}", type="linked_entity")
        G.add_edge("Q1", f"R{i}")
        G.add_edge(f"R{i}", f"V{i}")
    coarse = centrality_pruning(G, 20)
    fine = first_degree_pruning(coarse)
    assert "Q1" in fine and all(f"R{i}" in fine for i in range(5)) and not any(f"V{i}" in fine for i in range(5))
    assert fine.number_of_nodes() < coarse.number_of_nodes()
    print(f"[ok] first-degree pruning: {coarse.number_of_nodes()} -> {fine.number_of_nodes()} nodes")


def test_kg_builder():
    from revision.kg_pipeline.s3_link import build_article_entities
    from revision.kg_pipeline.s4_build_graphs import build_entity_subgraph

    class StubClient:
        def get_enhanced_relationships(self, qid, max_relationships):
            rels = [{"property": f"http://www.wikidata.org/prop/direct/P{k}", "property_label": f"p{k}",
                     "value": f"http://www.wikidata.org/entity/Q{int(qid[1:]) * 10 + k}", "value_label": "x"}
                    for k in range(1, 4)]
            rels.append({"property": "http://www.wikidata.org/prop/direct/P569", "property_label": "born",
                         "value": "+1961-06-21T00:00:00Z", "value_label": "1961"})
            return rels[:max_relationships], True

        def basic_relationships(self, qid):
            return []

    g, st = build_entity_subgraph(StubClient(), "Q1")
    assert g.nodes["Q1"]["type"] == "main_entity"
    assert st["new_entity_nodes"][:2] == [3, 9] and st["literal_values"][0] == 1
    mentions = pd.DataFrame({"id": [7, 7, 7], "order": [0, 1, 2], "clean_word": ["jokowi", "jkw", "jokowi"],
                             "entity_group": ["PER", "PER", "PER"], "score": [0.9, 0.8, 0.95], "kept": True})
    (_, n_proc, ents), = build_article_entities(mentions, {"jokowi": "Joko Widodo", "jkw": "Joko Widodo"})
    assert n_proc == 2 and list(ents) == ["Joko Widodo"]  # original dict semantics: collision keeps last
    print(f"[ok] KG builder: {g.number_of_nodes()} nodes, hop stats {st['new_entity_nodes']}")


def test_length_grouped_sampler():
    from revision.training.data import LengthGroupedBatchSampler
    rng = np.random.default_rng(0)
    lengths = np.where(rng.random(5000) < 0.67, 512, rng.integers(12, 40, 5000))  # Malay vs headlines
    g = torch.Generator()

    def epoch(seed):
        g.manual_seed(seed)
        return list(LengthGroupedBatchSampler(lengths, 32, True, g))

    b1, b1_again, b2 = epoch(7), epoch(7), epoch(8)
    flat = sorted(i for b in b1 for i in b)
    assert flat == list(range(len(lengths))), "every article exactly once per epoch"
    assert b1 == b1_again and b1 != b2, "deterministic per seed, different across epochs"
    grouped = sum(len(b) * lengths[b].max() for b in map(np.array, b1))
    perm = rng.permutation(len(lengths))
    rand = sum(32 * lengths[perm[i:i + 32]].max() for i in range(0, len(perm), 32))
    print(f"[ok] length-grouped sampler: padded token slots {grouped / rand:.0%} of random batching")


def test_significance():
    rng = np.random.default_rng(0)
    n = 2000
    y = rng.integers(0, 2, n)

    def preds(acc, seed):
        r = np.random.default_rng(seed)
        p = np.where(r.random(n) < acc, y, 1 - y)
        return pd.DataFrame({"id": np.arange(n), "label": y, "pred": p, "prob_fake": p.astype(float)})

    A = {s: preds(0.93, s) for s in range(5)}
    B = {s: preds(0.90, 100 + s) for s in range(5)}
    Bsame = {s: preds(0.93, 200 + s) for s in range(5)}
    r = compare(A, B, n_boot=2000)
    r0 = compare(A, Bsame, n_boot=2000)
    assert r["hierarchical_bootstrap"]["p"] < 0.05 and r["mean_diff"] > 0
    print(f"[ok] significance: planted +3pt acc gap p={r['hierarchical_bootstrap']['p']:.4f}; "
          f"no gap p={r0['hierarchical_bootstrap']['p']:.3f}")


if __name__ == "__main__":
    d = tiny_bert_dir()
    test_feature_cache_equivalence(d)
    test_batched_gat(d)
    test_attentive_pooling(d)
    test_collate_alignment()
    test_first_degree()
    test_kg_builder()
    test_length_grouped_sampler()
    test_significance()
    print("all offline tests passed")
