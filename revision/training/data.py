"""
Data pipeline for the revision experiments: graph pruning -> PyG tensors (cached),
cached text features, and batching.

Graph processing follows GraphProcessor in the original training scripts
(degree-centrality top-N pruning, degree as the only node feature, undirected
edges, self-loops when a graph has no edges), with two fixes:

  * fine_mode='first_degree' (default): the fine-grained graph keeps the main
    entities of the centrality-pruned graph plus their first-degree neighbours,
    as described in the paper and as implemented in ablation_study/. The
    full-scale script called first_degree_pruning() with an empty entity list,
    which made it return the coarse graph unchanged; fine_mode='legacy'
    reproduces that behaviour.
  * collate keeps an explicit graph -> sample index. The original collate dropped
    articles without a graph and then relied on positional order, which would
    shift every later graph onto the wrong article. (It never triggered before
    because articles without a graph were removed from the dataset.)
    Articles without a graph are now kept and get zero graph vectors, so every
    model is evaluated on the same test articles.
"""

import json
import pickle
from multiprocessing import Pool
from pathlib import Path

import networkx as nx
import numpy as np
import torch
from torch.utils.data import Dataset
from tqdm import tqdm

from revision import config as C


# ------------------------------------------------------------------- graphs
def centrality_pruning(G, top_n):
    if top_n is None or G.number_of_nodes() <= top_n:
        return G.copy()
    centrality = nx.degree_centrality(G)
    top = sorted(centrality.items(), key=lambda x: x[1], reverse=True)[:top_n]
    return G.subgraph([n for n, _ in top]).copy()


def first_degree_pruning(G):
    entity_nodes = [n for n, a in G.nodes(data=True) if a.get("type") == "main_entity"]
    if not entity_nodes:
        return G.copy()
    keep = set(entity_nodes)
    for n in entity_nodes:
        keep.update(G.neighbors(n))
    return G.subgraph(keep).copy()


def to_tensors(G):
    nodes = list(G.nodes())
    if not nodes:
        return None
    idx = {n: i for i, n in enumerate(nodes)}
    x = torch.tensor([G.degree(n) for n in nodes], dtype=torch.float32).unsqueeze(1)
    edges = []
    for s, d in G.edges():
        edges.append((idx[s], idx[d]))
        edges.append((idx[d], idx[s]))
    if not edges:
        edges = [(i, i) for i in range(len(nodes))]
    return x, torch.tensor(edges, dtype=torch.long).t().contiguous()


def _process(args):
    path, top_n, fine_mode = args
    with open(path, "rb") as f:
        G = pickle.load(f)
    coarse = centrality_pruning(G, top_n)
    fine = first_degree_pruning(coarse) if fine_mode == "first_degree" else coarse.copy()
    return int(Path(path).stem.split("_", 1)[1]), to_tensors(coarse), to_tensors(fine), G.number_of_nodes()


def load_graph_tensors(variant, top_n, fine_mode, workers=8):
    """{article_id: (coarse, fine)} for all graphs of a variant, cached on disk."""
    tag = f"{variant}_top{top_n if top_n else 'all'}_{fine_mode}"
    cache = C.WORK_DIR / "graph_tensors" / f"{tag}.pt"
    if cache.exists():
        return torch.load(cache, weights_only=False)
    files = sorted((C.GRAPHS_DIR / variant).glob("graph_*.gpickle"))
    if not files:
        raise FileNotFoundError(f"no graphs in {C.GRAPHS_DIR / variant}; run the KG pipeline first")
    out = {}
    with Pool(workers) as pool:
        for aid, coarse, fine, n in tqdm(pool.imap_unordered(_process, [(str(f), top_n, fine_mode) for f in files],
                                                              chunksize=64), total=len(files), desc=f"graphs[{tag}]"):
            out[aid] = (coarse, fine)
    cache.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, cache)
    return out


# ------------------------------------------------------------- text features
class FeatureStore:
    """Cached frozen-layer IndoBERT outputs (see precompute_features.py)."""

    def __init__(self, directory):
        self.directory = Path(directory)
        meta = json.load(open(self.directory / "meta.json"))
        self.offsets = np.array(meta["offsets"], dtype=np.int64)
        self.shape = (meta["total_tokens"], meta["hidden_size"])
        self.meta = {k: v for k, v in meta.items() if k != "offsets"}
        self._mm = None  # opened lazily so DataLoader workers each get their own handle

    def get(self, article_id):
        if self._mm is None:
            self._mm = np.memmap(self.directory / "hidden.f16", dtype=np.float16, mode="r", shape=self.shape)
        a, b = self.offsets[article_id], self.offsets[article_id + 1]
        return torch.from_numpy(np.array(self._mm[a:b]))


class NewsDataset(Dataset):
    def __init__(self, df, graphs=None, features=None, tokenizer=None, max_len=512):
        self.ids = df["id"].to_numpy()
        self.labels = df["label"].to_numpy()
        self.texts = df["fulltext"].tolist()
        self.graphs = graphs
        self.features = features
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        aid = int(self.ids[i])
        item = {"id": aid, "label": int(self.labels[i])}
        if self.features is not None:
            item["hidden"] = self.features.get(aid)
        else:
            item["input_ids"] = torch.tensor(self.tokenizer(self.texts[i], truncation=True,
                                                            max_length=self.max_len)["input_ids"])
        coarse, fine = (None, None)
        if self.graphs is not None:
            coarse, fine = self.graphs.get(aid, (None, None))
        item["coarse"], item["fine"] = coarse, fine
        return item


class LengthGroupedBatchSampler(torch.utils.data.Sampler):
    """Batches of articles with similar token length (like Hugging Face `group_by_length`).

    The corpus mixes ~17-token Indonesian headlines with 512-token Malay articles, so
    random batches almost always pad everything to 512. Per epoch we shuffle all
    articles, cut the order into mega-batches of `batch_size * mega` articles, sort each
    mega-batch by length, split it into batches and shuffle the batch order. Batches
    stay random across epochs but contain similar lengths, roughly halving compute.
    With shuffle=False (evaluation) batches are simply taken in length order.
    """

    def __init__(self, lengths, batch_size, shuffle, generator=None, mega=50):
        self.lengths = np.asarray(lengths)
        self.batch_size, self.shuffle, self.generator, self.mega = batch_size, shuffle, generator, mega

    def __len__(self):
        return (len(self.lengths) + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        n, bs = len(self.lengths), self.batch_size
        if not self.shuffle:
            order = np.argsort(-self.lengths, kind="stable")
            yield from (order[i:i + bs].tolist() for i in range(0, n, bs))
            return
        perm = torch.randperm(n, generator=self.generator).numpy()
        batches = []
        for i in range(0, n, bs * self.mega):
            chunk = perm[i:i + bs * self.mega]
            chunk = chunk[np.argsort(-self.lengths[chunk], kind="stable")]
            batches += [chunk[j:j + bs].tolist() for j in range(0, len(chunk), bs)]
        for b in torch.randperm(len(batches), generator=self.generator).tolist():
            yield batches[b]


def _batch_graphs(graphs):
    """graphs: list of (sample_index, (x, edge_index)). Returns a disjoint-union batch."""
    if not graphs:
        return None
    xs, eis, batch, owner, offset = [], [], [], [], 0
    for g, (sample_idx, (x, ei)) in enumerate(graphs):
        xs.append(x)
        eis.append(ei + offset)
        batch.append(torch.full((x.size(0),), g, dtype=torch.long))
        owner.append(sample_idx)
        offset += x.size(0)
    return {"x": torch.cat(xs), "edge_index": torch.cat(eis, dim=1), "batch": torch.cat(batch),
            "owner": torch.tensor(owner, dtype=torch.long), "num_graphs": len(graphs)}


def collate(items, pad_token_id=0):
    out = {"ids": torch.tensor([it["id"] for it in items]),
           "labels": torch.tensor([it["label"] for it in items], dtype=torch.long)}
    if "hidden" in items[0]:
        L = max(it["hidden"].size(0) for it in items)
        H = items[0]["hidden"].size(1)
        hidden = torch.zeros(len(items), L, H, dtype=torch.float16)
        mask = torch.zeros(len(items), L, dtype=torch.long)
        for j, it in enumerate(items):
            n = it["hidden"].size(0)
            hidden[j, :n] = it["hidden"]
            mask[j, :n] = 1
        out["hidden"], out["attention_mask"] = hidden, mask
    else:
        L = max(it["input_ids"].size(0) for it in items)
        ids = torch.full((len(items), L), pad_token_id, dtype=torch.long)
        mask = torch.zeros(len(items), L, dtype=torch.long)
        for j, it in enumerate(items):
            n = it["input_ids"].size(0)
            ids[j, :n] = it["input_ids"]
            mask[j, :n] = 1
        out["input_ids"], out["attention_mask"] = ids, mask
    out["coarse"] = _batch_graphs([(j, it["coarse"]) for j, it in enumerate(items) if it["coarse"] is not None])
    out["fine"] = _batch_graphs([(j, it["fine"]) for j, it in enumerate(items) if it["fine"] is not None])
    return out


def to_device(batch, device):
    out = {}
    for k, v in batch.items():
        if isinstance(v, torch.Tensor):
            out[k] = v.to(device, non_blocking=True)
        elif isinstance(v, dict):
            out[k] = {kk: vv.to(device, non_blocking=True) if isinstance(vv, torch.Tensor) else vv
                      for kk, vv in v.items()}
        else:
            out[k] = v
    return out
