"""
Stage 4 - Wikidata neighbourhood expansion + per-article knowledge graphs.

build_entity_subgraph() is a faithful copy of
ImprovedComprehensiveKnowledgeGraphBuilder.build_entity_subgraph (BFS to depth 2,
30/15/7 relationships per depth, queue cap 20). Its output depends only on the
main entity's QID, so it is computed once per unique QID and reused by every
article that links to it; per-article graphs are then assembled with the same
nx.compose order and interaction node as build_comprehensive_graph().

Two deliberate differences from the original code:
  * literal node ids use a stable md5 hash instead of Python's per-process
    randomized hash() (makes graphs reproducible across runs);
  * per-hop statistics are recorded for the error analysis.

    python -m revision.kg_pipeline.s4_build_graphs fetch      # network-bound, resumable
    python -m revision.kg_pipeline.s4_build_graphs assemble   # graphs/main/*.gpickle
"""

import argparse
import hashlib
import os
import pickle
import shutil
import sys
from pathlib import Path

import networkx as nx
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from revision import config as C  # noqa: E402
from revision.parallel import threaded_map  # noqa: E402
from revision.kg_pipeline.wikidata_client import WikidataClient  # noqa: E402


def _stable_hash(value) -> int:
    return int(hashlib.md5(str(value).encode("utf-8")).hexdigest()[:12], 16) % 100000


def build_entity_subgraph(client, entity_id, max_depth=C.SUBGRAPH_MAX_DEPTH,
                          max_relationships=C.SUBGRAPH_MAX_RELATIONSHIPS):
    subgraph = nx.Graph()
    processed = set()
    to_process = [(entity_id, 0)]
    stats = {"entities_expanded": [0] * (max_depth + 1), "relationships": [0] * (max_depth + 1),
             "entity_values": [0] * (max_depth + 1), "literal_values": [0] * (max_depth + 1),
             "new_entity_nodes": [0] * (max_depth + 1), "fetch_failures": 0, "used_basic_fallback": False,
             "props": []}

    while to_process:
        current_entity, depth = to_process.pop(0)
        if current_entity in processed or depth > max_depth:
            continue
        processed.add(current_entity)
        stats["entities_expanded"][depth] += 1

        if current_entity == entity_id:
            subgraph.add_node(current_entity, label=current_entity, type="main_entity", wikidata_id=current_entity)
        else:
            subgraph.add_node(current_entity, label=current_entity, type="related_entity", wikidata_id=current_entity)

        max_rel_for_depth = max_relationships // (2 ** depth) if depth > 0 else max_relationships
        relationships, ok = client.get_enhanced_relationships(current_entity, max_relationships=max_rel_for_depth)
        if not ok:
            stats["fetch_failures"] += 1
        if not relationships and depth == 0:
            relationships = list(client.basic_relationships(current_entity))
            stats["used_basic_fallback"] = True

        for i, rel in enumerate(relationships):
            if not rel.get("property") or not rel.get("value"):
                continue
            prop_id = rel["property"].split("/")[-1]
            prop_label = rel.get("property_label", prop_id)
            rel_node_id = f"REL_{current_entity}_{prop_id}_{i}"
            subgraph.add_node(rel_node_id, label=prop_label, type="relationship", property_id=prop_id,
                              source_entity=current_entity)
            subgraph.add_edge(current_entity, rel_node_id, type="has_property", weight=1.0)
            stats["relationships"][depth] += 1

            value = rel["value"]
            value_label = rel.get("value_label", str(value))
            if isinstance(value, str) and ("wikidata.org/entity/Q" in value or value.startswith("Q")):
                value_id = value.split("/")[-1] if "wikidata.org/entity/" in value else value
                stats["entity_values"][depth] += 1
                stats["props"].append((prop_id, depth, "entity"))
                if not subgraph.has_node(value_id):
                    subgraph.add_node(value_id, label=value_label if value_label != value_id else value_id,
                                      type="linked_entity", wikidata_id=value_id)
                    stats["new_entity_nodes"][depth] += 1
                subgraph.add_edge(rel_node_id, value_id, type="has_value", weight=1.0)
                if depth < max_depth and len(to_process) < 20 and value_id not in processed:
                    to_process.append((value_id, depth + 1))
            else:
                stats["literal_values"][depth] += 1
                stats["props"].append((prop_id, depth, "literal"))
                value_node_id = f"LIT_{current_entity}_{_stable_hash(value)}"
                if not subgraph.has_node(value_node_id):
                    subgraph.add_node(value_node_id,
                                      label=str(value_label)[:100] if value_label else str(value)[:100],
                                      type="literal", value=str(value)[:200])
                subgraph.add_edge(rel_node_id, value_node_id, type="has_literal_value", weight=1.0)

    stats["nodes"] = subgraph.number_of_nodes()
    stats["edges"] = subgraph.number_of_edges()
    return subgraph, stats


def subgraph_path(qid):
    return C.SUBGRAPH_DIR / qid[-2:] / f"{qid}.pkl"


def load_subgraph(qid):
    with open(subgraph_path(qid), "rb") as f:
        return pickle.load(f)


def fetch(workers: int):
    links = pd.read_parquet(C.LINKS_PATH)
    qids = sorted(links.loc[links["status"] == "linked", "qid"].unique())
    # Re-do missing subgraphs and ones built while some Wikidata requests failed
    # (successful requests come from the cache, so only the failed ones are re-sent).
    todo = [q for q in qids if not subgraph_path(q).exists() or load_subgraph(q)["stats"]["fetch_failures"] > 0]
    if os.environ.get("KAPALM_FETCH_LIST"):  # QIDs to fetch, computed on the machine that holds the existing subgraphs
        todo = [q for q in Path(os.environ["KAPALM_FETCH_LIST"]).read_text().split()
                if not subgraph_path(q).exists() or load_subgraph(q)["stats"]["fetch_failures"] > 0]
    shard = os.environ.get("KAPALM_FETCH_SHARD")  # "i/n": fetch only this machine's share (merge pickles after)
    if shard:
        i, n = map(int, shard.split("/"))
        todo = [q for q in todo if int(hashlib.md5(q.encode()).hexdigest(), 16) % n == i]
    print(f"{len(qids):,} unique linked QIDs, {len(todo):,} to fetch (shard {shard or 'all'})")
    # Wikidata allows at most 5 parallel SPARQL queries per client; more threads only add 429 errors.
    sparql = min(5, int(os.environ.get("KAPALM_SPARQL_CONCURRENCY", 4)))
    client = WikidataClient(C.WIKIDATA_CACHE, C.WIKIDATA_USER_AGENT, sparql_concurrency=sparql, api_concurrency=4)
    print(f"{workers} worker threads, {sparql} concurrent SPARQL queries")

    def one(qid):
        g, stats = build_entity_subgraph(client, qid)
        p = subgraph_path(qid)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        with open(tmp, "wb") as f:
            pickle.dump({"graph": g, "stats": stats}, f)
        tmp.rename(p)
        return stats["fetch_failures"]

    failures = 0
    for n_fail in threaded_map(one, todo, workers, "subgraphs", ordered=False):
        failures += n_fail > 0
    print(f"done; subgraphs with >=1 failed fetch: {failures}; client stats: {client.stats}")


def assemble_article_graph(entity_rows, qid_override=None):
    """Compose per-entity subgraphs in article order and add the interaction node,
    as in build_comprehensive_graph(). entity_rows: linked rows of one article."""
    G = nx.Graph()
    for r in entity_rows:
        qid = r["qid"] if qid_override is None else qid_override.get((r["id"], r["order"]), r["qid"])
        sub = load_subgraph(qid)["graph"].copy()
        sub.nodes[qid].update({
            "label": r["wd_label"], "type": "main_entity", "original_names": [r["raw_name"]],
            "normalized_name": r["normalized_name"], "description": r["wd_description"],
            "wikidata_id": qid, "was_normalized": bool(r["was_normalized"]), "was_deduplicated": False,
            "entity_type": r["entity_type"], "confidence": float(r["confidence"]),
        })
        G = nx.compose(G, sub)
    mains = [n for n, a in G.nodes(data=True) if a.get("type") in ("main_entity", "main_entity_error")]
    G.add_node("interaction_node", label="Interaction Hub", type="interaction", source="news_context")
    for n in mains:
        G.add_edge(n, "interaction_node", type="entity_interaction", weight=1.0, source="news_context")
    return G


def assemble(variant="main", links=None, qid_override=None, workers=8):
    """Write graphs/<variant>/graph_<id>.gpickle for every article with >=1 linked entity."""
    out_dir = C.GRAPHS_DIR / variant
    if out_dir.exists():
        shutil.rmtree(out_dir)  # a variant may cover fewer articles than a previous build
    out_dir.mkdir(parents=True)
    stale = C.WORK_DIR / "graph_tensors"
    for f in stale.glob(f"{variant}_top*.pt"):
        f.unlink()  # tensors derived from the old graphs
    if links is None:
        links = pd.read_parquet(C.LINKS_PATH)
    linked = links[links["status"] == "linked"].sort_values(["id", "order"])
    groups = [(aid, g.to_dict("records")) for aid, g in linked.groupby("id", sort=False)]

    def one(item):
        aid, rows = item
        G = assemble_article_graph(rows, qid_override)
        with open(out_dir / f"graph_{aid}.gpickle", "wb") as f:
            pickle.dump(G, f)
        types = pd.Series([a.get("type") for _, a in G.nodes(data=True)]).value_counts().to_dict()
        return {"id": aid, "nodes": G.number_of_nodes(), "edges": G.number_of_edges(),
                "n_main": types.get("main_entity", 0), "n_relationship": types.get("relationship", 0),
                "n_linked_entity": types.get("linked_entity", 0) + types.get("related_entity", 0),
                "n_literal": types.get("literal", 0)}

    stats = list(threaded_map(one, groups, workers, f"assemble[{variant}]"))
    stats = pd.DataFrame(stats)
    if variant == "main":
        stats.to_parquet(C.ARTICLE_STATS_PATH, index=False)
    print(f"{len(stats):,} graphs written to {out_dir}")
    return stats


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["fetch", "assemble"])
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    C.ensure_dirs()
    if a.step == "fetch":
        fetch(a.workers)
    else:
        assemble(workers=a.workers)
