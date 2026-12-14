"""
Stage 7 - Graph variants for measuring how linking errors affect downstream F1.

  noise_p{25,50,100}  replace a random p% of linked entities with a random *other*
                      linked QID from the corpus (simulated wrong links; the number
                      of entities and graph-construction procedure stay identical)
  filtered            drop links s5 labelled 'likely_incorrect'
  filtered_strict     drop 'likely_incorrect' and 'suspicious' links
  raw_links           link un-normalized mentions (no LLM normalization); fetches
                      subgraphs for QIDs not seen before (network)

Each variant is written to graphs/<variant>/ and can be trained on with
    python -m revision.training.train --model ours --graph-variant <variant>

    python -m revision.kg_pipeline.s7_graph_variants noise_p25 noise_p50 noise_p100 filtered filtered_strict raw_links
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from revision import config as C  # noqa: E402
from revision.kg_pipeline import s4_build_graphs as S4  # noqa: E402
from revision.kg_pipeline.s5_error_analysis import OUT as ANALYSIS_DIR  # noqa: E402
from revision.kg_pipeline.wikidata_client import WikidataClient  # noqa: E402


def noisy_links(links, p, seed=0):
    rng = np.random.default_rng(seed)
    links = links.copy()
    linked = links["status"] == "linked"
    pool = links.loc[linked, "qid"].unique()
    idx = links.index[linked]
    corrupt = idx[rng.random(len(idx)) < p]
    for i in corrupt:
        q = links.at[i, "qid"]
        new = q
        while new == q:
            new = pool[rng.integers(len(pool))]
        links.at[i, "qid"] = new
        links.at[i, "wd_label"] = new
        links.at[i, "wd_description"] = "<corrupted>"
    print(f"corrupted {len(corrupt):,}/{len(idx):,} links ({p:.0%})")
    return links


def filtered_links(links, drop_verdicts):
    lq = pd.read_parquet(ANALYSIS_DIR / "link_quality.parquet")[["id", "order", "verdict"]]
    links = links.merge(lq, on=["id", "order"], how="left")
    drop = links["status"].eq("linked") & links["verdict"].isin(drop_verdicts)
    links.loc[drop, "status"] = "filtered_out"
    print(f"filtered {drop.sum():,} links ({sorted(drop_verdicts)})")
    return links


def raw_links(links):
    """Re-run the linking step on raw mentions (top-1 of wbsearchentities on the raw string),
    with the same per-article duplicate-QID rule."""
    links = links.copy()
    used = {}
    status = []
    for r in links.itertuples():
        if not r.raw_request_ok:
            status.append("request_failed")
            continue
        if r.raw_qid is None or pd.isna(r.raw_qid):
            status.append("no_match")
            continue
        s = used.setdefault(r.id, set())
        if r.raw_qid in s:
            status.append("duplicate_qid")
        else:
            s.add(r.raw_qid)
            status.append("linked")
    links["status"] = status
    links["qid"] = links["raw_qid"]
    links["normalized_name"] = links["raw_name"]
    links["wd_label"] = links["raw_qid"]
    links["wd_description"] = ""
    missing = [q for q in links.loc[links["status"] == "linked", "qid"].unique() if not S4.subgraph_path(q).exists()]
    if missing:
        print(f"fetching {len(missing):,} new subgraphs for raw links")
        client = WikidataClient(C.WIKIDATA_CACHE, C.WIKIDATA_USER_AGENT)
        import pickle

        from revision.parallel import threaded_map

        def one(q):
            g, st = S4.build_entity_subgraph(client, q)
            p = S4.subgraph_path(q)
            p.parent.mkdir(parents=True, exist_ok=True)
            with open(p, "wb") as f:
                pickle.dump({"graph": g, "stats": st}, f)

        list(threaded_map(one, missing, 8, "raw-link subgraphs"))
    return links


def main(variants):
    links = pd.read_parquet(C.LINKS_PATH)
    for v in variants:
        if v.startswith("noise_p"):
            lv = noisy_links(links, int(v[len("noise_p"):]) / 100.0)
        elif v == "filtered":
            lv = filtered_links(links, {"likely_incorrect"})
        elif v == "filtered_strict":
            lv = filtered_links(links, {"likely_incorrect", "suspicious"})
        elif v == "raw_links":
            lv = raw_links(links)
        else:
            raise SystemExit(f"unknown variant {v}")
        lv.to_parquet(C.KG_DIR / f"s7_links_{v}.parquet", index=False)
        S4.assemble(variant=v, links=lv)


if __name__ == "__main__":
    main(sys.argv[1:] or ["noise_p25", "noise_p50", "noise_p100", "filtered", "filtered_strict"])
