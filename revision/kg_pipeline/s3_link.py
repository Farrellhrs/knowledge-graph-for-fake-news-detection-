"""
Stage 3 - Entity linking to Wikidata.

Per article this reproduces GraphPipeline.extract_entities ->
normalize_and_deduplicate_entities -> link_entities_to_wikidata exactly
(dict semantics included), using the corpus-level normalization map from stage 2.

Primary linking (used to build graphs): wbsearchentities(normalized, language='en',
limit=3), take the top hit - identical to the original.

Diagnostics for the error analysis (not used to build graphs):
  * raw_*   : top hit for the *un-normalized* mention -> effect of LLM normalization
  * idlang_*: top hit when searching with language='id' -> sensitivity to search language

    python -m revision.kg_pipeline.s3_link [--no-diagnostics]
"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from revision import config as C  # noqa: E402
from revision.parallel import threaded_map  # noqa: E402
from revision.kg_pipeline.wikidata_client import WikidataClient  # noqa: E402


def build_article_entities(mentions: pd.DataFrame, norm_map: dict):
    """Yield (article_id, list of entity dicts) following the original dict semantics."""
    for article_id, g in mentions[mentions["kept"]].sort_values(["id", "order"]).groupby("id", sort=False):
        processed = {}
        for r in g.itertuples(index=False):
            processed[r.clean_word] = {"type": r.entity_group, "confidence": r.score}
        normalized = {}
        for raw, data in processed.items():
            n = norm_map.get(raw, raw)
            normalized[n] = {**data, "original_extracted_name": raw, "normalized_by_llm": n != raw}
        yield article_id, len(processed), normalized


def search_many(client, names, language, desc, workers):
    def one(name):
        res, ok = client.search(name, language=language, limit=C.WIKIDATA_SEARCH_LIMIT)
        return name, res, ok

    return {name: (res, ok) for name, res, ok in threaded_map(one, names, workers, desc)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-diagnostics", action="store_true")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    mentions = pd.read_parquet(C.NER_PATH)
    norm = json.load(open(C.NORMALIZATION_PATH))["mapping"]
    norm_map = {k: v["normalized"] for k, v in norm.items()}
    client = WikidataClient(C.WIKIDATA_CACHE, C.WIKIDATA_USER_AGENT, api_concurrency=args.workers)

    articles = list(build_article_entities(mentions, norm_map))
    normalized_names = sorted({n for _, _, ents in articles for n in ents})
    raw_names = sorted({e["original_extracted_name"] for _, _, ents in articles for e in ents.values()})
    print(f"{len(articles):,} articles with kept mentions; {len(normalized_names):,} unique normalized names; "
          f"{len(raw_names):,} unique raw names")

    primary = search_many(client, normalized_names, C.WIKIDATA_SEARCH_LANGUAGE, "search normalized/en", args.workers)
    if not args.no_diagnostics:
        raw = search_many(client, raw_names, C.WIKIDATA_SEARCH_LANGUAGE, "search raw/en", args.workers)
        # search-language sensitivity only matters for the Indonesian/Malay corpus
        idlang = {} if C.ENGLISH else search_many(client, normalized_names, "id", "search normalized/id", args.workers)
    else:
        raw, idlang = {}, {}

    def top(res):
        return (res[0]["id"], res[0].get("label", ""), res[0].get("description", "")) if res else (None, "", "")

    rows = []
    for article_id, n_processed, ents in articles:
        used = set()
        for k, (name, data) in enumerate(ents.items()):
            res, ok = primary[name]
            qid, label, desc = top(res)
            if not ok:
                status = "request_failed"
            elif qid is None:
                status = "no_match"
            elif qid in used:
                status = "duplicate_qid"
            else:
                status = "linked"
                used.add(qid)
            raw_res, raw_ok = raw.get(data["original_extracted_name"], ([], False))
            id_res, id_ok = idlang.get(name, ([], False))
            rows.append({
                "id": article_id, "order": k, "n_processed": n_processed,
                "raw_name": data["original_extracted_name"], "normalized_name": name,
                "entity_type": data["type"], "confidence": data["confidence"],
                "was_normalized": data["normalized_by_llm"],
                "status": status, "qid": qid, "wd_label": label, "wd_description": desc,
                "n_candidates": len(res), "candidates": json.dumps([r["id"] for r in res]),
                "raw_qid": top(raw_res)[0] if raw_ok else None, "raw_request_ok": raw_ok,
                "idlang_qid": top(id_res)[0] if id_ok else None, "idlang_request_ok": id_ok,
            })
    links = pd.DataFrame(rows)
    links.to_parquet(C.LINKS_PATH, index=False)
    print(links["status"].value_counts())
    print(f"client stats: {client.stats}; saved -> {C.LINKS_PATH}")


if __name__ == "__main__":
    main()
