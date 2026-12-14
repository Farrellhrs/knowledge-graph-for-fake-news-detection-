"""
Stage 5 - Quantitative error analysis of the KG construction pipeline
(reviewer comments on Wikidata coverage, NER/normalization/linking errors, and
noise in level-1 / level-2 neighbourhoods).

Produces revision/results/kg_error_analysis/:
  summary.json                 every number quoted in the paper
  tables.md                    paper-ready Markdown tables
  link_quality.parquet         per-link automatic plausibility labels
  article_kg_quality.parquet   per-article KG quality features (used for the
                               stratified downstream analysis)

Automatic link-plausibility checks (no human labels needed):
  * invalid_target   : linked item is a disambiguation page / list / category / template
  * non_entity_type  : NER type is a date/number/quantity/ordinal/time/money span,
                       so any Wikidata link is spurious by construction
  * type_mismatch    : NER type has an expected Wikidata class (PER->human,
                       GPE/LOC->geographic entity, ORG/NOR->organization, ...) and
                       the item's P31 is not a (transitive) subclass of it
  * lexical_mismatch : best fuzzy similarity between the mention (raw or normalized)
                       and any en/id/ms label or alias of the item is < 0.6
A link is 'likely_incorrect' if invalid_target or non_entity_type, or if
type_mismatch and lexical_mismatch both hold; 'suspicious' if exactly one of
type_mismatch / lexical_mismatch holds; otherwise 'plausible'.
These are proxies - s6_link_judge.py estimates actual precision on a sample.

    python -m revision.kg_pipeline.s5_error_analysis            # fetches item metadata (network)
    python -m revision.kg_pipeline.s5_error_analysis --offline  # cache only
"""

import argparse
import json
import pickle
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from difflib import SequenceMatcher
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from revision import config as C  # noqa: E402
from revision.kg_pipeline.s4_build_graphs import load_subgraph, subgraph_path  # noqa: E402
from revision.kg_pipeline.wikidata_client import WikidataClient  # noqa: E402

OUT = C.RESULTS_DIR / "kg_error_analysis"

NON_ENTITY_TYPES = {"DAT", "CRD", "ORD", "QTY", "MON", "TIM", "PRC"}  # date, cardinal, ordinal, ...
EXPECTED_CLASSES = {
    "PER": ["Q5", "Q15632617", "Q95074"],                 # human, fictional human, character
    "GPE": ["Q2221906", "Q56061", "Q6256", "Q515"],       # geographic location, admin. entity, country, city
    "LOC": ["Q2221906", "Q56061", "Q618123", "Q271669"],  # + geographical feature, landform
    "REG": ["Q2221906", "Q56061", "Q82794"],              # + region
    "ORG": ["Q43229", "Q4830453", "Q7210356"],            # organization, business, political organization
    "NOR": ["Q43229", "Q7210356", "Q41710", "Q9174"],     # + ethnic group, religion (political/religious groups)
    "FAC": ["Q13226383", "Q41176", "Q811979"],            # facility, building, architectural structure
    "EVT": ["Q1656682", "Q1190554", "Q13406554"],         # event, occurrence, sports competition
    "WOA": ["Q386724", "Q17537576", "Q7725634"],          # work, creative work, literary work
    "PRD": ["Q2424752", "Q1183543", "Q15401930"],         # product, device, product (economics)
    "LAW": ["Q820655", "Q7748", "Q1864008"],              # statute, law, legal instrument
    "LAN": ["Q34770", "Q315"],                            # language
}
ALL_TARGETS = sorted({q for v in EXPECTED_CLASSES.values() for q in v})
INVALID_TARGET_CLASSES = {"Q4167410", "Q13406463", "Q4167836", "Q11266439", "Q17633526", "Q22808320"}
# disambiguation page, list, category, template, Wikinews article, Wikimedia human name disambiguation


def _sim(a, b):
    return SequenceMatcher(None, a.lower().strip(), b.lower().strip()).ratio()


def pct(x):
    return round(100.0 * float(x), 2)


# ---------------------------------------------------------------- NER section
def ner_section(df, mentions, trunc):
    m = mentions.merge(df[["id", "language", "source"]], on="id")
    kept = m[m["kept"]]
    out = {}
    for lang, g in [("all", m)] + list(m.groupby("language")):
        arts = df if lang == "all" else df[df["language"] == lang]
        k = g[g["kept"]]
        per_article_kept = k.groupby("id").size().reindex(arts["id"], fill_value=0)
        out[lang] = {
            "articles": int(len(arts)),
            "raw_spans": int(len(g)),
            "kept_mentions": int(len(k)),
            "dropped_low_score": int(((g["score"] <= C.NER_MIN_SCORE)).sum()),
            "dropped_short": int(((g["clean_word"].str.len() < C.NER_MIN_LEN) & (g["score"] > C.NER_MIN_SCORE)).sum()),
            "subword_fragments_kept_pct": pct(k["word"].str.startswith("##").mean()) if len(k) else 0.0,
            "kept_per_article_mean": round(per_article_kept.mean(), 2),
            "kept_per_article_median": float(per_article_kept.median()),
            "articles_without_kept_mention_pct": pct((per_article_kept == 0).mean()),
            "non_entity_type_kept_pct": pct(k["entity_group"].isin(NON_ENTITY_TYPES).mean()) if len(k) else 0.0,
            "type_distribution_pct": {t: pct(v) for t, v in k["entity_group"].value_counts(normalize=True).items()},
        }
    out["token_truncated_articles"] = int(trunc["ner_token_truncated"].sum())
    out["kept_unique_mentions"] = int(kept["clean_word"].nunique())
    return out


# ------------------------------------------------------- normalization section
def normalization_section(links, norm):
    mapping = norm["mapping"]
    changed = sum(v["normalized"] != k for k, v in mapping.items())
    not_returned = sum(not v["llm_returned"] for v in mapping.values())
    l = links[links["raw_request_ok"]].copy()
    raw_linked = l["raw_qid"].notna()
    norm_linked = l["qid"].notna()
    changed_rows = l[l["was_normalized"]]
    out = {
        "llm_model": norm.get("model"),
        "unique_mentions": len(mapping),
        "changed_by_llm": changed,
        "changed_by_llm_pct": pct(changed / max(len(mapping), 1)),
        "llm_omitted_mention": not_returned,
        "mention_level": {
            "rows": int(len(l)),
            "has_candidate_raw_pct": pct(raw_linked.mean()),
            "has_candidate_normalized_pct": pct(norm_linked.mean()),
            "normalization_rescued_link": int((~raw_linked & norm_linked).sum()),
            "normalization_lost_link": int((raw_linked & ~norm_linked).sum()),
            "same_qid_pct_when_both_linked": pct((l.loc[raw_linked & norm_linked, "raw_qid"]
                                                  == l.loc[raw_linked & norm_linked, "qid"]).mean()),
            "changed_mentions": int(len(changed_rows)),
            "changed_mentions_qid_changed": int(((changed_rows["raw_qid"] != changed_rows["qid"])
                                                 & changed_rows["qid"].notna()).sum()),
        },
    }
    return out


# ------------------------------------------------------------- linking section
def link_quality(links, client):
    linked = links[links["status"] == "linked"].copy()
    qids = sorted(linked["qid"].unique())
    info = client.entity_info(qids)
    classes = sorted({c for q in qids for c in info.get(q, {}).get("p31", [])})

    def sub(c):
        return c, client.subclass_of_any(c, ALL_TARGETS)[0]

    with ThreadPoolExecutor(4) as pool:
        class_targets = dict(tqdm(pool.map(sub, classes), total=len(classes), desc="P31 class hierarchy"))

    rows = []
    for r in linked.itertuples(index=False):
        it = info.get(r.qid, {})
        p31 = it.get("p31", [])
        names = [v for d in ("labels",) for v in it.get(d, {}).values()]
        names += [a for v in it.get("aliases", {}).values() for a in v]
        sim = max([_sim(r.normalized_name, n) for n in names] + [_sim(r.raw_name, n) for n in names] + [0.0])
        reachable = {t for c in p31 for t in class_targets.get(c, [])}
        expected = EXPECTED_CLASSES.get(r.entity_type)
        invalid = bool(set(p31) & INVALID_TARGET_CLASSES)
        non_entity = r.entity_type in NON_ENTITY_TYPES
        type_mismatch = bool(expected) and not (reachable & set(expected))
        lexical_mismatch = sim < 0.6
        if invalid or non_entity or (type_mismatch and lexical_mismatch):
            verdict = "likely_incorrect"
        elif type_mismatch or lexical_mismatch:
            verdict = "suspicious"
        else:
            verdict = "plausible"
        rows.append({
            "id": r.id, "order": r.order, "qid": r.qid, "entity_type": r.entity_type,
            "raw_name": r.raw_name, "normalized_name": r.normalized_name, "wd_label": r.wd_label,
            "wd_description": r.wd_description, "label_similarity": round(sim, 3),
            "has_id_label": "id" in it.get("labels", {}), "has_ms_label": "ms" in it.get("labels", {}),
            "has_en_label": "en" in it.get("labels", {}), "n_claims": it.get("n_claims", 0),
            "invalid_target": invalid, "non_entity_type": non_entity,
            "type_mismatch": type_mismatch, "lexical_mismatch": lexical_mismatch, "verdict": verdict,
        })
    return pd.DataFrame(rows)


def linking_section(df, links, lq):
    l = links.merge(df[["id", "language"]], on="id")
    out = {}
    for lang, g in [("all", l)] + list(l.groupby("language")):
        arts = df if lang == "all" else df[df["language"] == lang]
        linked_per_article = g[g["status"] == "linked"].groupby("id").size().reindex(arts["id"], fill_value=0)
        q = lq.merge(df[["id", "language"]], on="id")
        q = q if lang == "all" else q[q["language"] == lang]
        out[lang] = {
            "entities_after_normalization": int(len(g)),
            "status_pct": {k: pct(v) for k, v in g["status"].value_counts(normalize=True).items()},
            "status_counts": {k: int(v) for k, v in g["status"].value_counts().items()},
            "failed_to_map_pct": pct((g["status"] == "no_match").mean()),
            "request_failed": int((g["status"] == "request_failed").sum()),
            "linked_per_article_mean": round(linked_per_article.mean(), 2),
            "articles_with_graph_pct": pct((linked_per_article > 0).mean()),
            "articles_with_graph": int((linked_per_article > 0).sum()),
            "link_rate_by_type_pct": {t: pct(v) for t, v in
                                      g.groupby("entity_type")["status"].apply(lambda s: (s == "linked").mean()).items()},
            "idlang_search_has_candidate_pct": pct(g.loc[g["idlang_request_ok"], "idlang_qid"].notna().mean())
            if g["idlang_request_ok"].any() else None,
            "en_vs_id_same_top1_pct": pct((g["idlang_qid"] == g["qid"])[g["qid"].notna() & g["idlang_qid"].notna()].mean())
            if g["idlang_request_ok"].any() else None,
            "plausibility_pct": {k: pct(v) for k, v in q["verdict"].value_counts(normalize=True).items()},
            "flags_pct": {f: pct(q[f].mean()) for f in ["invalid_target", "non_entity_type", "type_mismatch",
                                                        "lexical_mismatch"]},
            "linked_items_with_id_label_pct": pct(q["has_id_label"].mean()),
            "linked_items_with_ms_label_pct": pct(q["has_ms_label"].mean()),
            "plausibility_by_type_pct": {t: {k: pct(v) for k, v in s.value_counts(normalize=True).items()}
                                         for t, s in q.groupby("entity_type")["verdict"]},
        }
    return out


# -------------------------------------------------------- neighbourhood section
def neighbourhood_section(links, lq, client, top_n):
    qids = sorted(lq["qid"].unique())
    stats = []
    prop_counter = Counter()
    for q in tqdm(qids, desc="subgraph stats"):
        if not subgraph_path(q).exists():
            continue
        s = load_subgraph(q)["stats"]
        stats.append({
            "qid": q,
            "l1_entities": s["new_entity_nodes"][0], "l2_entities": s["new_entity_nodes"][1],
            "l3_entities": s["new_entity_nodes"][2],
            "l1_literals": s["literal_values"][0], "l2_literals": s["literal_values"][1],
            "l1_relationships": s["relationships"][0], "l2_relationships": s["relationships"][1],
            "expanded_l1": s["entities_expanded"][1], "expanded_l2": s["entities_expanded"][2],
            "fetch_failures": s["fetch_failures"], "basic_fallback": s["used_basic_fallback"],
            "nodes": s["nodes"], "edges": s["edges"],
        })
        for prop, depth, kind in s["props"]:
            prop_counter[(prop, depth, kind)] += 1
    st = pd.DataFrame(stats)

    ptypes = client.property_datatypes(sorted({p for p, _, _ in prop_counter}))
    by_level = {}
    for depth in (0, 1, 2):
        tot = sum(c for (p, d, k), c in prop_counter.items() if d == depth)
        ext = sum(c for (p, d, k), c in prop_counter.items()
                  if d == depth and ptypes.get(p, {}).get("datatype") == "external-id")
        lit = sum(c for (p, d, k), c in prop_counter.items() if d == depth and k == "literal")
        top_props = Counter({ptypes.get(p, {}).get("label", p): c for (p, d, k), c in prop_counter.items()
                             if d == depth}).most_common(10)
        by_level[f"level{depth + 1}"] = {
            "relationships": tot, "external_id_pct": pct(ext / max(tot, 1)),
            "literal_value_pct": pct(lit / max(tot, 1)), "top_properties": top_props,
        }

    # Quality of the main entity's neighbourhood vs. link plausibility
    merged = lq.merge(st, on="qid", how="left")
    by_verdict = merged.groupby("verdict")[["l1_entities", "l2_entities", "nodes"]].median().to_dict("index")

    def desc(col):
        d = st[col].describe(percentiles=[.25, .5, .75, .95])
        return {k: round(float(v), 2) for k, v in d.items()}

    return st, {
        "unique_main_entities": int(len(st)),
        "level1_entities": desc("l1_entities"), "level2_entities": desc("l2_entities"),
        "level3_entities": desc("l3_entities"), "subgraph_nodes": desc("nodes"),
        "empty_level1_pct": pct((st["l1_entities"] == 0).mean()),
        "basic_fallback_pct": pct(st["basic_fallback"].mean()),
        "subgraphs_with_fetch_failure_pct": pct((st["fetch_failures"] > 0).mean()),
        "relationship_noise_by_level": by_level,
        "median_size_by_link_verdict": by_verdict,
    }


def pruning_section(graph_dir, top_n, max_graphs=5000, seed=0):
    """How much of each article graph survives top-N degree-centrality pruning."""
    files = sorted(Path(graph_dir).glob("graph_*.gpickle"))
    rng = np.random.default_rng(seed)
    if len(files) > max_graphs:
        files = list(rng.choice(files, max_graphs, replace=False))
    rows = []
    for f in tqdm(files, desc="pruning stats"):
        G = pickle.load(open(f, "rb"))
        mains = [n for n, a in G.nodes(data=True) if a.get("type") == "main_entity"]
        if G.number_of_nodes() > top_n:
            cent = nx.degree_centrality(G)
            keep = {n for n, _ in sorted(cent.items(), key=lambda x: x[1], reverse=True)[:top_n]}
        else:
            keep = set(G.nodes())
        types = Counter(G.nodes[n].get("type") for n in keep)
        rows.append({"nodes": G.number_of_nodes(), "kept": len(keep),
                     "main_kept_pct": 100 * sum(n in keep for n in mains) / max(len(mains), 1),
                     "literal_in_pruned_pct": 100 * types.get("literal", 0) / max(len(keep), 1),
                     "interaction_kept": "interaction_node" in keep})
    r = pd.DataFrame(rows)
    return {"graphs_sampled": int(len(r)), "nodes_median": float(r["nodes"].median()),
            "nodes_p95": float(r["nodes"].quantile(.95)),
            "main_entities_surviving_pruning_pct_mean": round(r["main_kept_pct"].mean(), 2),
            "literal_nodes_in_pruned_graph_pct_mean": round(r["literal_in_pruned_pct"].mean(), 2),
            "interaction_node_kept_pct": pct(r["interaction_kept"].mean())}


def article_quality(df, links, lq):
    """Per-article KG quality features for stratified downstream evaluation."""
    a = df[["id", "language", "source", "label"]].copy()
    ent = links.groupby("id").agg(n_entities=("status", "size"),
                                  n_linked=("status", lambda s: (s == "linked").sum()),
                                  n_no_match=("status", lambda s: (s == "no_match").sum()))
    q = lq.groupby("id").agg(n_likely_incorrect=("verdict", lambda s: (s == "likely_incorrect").sum()),
                             n_suspicious=("verdict", lambda s: (s == "suspicious").sum()),
                             n_plausible=("verdict", lambda s: (s == "plausible").sum()))
    a = a.merge(ent, on="id", how="left").merge(q, on="id", how="left").fillna(0)
    a["has_graph"] = a["n_linked"] > 0
    a["frac_incorrect"] = np.where(a["n_linked"] > 0, a["n_likely_incorrect"] / a["n_linked"].clip(lower=1), np.nan)
    a["kg_bucket"] = np.select(
        [~a["has_graph"], a["n_likely_incorrect"] == 0, a["frac_incorrect"] < 0.5],
        ["no_graph", "all_links_plausible_or_suspicious", "minority_incorrect"], default="majority_incorrect")
    return a


def write_tables(summary, path):
    L = []
    L.append("## Table R1. Entity extraction (BERT NER)\n")
    L.append("| | All | Indonesian | Malay |\n|---|---|---|---|")
    ner = summary["ner"]
    for key, name in [("articles", "Articles"), ("raw_spans", "Raw NER spans"), ("kept_mentions", "Kept mentions (score>0.5, len>2)"),
                      ("kept_per_article_mean", "Kept mentions / article (mean)"),
                      ("articles_without_kept_mention_pct", "Articles with no kept mention (%)"),
                      ("non_entity_type_kept_pct", "Kept mentions that are dates/numbers/quantities (%)"),
                      ("subword_fragments_kept_pct", "Kept mentions that are sub-word fragments (%)")]:
        L.append(f"| {name} | {ner['all'][key]} | {ner.get('id', {}).get(key, '-')} | {ner.get('ms', {}).get(key, '-')} |")
    n = summary["normalization"]
    L.append("\n## Table R2. LLM normalization\n")
    L.append(f"| Metric | Value |\n|---|---|\n| Unique mentions | {n['unique_mentions']} |\n"
             f"| Changed by LLM | {n['changed_by_llm']} ({n['changed_by_llm_pct']}%) |\n"
             f"| Mentions with a Wikidata candidate - raw | {n['mention_level']['has_candidate_raw_pct']}% |\n"
             f"| Mentions with a Wikidata candidate - normalized | {n['mention_level']['has_candidate_normalized_pct']}% |\n"
             f"| Links rescued by normalization | {n['mention_level']['normalization_rescued_link']} |\n"
             f"| Links lost by normalization | {n['mention_level']['normalization_lost_link']} |\n"
             f"| Same top-1 QID (raw vs normalized, both linked) | {n['mention_level']['same_qid_pct_when_both_linked']}% |")
    L.append("\n## Table R3. Wikidata linking\n")
    L.append("| | All | Indonesian | Malay |\n|---|---|---|---|")
    lk = summary["linking"]
    for key, name in [("entities_after_normalization", "Entities after normalization/dedup"),
                      ("failed_to_map_pct", "Failed to map to Wikidata (%)"),
                      ("request_failed", "Request failures after retries"),
                      ("linked_per_article_mean", "Linked entities / article"),
                      ("articles_with_graph_pct", "Articles with a non-empty KG (%)"),
                      ("linked_items_with_id_label_pct", "Linked items with an Indonesian label (%)"),
                      ("linked_items_with_ms_label_pct", "Linked items with a Malay label (%)")]:
        L.append(f"| {name} | {lk['all'][key]} | {lk.get('id', {}).get(key, '-')} | {lk.get('ms', {}).get(key, '-')} |")
    for v in ["plausible", "suspicious", "likely_incorrect"]:
        L.append(f"| Links: {v} (%) | {lk['all']['plausibility_pct'].get(v, 0)} | "
                 f"{lk.get('id', {}).get('plausibility_pct', {}).get(v, 0)} | {lk.get('ms', {}).get('plausibility_pct', {}).get(v, 0)} |")
    nb = summary["neighbourhood"]
    L.append("\n## Table R4. Neighbourhood size and noise\n")
    L.append("| | Level 1 | Level 2 |\n|---|---|---|")
    L.append(f"| Entity neighbours per main entity (median) | {nb['level1_entities']['50%']} | {nb['level2_entities']['50%']} |")
    L.append(f"| Entity neighbours (95th pct.) | {nb['level1_entities']['95%']} | {nb['level2_entities']['95%']} |")
    rl = nb["relationship_noise_by_level"]
    L.append(f"| Relations that are external identifiers (%) | {rl['level1']['external_id_pct']} | {rl['level2']['external_id_pct']} |")
    L.append(f"| Relations with literal (non-entity) values (%) | {rl['level1']['literal_value_pct']} | {rl['level2']['literal_value_pct']} |")
    L.append(f"\nMain entities with empty level-1 neighbourhood: {nb['empty_level1_pct']}%; "
             f"subgraphs with >=1 failed request: {nb['subgraphs_with_fetch_failure_pct']}%.")
    if "pruning" in summary:
        p = summary["pruning"]
        L.append(f"\nAfter top-N pruning: main entities surviving {p['main_entities_surviving_pruning_pct_mean']}% (mean), "
                 f"literal nodes {p['literal_nodes_in_pruned_graph_pct_mean']}% of kept nodes.")
    Path(path).write_text("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline", action="store_true", help="use cached Wikidata metadata only")
    ap.add_argument("--top-n", type=int, default=20)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    df = C.load_dataset()
    mentions = pd.read_parquet(C.NER_PATH)
    trunc = pd.read_parquet(C.KG_DIR / "s1_truncation.parquet")
    links = pd.read_parquet(C.LINKS_PATH)
    norm = json.load(open(C.NORMALIZATION_PATH))
    client = WikidataClient(C.WIKIDATA_CACHE, C.WIKIDATA_USER_AGENT, offline=args.offline)

    summary = {"ner": ner_section(df, mentions, trunc),
               "normalization": normalization_section(links, norm)}
    lq = link_quality(links, client)
    lq.to_parquet(OUT / "link_quality.parquet", index=False)
    summary["linking"] = linking_section(df, links, lq)
    st, summary["neighbourhood"] = neighbourhood_section(links, lq, client, args.top_n)
    st.to_parquet(OUT / "entity_neighbourhood_stats.parquet", index=False)
    main_graphs = C.GRAPHS_DIR / "main"
    if any(main_graphs.glob("graph_*.gpickle")):
        summary["pruning"] = pruning_section(main_graphs, args.top_n)
    article_quality(df, links, lq).to_parquet(OUT / "article_kg_quality.parquet", index=False)

    with open(OUT / "summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)
    write_tables(summary, OUT / "tables.md")
    print((OUT / "tables.md").read_text())


if __name__ == "__main__":
    main()
