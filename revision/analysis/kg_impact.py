"""
How do entity-linking errors affect downstream performance?

1. Stratified evaluation: test F1 of each system (averaged over seeds) within
   subgroups of test articles defined by KG quality (from s5_error_analysis):
   no graph / all links plausible-or-suspicious / minority of links likely
   incorrect / majority likely incorrect, plus number of linked entities and
   language. The KG gain (ours - text_only) is reported per subgroup with a
   paired bootstrap CI.
2. Controlled link corruption: ours trained on graph variants (s7) where p% of
   links are replaced by random QIDs, or where implausible links are filtered out.
   F1 vs. corruption level is compared to the clean graphs with the same
   hierarchical bootstrap used in significance.py.

    python -m revision.analysis.kg_impact
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from revision import config as C  # noqa: E402
from revision.analysis.significance import compare, f1, load_systems  # noqa: E402

OUT = C.RESULTS_DIR / "kg_impact"
OURS = "ours_top20_first_degree_main"
TEXT = "text_only"
VARIANTS = ["main", "filtered", "filtered_strict", "raw_links", "noise_p25", "noise_p50", "noise_p100"]


def group_f1(system, ids):
    vals = [f1(df[df["id"].isin(ids)]) for df in system.values()]
    return float(np.mean(vals)), float(np.std(vals, ddof=1)) if len(vals) > 1 else float("nan")


def stratified(systems, quality, n_boot=5000, seed=0):
    test_ids = next(iter(systems[OURS].values()))["id"]
    q = quality[quality["id"].isin(test_ids)].copy()
    q["n_linked_bin"] = pd.cut(q["n_linked"], [-1, 0, 1, 3, 1000], labels=["0", "1", "2-3", "4+"]).astype(str)
    rows = []
    for col in ["kg_bucket", "n_linked_bin", "language", "source"]:
        for val, g in q.groupby(col):
            ids = set(g["id"])
            row = {"grouping": col, "group": val, "n_test": len(ids), "fake_share": round(g["label"].mean(), 3)}
            for name in [OURS, "original_first_degree_main", TEXT, "indobert_ft"]:
                if name in systems:
                    m, s = group_f1(systems[name], ids)
                    row[f"{name}_f1"], row[f"{name}_std"] = round(100 * m, 2), round(100 * s, 2)
            if OURS in systems and TEXT in systems and len(ids) >= 20:
                sub = lambda sysd: {k: v[v["id"].isin(ids)].reset_index(drop=True) for k, v in sysd.items()}
                r = compare(sub(systems[OURS]), sub(systems[TEXT]), n_boot, seed)
                if r:
                    row["kg_gain_pts"] = round(100 * r["mean_diff"], 2)
                    row["kg_gain_ci95"] = [round(100 * x, 2) for x in r["hierarchical_bootstrap"]["ci95"]]
                    row["kg_gain_p"] = round(r["hierarchical_bootstrap"]["p"], 4)
            rows.append(row)
    return pd.DataFrame(rows)


def corruption(systems, n_boot=10000):
    rows, base = [], systems.get(OURS)
    for v in VARIANTS:
        name = f"ours_top20_first_degree_{v}"
        if name not in systems:
            continue
        f1s = [f1(d) for d in systems[name].values()]
        row = {"graph_variant": v, "seeds": len(f1s), "f1_mean": round(100 * np.mean(f1s), 2),
               "f1_std": round(100 * np.std(f1s, ddof=1), 2) if len(f1s) > 1 else None}
        if v != "main" and base is not None:
            r = compare(systems[name], base, n_boot)
            if r:
                row["delta_vs_clean_pts"] = round(100 * r["mean_diff"], 2)
                row["ci95"] = [round(100 * x, 2) for x in r["hierarchical_bootstrap"]["ci95"]]
                row["p"] = round(r["hierarchical_bootstrap"]["p"], 4)
        if TEXT in systems:
            r = compare(systems[name], systems[TEXT], n_boot)
            if r:
                row["delta_vs_text_only_pts"] = round(100 * r["mean_diff"], 2)
                row["p_vs_text_only"] = round(r["hierarchical_bootstrap"]["p"], 4)
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    systems = load_systems()
    quality_path = C.RESULTS_DIR / "kg_error_analysis" / "article_kg_quality.parquet"
    out = {}
    if OURS in systems and quality_path.exists():
        st = stratified(systems, pd.read_parquet(quality_path))
        st.to_csv(OUT / "stratified_f1.csv", index=False)
        out["stratified"] = st.to_dict("records")
        print(st.to_string())
    cr = corruption(systems)
    if len(cr):
        cr.to_csv(OUT / "link_corruption.csv", index=False)
        out["corruption"] = cr.to_dict("records")
        print(cr.to_string())
    json.dump(out, open(OUT / "kg_impact.json", "w"), indent=2, default=str)


if __name__ == "__main__":
    main()
