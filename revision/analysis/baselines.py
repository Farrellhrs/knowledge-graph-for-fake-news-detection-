"""
Our systems vs the co-authors' fully fine-tuned baselines (RoBERTa, XLM-RoBERTa, IndoBERT, DeBERTa-v3),
trained by the co-authors on the same splits and the same 10 seeds.

Inputs
  results/friend_comparison/baselines_summary.csv   mean ± std per dataset x model x setting (from the co-authors' sheet)
  --baselines-dir DIR   the co-authors' per-seed predictions, laid out as
                        DIR/{INDOMALAY,POLITIFACT,GOSSIPCOP}/results/<model>[_k<k>]_seed<seed>/test_predictions.csv
                        with <model> in xlmr, indobert, roberta, deberta. Default: $KAPALM_BASELINES, else
                        "../Hasil Eksperimen Compressed" next to the repo. Only the summary step works without it.

Steps (default: all)
  summary    Welch's t-test from mean ± std (seed level), Holm over the 4 baselines per dataset x setting
             -> results/friend_comparison/friend_comparison.{json,md}
  paired     paired tests on per-article predictions (hierarchical bootstrap; Holm over the 4 baselines for each of our systems and setting).
             IndoMalayHoax-56k: identical test ids. Politifact: the co-authors' ids are raw-CSV rows and ours are ids
             after de-duplication, so both are mapped to the normalised text and restricted to common test articles.
             -> results/friend_comparison/friend_paired.{json,md}
  gossipcop  GossipCop full-scale on the articles common to both test sets (approximate: the co-authors trained on the
             split before duplicate removal) -> results/friend_comparison/friend_paired_gossipcop_overlap.json

    python -m revision.analysis.baselines [summary|paired|gossipcop ...] [--baselines-dir DIR]
"""

import argparse
import json
import os
import re
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from revision.analysis.significance import compare, holm, setting_of  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
RES = REPO / "revision/results"
OUT = RES / "friend_comparison"
BASELINES_DIR = Path(os.environ.get("KAPALM_BASELINES", REPO.parent / "Hasil Eksperimen Compressed"))
SEEDS = [2870320330, 3702237268, 3349891312, 3648936308, 3768078696, 4128769719, 2094899680, 2111109250, 3661552347, 2024611185]
SETTINGS = ["k2", "k4", "k8", "k16", "k100", "full"]
DS = {"IndoMalay": RES / "runs", "Politifact": RES / "politifact/runs", "GossipCop": RES / "gossipcop/runs"}
key = lambda s: s.astype(str).str.lower().str.split().str.join(" ")  # noqa: E731


# ------------------------------------------------------------------ summary (Welch)
def step_summary(_):
    OURS = {"Text only (frozen encoder)": "text_only", "KAPALM (original)": "original_first_degree_main",
            "IndoMalayKAPALM (ours)": "ours_top20_first_degree_main"}
    base = defaultdict(dict)
    for r in pd.read_csv(OUT / "baselines_summary.csv").itertuples():
        base[(r.dataset, r.model)][r.setting] = (r.f1_mean, r.f1_std)

    def ours(ds, prefix, s):
        k = "" if s == "full" else "_" + s
        return [json.loads((DS[ds] / f"{prefix}{k}_seed{x}/results.json").read_text())["test_f1"] * 100 for x in SEEDS]

    out, md = [], ["# IndoMalayKAPALM vs co-author baselines (F1 of the fake class, %, mean ± std over the same 10 seeds)", "",
                   "Seeds verified identical: " + ", ".join(map(str, SEEDS)), "",
                   "Test: Welch's t-test from summary statistics (baselines only available as mean ± std), two-sided; "
                   "Holm correction over the 4 baselines per dataset × setting. Δ = ours − baseline.", ""]
    for ds in DS:
        md += [f"## {ds}", "", "| Setting | " + " | ".join(OURS) + " | " + " | ".join(m for (d, m) in base if d == ds) + " |",
               "|" + "---|" * (1 + len(OURS) + 4)]
        for s in SETTINGS:
            o = {n: ours(ds, p, s) for n, p in OURS.items()}
            row = [f"{st.mean(v):.2f} ± {st.stdev(v):.2f}" for v in o.values()]
            mine = o["IndoMalayKAPALM (ours)"]
            tests = []
            for (d, m), vals in base.items():
                if d != ds:
                    continue
                mu, sd = vals[s]
                _, p = stats.ttest_ind_from_stats(st.mean(mine), st.stdev(mine), 10, mu, sd, 10, equal_var=False)
                tests.append([m, mu, sd, st.mean(mine) - mu, p])
            for t_, a in zip(tests, holm(np.array([t[4] for t in tests]))):
                t_.append(float(a))
                out.append({"dataset": ds, "setting": s, "baseline": t_[0], "baseline_mean": t_[1], "baseline_std": t_[2],
                            "ours_mean": st.mean(mine), "ours_std": st.stdev(mine), "delta": t_[3], "p_welch": t_[4], "p_holm": t_[5]})
            md.append(f"| {s} | " + " | ".join(row) + " | " + " | ".join(
                f"{m:.2f} ± {sd:.2f} (Δ {dlt:+.2f}, p={a:.3g})" for m, sd, dlt, a in [(t[1], t[2], t[3], t[5]) for t in tests]) + " |")
        md.append("")
    OUT.mkdir(exist_ok=True)
    (OUT / "friend_comparison.json").write_text(json.dumps(out, indent=1))
    (OUT / "friend_comparison.md").write_text("\n".join(md))
    print("\n".join(md))


# ------------------------------------------------------------------ paired (per-article predictions)
FRIEND = {"xlmr": "XLM-R (rekan)", "indobert": "IndoBERT (rekan)", "roberta": "RoBERTa (rekan)", "deberta": "DeBERTa (rekan)"}
OURS_P = {"ours_top20_first_degree_main": "KAPALM (ours)", "original_first_degree_main": "KAPALM original",
          "text_only": "Text-only BERT", "ours_top20_first_degree_main_xlmr_ft": "KAPALM + XLM-R FT (ours)",
          "xlmr_ft": "XLM-R FT (our settings)"}
# XLM-R alone enters these tables in the full-scale setting only (as in the paper); its few-shot runs are compared
# in revision/analysis/xlmr_ft.py. Adding them here would enlarge the Holm families and change the reported p-values.
FULL_ONLY = {"xlmr_ft"}


def _dedup(csv):
    raw = pd.read_csv(REPO / "dataset" / csv)
    raw["k"] = key(raw.FullText)
    df = pd.DataFrame({"k": raw.k, "label": raw.hoax})
    conf = df.groupby("k").label.transform("nunique") > 1
    ded = df[~conf & ~df.k.duplicated()].reset_index(drop=True)  # same rule as revision/config._load_english
    return raw, ded, {k: i for i, k in enumerate(ded.k)}, set(raw.k[raw.k.duplicated(keep=False)])


def _theirs(fr_k, dup, kid):
    def f(df):
        k = df.id.map(fr_k)
        ok = ~k.isin(dup) & k.isin(kid)
        df = df[ok].copy()
        df["id"] = k[ok].map(kid)
        return df
    return f


def politifact_maps():
    """(remap for our predictions, remap for the co-authors' predictions) onto one id space (our dedup ids)."""
    raw, ded, kid, dup = _dedup("politifact_01.csv")
    our_k = dict(enumerate(ded.k))
    return (lambda df: df.assign(id=df.id.map(our_k).map(kid))), _theirs(dict(enumerate(raw.k)), dup, kid)


def restrict(A, B):
    """keep only articles present in both systems' test sets, per shared seed"""
    oa, ob = {}, {}
    for s in set(A) & set(B):
        ids = np.intersect1d(A[s].id, B[s].id)
        oa[s] = A[s][A[s].id.isin(ids)].sort_values("id").reset_index(drop=True)
        ob[s] = B[s][B[s].id.isin(ids)].sort_values("id").reset_index(drop=True)
    return oa, ob


def gossipcop_unpaired(a, b):
    """Welch's t-test on seed-level F1 (used where test articles cannot be aligned)."""
    t = stats.ttest_ind_from_stats(np.mean(a), np.std(a, ddof=1), len(a), np.mean(b), np.std(b, ddof=1), len(b), equal_var=False)
    return {"mean_diff": float(np.mean(a) - np.mean(b)), "primary_ci95": None, "primary_p": float(t.pvalue), "test": "welch"}


def _load(dirpath, prefixes, remap=None):
    sy = defaultdict(dict)
    for d in sorted(Path(dirpath).glob("*")):
        m = re.match(r"(.+)_seed(\d+)$", d.name)
        if not m or not (d / "test_predictions.csv").exists() or setting_of(m.group(1))[1] not in prefixes:
            continue
        df = pd.read_csv(d / "test_predictions.csv")[["id", "label", "pred"]]
        if remap is not None:
            df = remap(df)
        sy[m.group(1)][int(m.group(2))] = df.sort_values("id").reset_index(drop=True)
    return sy


def _run(ours_dir, fr_dir, mine=None, theirs=None):
    ours, fr = _load(ours_dir, OURS_P, mine), _load(fr_dir, FRIEND, theirs)
    res = defaultdict(dict)
    for o in ours:
        st_, ob = setting_of(o)
        if ob in FULL_ONLY and st_ != "full":
            continue
        for f in fr:
            fs, fb = setting_of(f)
            if fs != st_:
                continue
            A, B = restrict(ours[o], fr[f])
            if len(A) < 2:
                continue
            r = compare(A, B, 10000)
            r["n_articles"] = int(np.mean([len(A[s]) for s in A]))
            res[st_][f"{OURS_P[ob]} vs {FRIEND[fb]}"] = r
    for comps in res.values():  # Holm over the 4 baselines, separately for each of our systems
        groups = defaultdict(list)
        for c, r in comps.items():
            groups[c.split(" vs ")[0]].append(r)
        for rs in groups.values():
            for r, p in zip(rs, holm(np.array([r["primary_p"] for r in rs]))):
                r["primary_p_holm"] = float(p)
    return res


def _need(a):
    if not Path(a.baselines_dir).exists():
        sys.exit(f"co-author baseline predictions not found at {a.baselines_dir} (pass --baselines-dir)")
    return Path(a.baselines_dir)


def step_paired(a):
    fr = _need(a)
    all_res = {"indomalay": _run(RES / "runs", fr / "INDOMALAY/results")}
    m, t = politifact_maps()
    all_res["politifact"] = _run(RES / "politifact/runs", fr / "POLITIFACT/results", m, t)
    json.dump(all_res, open(OUT / "friend_paired.json", "w"), indent=1)
    lines = ["# Paired tests vs the friend's baselines (F1 fake, hierarchical bootstrap 10k, Holm over the 4 baselines per system, dataset and setting)", "",
             "56k: identical test articles. Politifact: articles common to both test sets (matched by normalised text).",
             "Gossipcop: not paired (friend's row order not recoverable).", ""]
    for ds, res in all_res.items():
        lines += [f"## {ds}", "", "| setting | comparison | n | mean A | mean B | diff | 95% CI | p | p (Holm) | A better seeds |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        for s in ["full", "k2", "k4", "k8", "k16", "k100"]:
            for c, r in sorted(res.get(s, {}).items()):
                lines.append(f"| {s} | {c} | {r['n_articles']} | {100*r['mean_A']:.2f} | {100*r['mean_B']:.2f} | "
                             f"{100*r['mean_diff']:+.2f} | [{100*r['primary_ci95'][0]:+.2f}, {100*r['primary_ci95'][1]:+.2f}] | "
                             f"{r['primary_p']:.4f} | {r['primary_p_holm']:.4f} | {r['a_better_seeds']}/{r['n_seeds']} |")
        lines.append("")
    (OUT / "friend_paired.md").write_text("\n".join(lines))
    print("\n".join(lines))


def step_gossipcop(a):
    fr = _need(a)
    raw, _, kid, dup = _dedup("gossipcop_01.csv")
    # the co-authors' ids are row positions after a stable sort by label (fake first)
    fo = raw.sort_values("hoax", ascending=False, kind="stable").reset_index(drop=True)
    res = _run(RES / "gossipcop/runs", fr / "GOSSIPCOP/results", None, _theirs(dict(enumerate(fo.k)), dup, kid))
    json.dump(res, open(OUT / "friend_paired_gossipcop_overlap.json", "w"), indent=1)
    for c, r in sorted(res["full"].items()):
        print(f"{c}: n={r['n_articles']} {100*r['mean_diff']:+.2f} p(Holm)={r['primary_p_holm']:.4f}")


STEPS = {"summary": step_summary, "paired": step_paired, "gossipcop": step_gossipcop}

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("steps", nargs="*", choices=list(STEPS) + ["all"])
    ap.add_argument("--baselines-dir", default=str(BASELINES_DIR))
    a = ap.parse_args()
    for s in (list(STEPS) if not a.steps or "all" in a.steps else a.steps):
        print(f"== {s}")
        STEPS[s](a)
