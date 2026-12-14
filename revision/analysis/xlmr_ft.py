"""
Significance tests for IndoMalayKAPALM with a fully fine-tuned XLM-RoBERTa encoder (paper Tables "xlmrft",
"significance_xlmr" and the XLM-R block of the wrong-links table).

Runs compared (all in revision/results[/<dataset>]/runs/<name>_seed<seed>/test_predictions.csv):
  ours_top20_first_degree_main[_k<k>]_xlmr_ft     IndoMalayKAPALM + XLM-R, all encoder layers trained
      python -m revision.training.train --model ours --encoder xlm-roberta-base --full-finetune --seed S [--k-shot k]
  xlmr_ft[_k<k>]                                  XLM-R alone, same recipe (matched control)
      python -m revision.training.train_indobert_ft --model-name xlm-roberta-base --seed S [--k-shot k]
  ours_top20_first_degree_{noise_p100,filtered}_xlmr_ft   wrong-link variants, first 3 seeds
      python -m revision.training.train --model ours --graph-variant noise_p100 --encoder xlm-roberta-base --full-finetune --seed S

Steps (default: all):
  paired          IndoMalayHoax-56k full-scale: KAPALM+XLM-R vs XLM-R alone / vs IndoMalayKAPALM / XLM-R alone vs text-only
                  -> results/significance/xlmr_ft_paired.json
  paired_english  the same on Politifact and GossipCop -> results/significance/xlmr_ft_paired_english.json
  wronglinks      wrong-link variants with the XLM-R encoder, 3 seeds, 3 datasets -> results/significance/wronglinks_xlmr.json
  fewshot         few-shot KAPALM+XLM-R vs XLM-R alone, 3 datasets -> results/significance/xlmr_ft_vs_xlmr_alone_fewshot.json
  vs_all          KAPALM+XLM-R vs our systems and the co-authors' fine-tuned baselines, all settings
                  -> results/significance/xlmr_ft_vs_all.json  (needs --baselines-dir, see revision/analysis/baselines.py)

    python -m revision.analysis.xlmr_ft [step ...] [--baselines-dir DIR]

All tests use compare() from significance.py (hierarchical bootstrap with seed 0, so results are reproducible).
"""

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ttest_ind_from_stats

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from revision.analysis.baselines import BASELINES_DIR, gossipcop_unpaired, politifact_maps, restrict  # noqa: E402
from revision.analysis.significance import compare, holm, score  # noqa: E402

REV = Path(__file__).resolve().parents[1]
RES = REV / "results"
SIG = RES / "significance"
RUNS = {"indomalay": RES / "runs", "politifact": RES / "politifact/runs", "gossipcop": RES / "gossipcop/runs"}
O = "ours_top20_first_degree_main"
XL = O + "_xlmr_ft"
IMPACT_SEEDS = [2870320330, 3702237268, 3349891312]
KS = [2, 4, 8, 16, 100]
SETS = ["full"] + [f"k{k}" for k in KS]


def load(runs_dir, name, seeds=None, remap=None):
    """{seed: predictions sorted by id} for runs named exactly <name>_seed<seed>."""
    out = {}
    for p in Path(runs_dir).glob(f"{name}_seed*"):
        m = re.match(rf"{re.escape(name)}_seed(\d+)$", p.name)
        if not m or not (p / "test_predictions.csv").exists() or (seeds and int(m.group(1)) not in seeds):
            continue
        if not (p / "test_predictions.csv").read_bytes().endswith(b"\n"):  # truncated copy (README, Known issues)
            continue
        df = pd.read_csv(p / "test_predictions.csv")[["id", "label", "pred"]]
        if remap is not None:
            df = remap(df)
        out[int(m.group(1))] = df.sort_values("id").reset_index(drop=True)
    return out


def with_k(name, st):
    """name for a setting: 'full' -> name, 'k8' -> name with _k8 before the encoder tag"""
    if st == "full":
        return name
    if name.endswith("_xlmr_ft"):
        return f"{name[:-len('_xlmr_ft')]}_{st}_xlmr_ft"
    return f"{name}_{st}"


def aligned(A, B):
    """Keep the shared seeds whose two prediction files cover the same test articles. This skips the two truncated
    prediction files listed under 'Known issues' in revision/README.md."""
    keep = [s for s in set(A) & set(B) if len(A[s]) == len(B[s]) and (A[s].id.to_numpy() == B[s].id.to_numpy()).all()]
    return {s: A[s] for s in keep}, {s: B[s] for s in keep}


def f1s(runs):
    return [score(x, "f1") for x in runs.values()]


def _paired(ds):
    sy = {n: load(RUNS[ds], n) for n in (XL, "xlmr_ft", O, "text_only")}
    res = {"systems": {}} if ds != "indomalay" else {}
    if ds != "indomalay":
        for n, runs in sy.items():
            f = [score(x, "f1") for x in runs.values()]
            mf = [score(x, "macro_f1") for x in runs.values()]
            res["systems"][n] = dict(n=len(f), f1=100 * np.mean(f), f1_std=100 * np.std(f, ddof=1), macro_f1=100 * np.mean(mf))
    for a, b in [(XL, "xlmr_ft"), (XL, O), ("xlmr_ft", "text_only")]:
        r = compare(sy[a], sy[b], 10000)
        res[f"{a} vs {b}"] = r
        print(f"  {ds} {a} vs {b}: {100 * r['mean_diff']:+.2f} p={r['primary_p']:.4f} better {r['a_better_seeds']}/{r['n_seeds']}")
    return res


def step_paired(_):
    json.dump(_paired("indomalay"), open(SIG / "xlmr_ft_paired.json", "w"), indent=1, default=float)


def step_paired_english(_):
    out = {ds: _paired(ds) for ds in ("politifact", "gossipcop")}
    json.dump(out, open(SIG / "xlmr_ft_paired_english.json", "w"), indent=1, default=float)


def step_wronglinks(_):
    res = {}
    for ds, d in RUNS.items():
        sy = {k: load(d, n, IMPACT_SEEDS) for k, n in [
            ("main", XL), ("noise_p100", "ours_top20_first_degree_noise_p100_xlmr_ft"),
            ("filtered", "ours_top20_first_degree_filtered_xlmr_ft"), ("xlmr_alone", "xlmr_ft")]}
        res[ds] = {}
        for k, v in sy.items():
            f = [100 * x for x in f1s(v)]
            res[ds][k] = {"n": len(f), "mean": float(np.mean(f)), "std": float(np.std(f, ddof=1))}
        for k in ["noise_p100", "filtered", "xlmr_alone"]:
            c = compare(sy[k], sy["main"], 10000)
            res[ds][k]["diff_vs_main"] = 100 * c["mean_diff"]
            res[ds][k]["p"] = c["primary_p"]
        print(" ", ds, {k: (v["n"], round(v["mean"], 2), round(v.get("diff_vs_main", 0), 2)) for k, v in res[ds].items()})
    json.dump(res, open(SIG / "wronglinks_xlmr.json", "w"), indent=1)


def step_fewshot(_):
    out = {}
    for ds, d in RUNS.items():
        for k in KS:
            A, B = load(d, with_k(XL, f"k{k}")), load(d, f"xlmr_ft_k{k}")
            # drop seeds whose two prediction files cover different test articles; this excludes
            # politifact xlmr_ft_k100_seed3648936308, whose test_predictions.csv is truncated (16,616 of 20,751 rows)
            A = {s: v for s, v in A.items() if s not in B or len(v) == len(B[s])}
            r = compare(A, B)
            out[f"{ds}_k{k}"] = r
            print(f"  {ds} k={k}: {100 * r['mean_diff']:+.2f} p={r['primary_p']:.3f} better {r['a_better_seeds']}/{r['n_seeds']}")
    json.dump(out, open(SIG / "xlmr_ft_vs_xlmr_alone_fewshot.json", "w"), indent=1)


OWN = {"KAPALM": "original_first_degree_main", "Text only": "text_only", "IndoMalayKAPALM (IndoBERT)": O}
BASE = {"XLM-RoBERTa": "xlmr", "IndoBERT": "indobert", "RoBERTa": "roberta", "DeBERTa-v3": "deberta"}


def step_vs_all(a):
    fr_root = Path(a.baselines_dir)
    if not fr_root.exists():
        sys.exit(f"co-author baseline predictions not found at {fr_root} (see revision/analysis/baselines.py)")
    res = {}
    for ds in RUNS:
        fr_dir = fr_root / ds.upper() / "results"
        mine, theirs = politifact_maps() if ds == "politifact" else (None, None)
        res[ds] = {}
        for st in SETS:
            A = load(RUNS[ds], with_k(XL, st))
            r = {"n_seeds": len(A), "mean": float(np.mean(f1s(A)))}
            for lab, n in OWN.items():
                c = compare(*aligned(A, load(RUNS[ds], with_k(n, st))), 10000)
                r[lab] = {k: c[k] for k in ["mean_diff", "primary_ci95", "primary_p", "a_better_seeds"]}
            fam = {}
            for lab, n in BASE.items():
                B = load(fr_dir, with_k(n, st), remap=theirs)
                if ds == "gossipcop":  # co-authors' split cannot be aligned with ours: Welch test on seed-level F1
                    fam[lab] = gossipcop_unpaired(f1s(A), f1s(B))
                else:
                    Aa, Bb = restrict(load(RUNS[ds], with_k(XL, st), remap=mine) if mine else A, B)
                    c = compare(Aa, Bb, 10000)
                    fam[lab] = {k: c[k] for k in ["mean_diff", "primary_ci95", "primary_p", "a_better_seeds"]}
                    fam[lab].update(n_articles=int(np.mean([len(Aa[s]) for s in Aa])), test="paired")
            for v, p in zip(fam.values(), holm(np.array([v["primary_p"] for v in fam.values()]))):
                v["p_holm"] = float(p)
            r.update(fam)
            res[ds][st] = r
            print(f"  {ds} {st} {100 * r['mean']:.2f} " + " | ".join(
                f"{lab} {100 * v['mean_diff']:+.2f} p={v.get('p_holm', v['primary_p']):.4f}" for lab, v in r.items() if isinstance(v, dict)))
    json.dump(res, open(SIG / "xlmr_ft_vs_all.json", "w"), indent=1, default=float)


STEPS = {"paired": step_paired, "paired_english": step_paired_english, "wronglinks": step_wronglinks,
         "fewshot": step_fewshot, "vs_all": step_vs_all}

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("steps", nargs="*", choices=list(STEPS) + ["all"])
    ap.add_argument("--baselines-dir", default=str(BASELINES_DIR))
    a = ap.parse_args()
    SIG.mkdir(parents=True, exist_ok=True)
    for s in (list(STEPS) if not a.steps or "all" in a.steps else a.steps):
        print(f"== {s}")
        STEPS[s](a)
