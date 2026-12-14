"""
Statistical significance of score differences between systems trained with the same
10 random seeds (config.SEEDS).

Every test is run for three metrics, all computed from the saved test predictions:
  f1        F1 of the fake class           -> results/significance/significance.md
  macro_f1  mean of fake- and real-class F1 -> results/significance/significance_macro_f1.md
  accuracy                                  -> results/significance/significance_accuracy.md
Report the one the paper's tables use.

A "system" is a run directory name in results/runs/ without its `_seed<k>` suffix:
    ours_top20_first_degree_main, original_first_degree_main, text_only, indobert_ft,
    and the same names with `_k<k>` for few-shot (e.g. ours_top20_first_degree_main_k16).
Co-authors' baselines are included automatically if they are saved in the same format
(results/runs/<system>[_k<k>]_seed<seed>/test_predictions.csv with columns
id,label,pred,prob_fake), see revision/README.md.

Settings are analysed separately: full-scale, and each few-shot k. Within a setting,
our model is compared with every other system, paired by seed:
  * mean +/- std and trimmed mean +/- std (max and min removed, as in the paper)
  * paired t-test and Wilcoxon signed-rank test over seeds; effect size d_z
  * exact McNemar test per seed on the paired predictions
  * full-scale only (all seeds share one test set):
      paired bootstrap over test articles of the seed-averaged F1 difference, and a
      hierarchical bootstrap over seeds x articles (primary test, 10,000 resamples)
  * few-shot (test set depends on the seed): the paired t-test is the primary test
  * Holm-Bonferroni correction of the primary p-values within each setting
Bootstrap p-values are two-sided: 2 * min(P(diff <= 0), P(diff >= 0)).

    python -m revision.analysis.significance
    python -m revision.analysis.significance --compare ours_top20_first_degree_main text_only
    python -m revision.analysis.significance --metric macro_f1      # one metric only
"""

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from revision import config as C  # noqa: E402

RUNS = C.RESULTS_DIR / "runs"
OUT = C.RESULTS_DIR / "significance"
OURS = "ours_top20_first_degree_main"
# graph-variant runs are analysed in kg_impact.py, not here
EXCLUDE = re.compile(r"_(noise_p\d+|filtered|filtered_strict|raw_links)(_|$)")


def load_systems():
    systems = defaultdict(dict)
    for d in sorted(RUNS.glob("*")):
        f = d / "test_predictions.csv"
        m = re.match(r"(.+)_seed(\d+)$", d.name)
        if f.exists() and m:
            systems[m.group(1)][int(m.group(2))] = pd.read_csv(f).sort_values("id").reset_index(drop=True)
    return systems


def setting_of(system):
    m = re.search(r"_k(\d+)$", system)
    return (f"k{m.group(1)}", system[: m.start()]) if m else ("full", system)


def f1_from_counts(tp, fp, fn):
    denom = 2 * tp + fp + fn
    return np.where(denom > 0, 2 * tp / np.maximum(denom, 1), 0.0)


METRICS = ("f1", "macro_f1", "accuracy")
METRIC_NAMES = {"f1": "F1 (fake)", "macro_f1": "Macro-F1", "accuracy": "Accuracy"}


def indicators(pred_df):
    """Per-article tp, fp, fn, tn indicators (fake = positive class)."""
    y, p = pred_df["label"].to_numpy(), pred_df["pred"].to_numpy()
    return ((y == 1) & (p == 1)).astype(np.float64), ((y == 0) & (p == 1)).astype(np.float64), \
        ((y == 1) & (p == 0)).astype(np.float64), ((y == 0) & (p == 0)).astype(np.float64)


def score_from_counts(tp, fp, fn, tn, metric="f1"):
    if metric == "f1":
        return f1_from_counts(tp, fp, fn)
    if metric == "macro_f1":
        return (f1_from_counts(tp, fp, fn) + f1_from_counts(tn, fn, fp)) / 2
    if metric == "accuracy":
        return (tp + tn) / np.maximum(tp + fp + fn + tn, 1)
    raise ValueError(f"unknown metric {metric}")


def score(pred_df, metric="f1"):
    return float(score_from_counts(*(x.sum() for x in indicators(pred_df)), metric))


def f1(pred_df):
    return score(pred_df, "f1")


def trimmed(scores):
    s = np.sort(np.asarray(scores))
    s = s[1:-1] if len(s) > 2 else s
    return float(s.mean()), float(s.std())  # population std, as in the original few-shot script


def boot_p(diffs):
    return float(min(1.0, 2 * min((diffs <= 0).mean(), (diffs >= 0).mean())))


def compare(A, B, n_boot=10000, seed=0, metric="f1"):
    seeds = sorted(set(A) & set(B))
    if len(seeds) < 2:
        return None
    for s in seeds:
        if not (A[s]["id"].to_numpy() == B[s]["id"].to_numpy()).all():
            raise ValueError(f"seed {s}: systems were evaluated on different test articles")
    fa = np.array([score(A[s], metric) for s in seeds])
    fb = np.array([score(B[s], metric) for s in seeds])
    d = fa - fb
    sd = d.std(ddof=1)
    tcrit = stats.t.ppf(.975, len(d) - 1)
    res = {
        "metric": metric, "seeds": seeds, "n_seeds": len(seeds), "f1_A": fa.round(5).tolist(), "f1_B": fb.round(5).tolist(),
        "mean_A": float(fa.mean()), "std_A": float(fa.std(ddof=1)),
        "mean_B": float(fb.mean()), "std_B": float(fb.std(ddof=1)),
        "trimmed_A": trimmed(fa), "trimmed_B": trimmed(fb),
        "mean_diff": float(d.mean()),
        "diff_ci95_t": [float(d.mean() - tcrit * sd / np.sqrt(len(d))), float(d.mean() + tcrit * sd / np.sqrt(len(d)))],
        "paired_t_p": float(stats.ttest_rel(fa, fb).pvalue) if sd > 0 else (0.0 if d.mean() != 0 else 1.0),
        "wilcoxon_p": float(stats.wilcoxon(fa, fb).pvalue) if np.any(d != 0) else 1.0,
        "effect_size_dz": float(d.mean() / sd) if sd > 0 else float("inf"),
        "a_better_seeds": int((d > 0).sum()),
    }

    mc = []
    for s in seeds:
        y = A[s]["label"].to_numpy()
        ca, cb = A[s]["pred"].to_numpy() == y, B[s]["pred"].to_numpy() == y
        b01, b10 = int((ca & ~cb).sum()), int((~ca & cb).sum())
        p = stats.binomtest(min(b01, b10), b01 + b10, 0.5).pvalue if b01 + b10 > 0 else 1.0
        mc.append({"seed": s, "A_right_B_wrong": b01, "A_wrong_B_right": b10, "p": float(p)})
    res["mcnemar"] = mc

    shared_test_set = all((A[s]["id"].to_numpy() == A[seeds[0]]["id"].to_numpy()).all() for s in seeds) \
        if len({len(A[s]) for s in seeds}) == 1 else False
    res["shared_test_set"] = bool(shared_test_set)
    if shared_test_set:
        ia = np.stack([np.stack(indicators(A[s])) for s in seeds])  # [S, 4, n]
        ib = np.stack([np.stack(indicators(B[s])) for s in seeds])
        S, n = len(seeds), ia.shape[-1]
        rng = np.random.default_rng(seed)
        ex, hier = [], []
        for start in range(0, n_boot, 500):
            k = min(500, n_boot - start)
            w = rng.multinomial(n, np.full(n, 1.0 / n), size=k).astype(np.float64)
            ca_ = np.einsum("scn,kn->ksc", ia, w)
            cb_ = np.einsum("scn,kn->ksc", ib, w)
            fa_b = score_from_counts(ca_[..., 0], ca_[..., 1], ca_[..., 2], ca_[..., 3], metric)
            fb_b = score_from_counts(cb_[..., 0], cb_[..., 1], cb_[..., 2], cb_[..., 3], metric)
            ex.append(fa_b.mean(1) - fb_b.mean(1))
            si = rng.integers(0, S, size=(k, S))
            hier.append(np.take_along_axis(fa_b - fb_b, si, axis=1).mean(1))
        ex, hier = np.concatenate(ex), np.concatenate(hier)
        res["example_bootstrap"] = {"ci95": np.percentile(ex, [2.5, 97.5]).tolist(), "p": boot_p(ex)}
        res["hierarchical_bootstrap"] = {"ci95": np.percentile(hier, [2.5, 97.5]).tolist(), "p": boot_p(hier)}
        res["primary_test"], res["primary_p"] = "hierarchical_bootstrap", res["hierarchical_bootstrap"]["p"]
        res["primary_ci95"] = res["hierarchical_bootstrap"]["ci95"]
    else:
        res["primary_test"], res["primary_p"], res["primary_ci95"] = "paired_t", res["paired_t_p"], res["diff_ci95_t"]
    return res


def holm(pvals):
    order = np.argsort(pvals)
    adj = np.empty(len(pvals))
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(pvals) - rank) * pvals[i])
        adj[i] = min(1.0, running)
    return adj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--compare", nargs=2, action="append", metavar=("A", "B"),
                    help="explicit pairs instead of 'ours vs every other system'")
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--metric", choices=METRICS, action="append",
                    help="metric(s) to test (default: all three, one output file each)")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    systems = load_systems()
    for metric in a.metric or METRICS:
        run_metric(systems, metric, a.compare, a.n_boot)


def run_metric(systems, metric, compare_pairs, n_boot):
    suffix = "" if metric == "f1" else f"_{metric}"
    mname = METRIC_NAMES[metric]

    by_setting = defaultdict(dict)
    for name, runs in systems.items():
        setting, base = setting_of(name)
        if not EXCLUDE.search(base):
            by_setting[setting][base] = name

    summary, comparisons = {}, defaultdict(dict)
    for setting, members in by_setting.items():
        for base, name in members.items():
            scores = [score(x, metric) for x in systems[name].values()]
            summary[name] = {"metric": metric, "setting": setting, "seeds": sorted(systems[name]), "f1_mean": float(np.mean(scores)),
                             "f1_std": float(np.std(scores, ddof=1)) if len(scores) > 1 else None,
                             "f1_trimmed_mean": trimmed(scores)[0], "f1_trimmed_std": trimmed(scores)[1]}
        if compare_pairs:
            pairs = [(x, y) for x, y in compare_pairs if x in systems and y in systems and setting_of(x)[0] == setting]
        else:
            ours = members.get(OURS)
            pairs = [(ours, other) for base, other in members.items() if ours and other != ours]
        for x, y in pairs:
            r = compare(systems[x], systems[y], n_boot, metric=metric)
            if r:
                comparisons[setting][f"{x} vs {y}"] = r
        if comparisons[setting]:
            adj = holm(np.array([r["primary_p"] for r in comparisons[setting].values()]))
            for r, p in zip(comparisons[setting].values(), adj):
                r["primary_p_holm"] = float(p)

    json.dump({"systems": summary, "comparisons": comparisons}, open(OUT / f"significance{suffix}.json", "w"), indent=2)

    order = ["full"] + [f"k{k}" for k in C.FEWSHOT_KS]
    lines = [f"## {mname}", ""]  # in the JSON, keys named f1_* hold this metric
    for setting in sorted(by_setting, key=lambda s: order.index(s) if s in order else 99):
        lines += [f"### {'Full-scale' if setting == 'full' else setting + '-shot'}", "",
                  f"| System | Seeds | {mname} mean ± std | {mname} trimmed mean ± std |", "|---|---|---|---|"]
        rows = [(n, v) for n, v in summary.items() if v["setting"] == setting]
        for n, v in sorted(rows, key=lambda kv: -kv[1]["f1_mean"]):
            std = f"{100 * v['f1_std']:.2f}" if v["f1_std"] is not None else "-"
            lines.append(f"| {n} | {len(v['seeds'])} | {100 * v['f1_mean']:.2f} ± {std} | "
                         f"{100 * v['f1_trimmed_mean']:.2f} ± {100 * v['f1_trimmed_std']:.2f} |")
        if comparisons.get(setting):
            lines += ["", f"| Comparison | Δ{mname} (pts) | 95% CI | Primary test | p | p (Holm) | p paired t | p Wilcoxon | "
                          "seeds A>B | McNemar p<0.05 |", "|---|---|---|---|---|---|---|---|---|---|"]
            for name, r in comparisons[setting].items():
                ci = r["primary_ci95"]
                lines.append(
                    f"| {name} | {100 * r['mean_diff']:+.2f} | [{100 * ci[0]:+.2f}, {100 * ci[1]:+.2f}] | "
                    f"{r['primary_test']} | {r['primary_p']:.4f} | {r['primary_p_holm']:.4f} | {r['paired_t_p']:.4f} | "
                    f"{r['wilcoxon_p']:.4f} | {r['a_better_seeds']}/{r['n_seeds']} | "
                    f"{sum(m['p'] < 0.05 for m in r['mcnemar'])}/{r['n_seeds']} |")
        lines.append("")
    (OUT / f"significance{suffix}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
