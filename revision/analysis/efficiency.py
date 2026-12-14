"""
Efficiency comparison (paper: "X x less GPU memory and Y% less training time than
KAPALM", "reduce each article's graph to fewer than N nodes").

Reads results/runs/*/results.json of the full-scale runs and reports, per system
(mean +/- std over seeds): seconds per epoch, total training hours, peak accelerator
memory, trainable parameters, and the size of the coarse / fine graphs fed to the model.
The headline ratios compare ours (top-20 pruning) with the original KAPALM (no pruning)
under identical settings (same encoder, feature cache, batching, hardware).

    python -m revision.analysis.efficiency
Outputs: revision/results/efficiency/{efficiency.csv, tables.md}
"""

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from revision import config as C  # noqa: E402

OUT = C.RESULTS_DIR / "efficiency"
OURS, ORIGINAL = "ours_top20_first_degree_main", "original_first_degree_main"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for f in sorted((C.RESULTS_DIR / "runs").glob("*/results.json")):
        r = json.load(open(f))
        m = re.match(r"(.+)_seed(\d+)$", f.parent.name)
        if not m or re.search(r"_k\d+$", m.group(1)):  # full-scale only
            continue
        cfg = r.get("config", {})
        sizes = cfg.get("graph_sizes_train") or {}
        rows.append({
            "system": m.group(1), "seed": int(m.group(2)),
            "sec_per_epoch": r.get("mean_epoch_time_sec"),
            "train_hours": r.get("training_time_sec", np.nan) / 3600,
            "peak_mem_gb": r.get("peak_gpu_memory_gb"),
            "trainable_params_m": cfg.get("trainable_params", np.nan) / 1e6,
            "coarse_nodes_mean": (sizes.get("coarse_nodes") or {}).get("mean"),
            "coarse_nodes_p95": (sizes.get("coarse_nodes") or {}).get("p95"),
            "fine_nodes_mean": (sizes.get("fine_nodes") or {}).get("mean"),
            "test_f1": r.get("test_f1"),
        })
    if not rows:
        print("no finished full-scale runs yet")
        return
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "efficiency.csv", index=False)
    agg = d.groupby("system").agg(["mean", "std"]).drop(columns="seed")
    lines = ["| System | Seeds | s / epoch | Training h | Peak memory GB | Trainable params (M) | "
             "Coarse nodes (mean / p95) | Fine nodes (mean) |", "|---|---|---|---|---|---|---|---|"]
    for s, g in d.groupby("system"):
        a = agg.loc[s]
        fmt = lambda c, p=1: "-" if pd.isna(a[(c, "mean")]) else f"{a[(c, 'mean')]:.{p}f}"
        lines.append(f"| {s} | {len(g)} | {fmt('sec_per_epoch', 0)} | {fmt('train_hours')} | {fmt('peak_mem_gb', 2)} | "
                     f"{fmt('trainable_params_m', 2)} | {fmt('coarse_nodes_mean')} / {fmt('coarse_nodes_p95', 0)} | "
                     f"{fmt('fine_nodes_mean')} |")
    if OURS in agg.index and ORIGINAL in agg.index:
        o, k = agg.loc[OURS], agg.loc[ORIGINAL]
        ratio = lambda c: k[(c, "mean")] / o[(c, "mean")] if o[(c, "mean")] else np.nan
        saving = lambda c: 100 * (1 - o[(c, "mean")] / k[(c, "mean")]) if k[(c, "mean")] else np.nan
        lines += ["", f"Ours vs original KAPALM: {ratio('peak_mem_gb'):.2f}x less peak memory, "
                      f"{saving('train_hours'):.1f}% less training time, "
                      f"{ratio('coarse_nodes_mean'):.1f}x smaller coarse graphs."]
    (OUT / "tables.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
