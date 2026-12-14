"""
Export the exact data splits so co-authors can run their baselines on identical
train/val/test articles with the shared seeds (required for paired tests).

Writes revision/results/splits/:
  dataset_with_ids.csv           id,label,source  (id = row index of the 56k CSV)
  fullscale_split.csv            id,split          (one split, seed 42, used with all 10 seeds)
  fewshot/k{k}_seed{seed}.csv    id,split          train + val articles only; every other id is test
  seeds.txt                      the 10 shared seeds

    python -m revision.export_splits
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from revision import config as C  # noqa: E402


def main():
    out = C.RESULTS_DIR / "splits"
    (out / "fewshot").mkdir(parents=True, exist_ok=True)
    df = C.load_dataset()
    df[["id", "label", "source"]].to_csv(out / "dataset_with_ids.csv", index=False)
    tr, va, te = C.make_split(df)
    pd.concat([tr[["id"]].assign(split="train"), va[["id"]].assign(split="val"), te[["id"]].assign(split="test")]) \
        .sort_values("id").to_csv(out / "fullscale_split.csv", index=False)
    for k in C.FEWSHOT_KS:
        for s in C.SEEDS:
            tr, va, _ = C.make_fewshot_split(df, k, s)
            pd.concat([tr[["id"]].assign(split="train"), va[["id"]].assign(split="val")]) \
                .to_csv(out / "fewshot" / f"k{k}_seed{s}.csv", index=False)
    (out / "seeds.txt").write_text("\n".join(map(str, C.SEEDS)) + "\n")
    print(f"splits written to {out}")


if __name__ == "__main__":
    main()
