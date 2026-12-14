"""
Standard IndoBERT baseline: full fine-tuning of indolem/indobert-base-uncased with a
sequence-classification head (all layers trainable). Same split and output format
as train.py so it plugs into significance.py.

    python -m revision.training.train_indobert_ft --seed 42
    python -m revision.training.train_indobert_ft --seed 42 --k-shot 16   # few-shot split, 50 epochs
"""

import argparse
import sys
import time
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from transformers.optimization import get_linear_schedule_with_warmup

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from revision import config as C  # noqa: E402
from revision.training.data import LengthGroupedBatchSampler, NewsDataset, collate, to_device  # noqa: E402
from revision.training.train import amp_dtype, atomic_save, metrics, write_json_atomic  # noqa: E402


@torch.no_grad()
def predict(model, loader, device, dtype):
    model.eval()
    rows = []
    for batch in loader:
        b = to_device(batch, device)
        with torch.autocast(device.type, dtype=dtype or torch.float32, enabled=dtype is not None):
            logits = model(input_ids=b["input_ids"], attention_mask=b["attention_mask"]).logits
        p = F.softmax(logits.float(), 1)[:, 1].cpu().numpy()
        rows.append(pd.DataFrame({"id": batch["ids"].numpy(), "label": batch["labels"].numpy(),
                                  "prob_fake": p, "pred": (p >= 0.5).astype(int)}))
    model.train()
    return pd.concat(rows, ignore_index=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--k-shot", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=None, help="default 4 (full-scale) / 50 (few-shot)")
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--model-name", default="indolem/indobert-base-uncased", help="e.g. xlm-roberta-base")
    ap.add_argument("--amp", choices=["auto", "bf16", "fp16", "off"], default="auto")
    ap.add_argument("--max-samples", type=int, default=None)
    a = ap.parse_args()

    a.epochs = a.epochs or (50 if a.k_shot else 4)
    tag = {"indolem/indobert-base-uncased": "indobert", "xlm-roberta-base": "xlmr"}.get(a.model_name, a.model_name.split("/")[-1])
    name = f"{tag}_ft_k{a.k_shot}_seed{a.seed}" if a.k_shot else f"{tag}_ft_seed{a.seed}"
    res_dir = C.RESULTS_DIR / "runs" / name
    ckpt_dir = C.RUNS_DIR / name
    res_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    if (res_dir / "results.json").exists():
        print(f"{name}: already finished, skipping")
        return

    C.set_seed(a.seed)
    device = C.get_device()
    dtype = amp_dtype(a.amp, device)
    model_name = a.model_name
    tok = AutoTokenizer.from_pretrained(model_name)
    df = C.load_dataset()
    tr, va, te = C.make_fewshot_split(df, a.k_shot, a.seed) if a.k_shot else C.make_split(df)
    if a.max_samples:
        tr, va, te = (d.sample(min(len(d), a.max_samples), random_state=0) for d in (tr, va, te))
    gen = torch.Generator().manual_seed(a.seed)

    def loader(d, shuffle):  # length-grouped batches, as in train.py
        lengths = [len(x) for x in tok(d["fulltext"].tolist(), truncation=True, max_length=512)["input_ids"]]
        sampler = LengthGroupedBatchSampler(lengths, min(a.batch_size, len(d)), shuffle, gen if shuffle else None)
        return DataLoader(NewsDataset(d, tokenizer=tok, max_len=512), batch_sampler=sampler,
                          collate_fn=lambda items: collate(items, tok.pad_token_id))

    trl, val, tel = loader(tr, True), loader(va, False), loader(te, False)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    steps = len(trl) * a.epochs
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)

    best, log, t_train = -1.0, [], 0.0
    for epoch in range(a.epochs):
        t0 = time.perf_counter()
        total = 0.0
        for i, batch in enumerate(trl):
            b = to_device(batch, device)
            with torch.autocast(device.type, dtype=dtype or torch.float32, enabled=dtype is not None):
                logits = model(input_ids=b["input_ids"], attention_mask=b["attention_mask"]).logits
            loss = F.cross_entropy(logits.float(), b["labels"])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            total += loss.item()
            if (i + 1) % 200 == 0:
                print(f"[{name}] epoch {epoch + 1} step {i + 1}/{len(trl)} loss={total / (i + 1):.4f}", flush=True)
        vm = metrics(predict(model, val, device, dtype))
        dt = time.perf_counter() - t0
        t_train += dt
        log.append({"epoch": epoch + 1, "train_loss": total / len(trl), **{f"val_{k}": v for k, v in vm.items()},
                    "epoch_time_sec": dt})
        print(f"[{name}] epoch {epoch + 1} val_f1={vm['f1']:.4f} ({dt:.0f}s)", flush=True)
        if vm["f1"] > best:
            best = vm["f1"]
            atomic_save({"model": model.state_dict(), "epoch": epoch}, ckpt_dir / "best.pt")

    model.load_state_dict(torch.load(ckpt_dir / "best.pt", map_location=device, weights_only=False)["model"])
    vp, tp = predict(model, val, device, dtype), predict(model, tel, device, dtype)
    vp.to_csv(res_dir / "val_predictions.csv", index=False)
    tp.to_csv(res_dir / "test_predictions.csv", index=False)
    pd.DataFrame(log).to_csv(res_dir / "training_log.csv", index=False)
    tm = metrics(tp)
    write_json_atomic({"run": name, "best_val_f1": best, **{f"test_{k}": v for k, v in tm.items()},
                       "training_time_sec": t_train, "device": str(device),
                       "config": {"model_name": model_name, "lr": a.lr, "epochs": a.epochs, "batch_size": a.batch_size,
                                  "seed": a.seed, "k_shot": a.k_shot, "max_len": 512, "fine_tuning": "full", "batching": "length_grouped",
                                  "split_seed": C.SPLIT_SEED}},
                      res_dir / "results.json")  # finished marker, written last
    print(f"[{name}] test F1={tm['f1']:.4f}")


if __name__ == "__main__":
    main()
