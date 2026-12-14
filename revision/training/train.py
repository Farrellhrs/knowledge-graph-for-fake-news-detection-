"""
Train / evaluate one run.

    python -m revision.training.train --model ours      --seed 42
    python -m revision.training.train --model original  --seed 42   # original KAPALM: no centrality pruning
    python -m revision.training.train --model text_only --seed 42   # matched IndoBERT baseline (no KG)
    python -m revision.training.train --model ours --graph-variant noise_p50 --seed 42
    python -m revision.training.train --model ours --ablation wo_gp --seed 42
    python -m revision.training.train --model ours --k-shot 16 --seed 42      # few-shot protocol

Training procedure is the original one: AdamW lr 1e-5, linear warmup (500 steps)
and decay over 100 epochs, batch 32, grad-clip 1.0, model selection on validation
F1 (fake class), test once with the best checkpoint.

Outputs in WORK_DIR/runs/<run_name>/ (checkpoints) and
revision/results/runs/<run_name>/:
    results.json, training_log.csv, test_predictions.csv, val_predictions.csv
Interrupted runs resume from the last epoch checkpoint.

Few-shot (--k-shot k) follows few_shot/indomalay/kapalm_training_binary_indomalay_fewshot.py:
k articles per class for train and for validation (seed-dependent split, see
config.make_fewshot_split), all other articles are the test set, 50 epochs, 100
warmup steps, batch size min(32, |train|).
"""

import argparse
import functools
import copy
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, classification_report, precision_recall_fscore_support, roc_auc_score
from torch.utils.data import DataLoader
from transformers import AutoTokenizer
from transformers.optimization import get_linear_schedule_with_warmup

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from revision import config as C  # noqa: E402
from revision.training.data import (FeatureStore, LengthGroupedBatchSampler, NewsDataset, collate,  # noqa: E402
                                    load_graph_tensors, to_device)
from revision.training.models import KAPALM  # noqa: E402
from revision.training.precompute_features import feature_paths  # noqa: E402

BASE_CONFIG = {
    "model_name": C.TEXT_MODEL,  # IndoBERT; bert-base-uncased for KAPALM_DATA=politifact/gossipcop
    "max_seq_length": 512,
    "batch_size": 32,
    "learning_rate": 1e-5,
    "num_epochs": 100,
    "warmup_steps": 500,
    "max_grad_norm": 1.0,
    "hidden_dim": 768,
    "gat_heads": 8,
    "gat_dropout": 0.3,
    "classifier_dropout": 0.3,
    "pool_heads": 8,             # attentive graph pooling heads (paper section 4.2)
    "num_labels": 2,
}
ABLATIONS = {
    "full": {},
    "wo_gp": {"use_attentive_pooling": False},    # w/o attentive graph pooling: mean pooling instead
    "wo_in": {"use_interaction_node": False},     # w/o interaction node
    "no_fine": {"use_fine": False},               # submitted code's "w/o GP": drop the fine branch, concat(h, a)
    "fine_only": {"use_coarse": False},
}


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["ours", "original", "text_only"], required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--top-n", type=int, default=20, help="centrality top-N for --model ours")
    ap.add_argument("--fine-mode", choices=["first_degree", "legacy"], default="first_degree")
    ap.add_argument("--graph-variant", default="main")
    ap.add_argument("--ablation", choices=list(ABLATIONS), default="full")
    ap.add_argument("--k-shot", type=int, default=None, help="few-shot: k articles per class")
    ap.add_argument("--epochs", type=int, default=None, help="default 100 (full-scale) / 50 (few-shot)")
    ap.add_argument("--batch-size", type=int, default=BASE_CONFIG["batch_size"])
    ap.add_argument("--amp", choices=["auto", "bf16", "fp16", "off"], default="auto")
    ap.add_argument("--batching", choices=["length_grouped", "random"], default="length_grouped",
                    help="length_grouped: ~2x faster on this corpus (see data.LengthGroupedBatchSampler)")
    ap.add_argument("--no-feature-cache", action="store_true", help="run all IndoBERT layers every step")
    ap.add_argument("--encoder", default=None, help="HF text encoder (default: config TEXT_MODEL), e.g. xlm-roberta-base")
    ap.add_argument("--full-finetune", action="store_true",
                    help="train every encoder layer (implies --no-feature-cache; default 4 epochs, 10%% warmup, "
                         "encoder lr 2e-5 / new layers --head-lr, weight decay 0.01, as the fine-tuned baselines)")
    ap.add_argument("--lr", type=float, default=None, help="encoder lr (default 1e-5, or 2e-5 with --full-finetune)")
    ap.add_argument("--head-lr", type=float, default=1e-4, help="lr of the GAT/fusion layers with --full-finetune")
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--max-samples", type=int, default=None, help="subsample each split (smoke tests)")
    ap.add_argument("--run-name", default=None)
    return ap.parse_args()


def run_name(a):
    if a.run_name:
        return a.run_name
    parts = [a.model]
    if a.model == "ours":
        parts.append(f"top{a.top_n}")
    if a.model != "text_only":
        parts += [a.fine_mode, a.graph_variant]
        if a.ablation != "full":
            parts.append(a.ablation)
    if a.k_shot:
        parts.append(f"k{a.k_shot}")
    if a.full_finetune or a.encoder:
        tag = {"xlm-roberta-base": "xlmr", "xlm-roberta-large": "xlmrL"}.get(a.encoder, (a.encoder or "enc").split("/")[-1])
        parts.append(f"{tag}{'_ft' if a.full_finetune else ''}")
    parts.append(f"seed{a.seed}")
    return "_".join(parts)


def atomic_save(obj, path):
    """torch.save via a temp file, so an interruption never leaves a truncated checkpoint."""
    tmp = Path(str(path) + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def write_json_atomic(obj, path):
    tmp = Path(str(path) + ".tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2, default=str)
    os.replace(tmp, path)


def gpu_memory_bytes(device):
    """Memory currently held by this process on the accelerator (for the efficiency table)."""
    if device.type == "mps":
        return torch.mps.driver_allocated_memory()
    if device.type == "cuda":
        return torch.cuda.max_memory_allocated()
    return 0


def graph_size_stats(graphs, ids):
    """Node counts of the coarse (centrality-pruned) and fine (first-degree) graphs actually fed to the model."""
    c = np.array([graphs[i][0][0].size(0) for i in ids if i in graphs and graphs[i][0] is not None])
    f = np.array([graphs[i][1][0].size(0) for i in ids if i in graphs and graphs[i][1] is not None])
    stat = lambda a: {"mean": float(a.mean()), "median": float(np.median(a)), "p95": float(np.percentile(a, 95)),
                      "max": int(a.max())} if len(a) else None
    return {"coarse_nodes": stat(c), "fine_nodes": stat(f)}


def amp_dtype(choice, device):
    if choice == "off" or device.type == "cpu":
        return None
    if choice == "auto":
        # bf16 wherever supported (MPS, Ampere+ CUDA) so Mac and cloud-GPU runs use the same precision
        if device.type == "mps" or (device.type == "cuda" and torch.cuda.is_bf16_supported()):
            return torch.bfloat16
        return torch.float16
    return {"bf16": torch.bfloat16, "fp16": torch.float16}[choice]


@torch.no_grad()
def predict(model, loader, device, dtype):
    model.eval()
    ids, labels, probs = [], [], []
    for batch in loader:
        b = to_device(batch, device)
        logits = model(b, dtype)
        probs.append(F.softmax(logits.float(), dim=1)[:, 1].cpu())
        ids.append(batch["ids"])
        labels.append(batch["labels"])
    model.train()
    p = torch.cat(probs).numpy()
    return pd.DataFrame({"id": torch.cat(ids).numpy(), "label": torch.cat(labels).numpy(),
                         "prob_fake": p, "pred": (p >= 0.5).astype(int)})


def metrics(pred_df):
    y, yhat = pred_df["label"], pred_df["pred"]
    p, r, f1, _ = precision_recall_fscore_support(y, yhat, average="binary", zero_division=0)
    macro = precision_recall_fscore_support(y, yhat, average="macro", zero_division=0)[2]
    try:
        auc = roc_auc_score(y, pred_df["prob_fake"])
    except ValueError:
        auc = float("nan")
    return {"accuracy": accuracy_score(y, yhat), "precision": p, "recall": r, "f1": f1, "macro_f1": macro, "roc_auc": auc}


def main():
    a = parse_args()
    if a.full_finetune:
        a.no_feature_cache = True
    name = run_name(a)
    ckpt_dir = C.RUNS_DIR / name
    res_dir = C.RESULTS_DIR / "runs" / name
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)
    if (res_dir / "results.json").exists():
        print(f"{name}: already finished, skipping")
        return

    fewshot = a.k_shot is not None
    default_epochs = 50 if fewshot else (4 if a.full_finetune else BASE_CONFIG["num_epochs"])
    cfg = {**BASE_CONFIG, "num_epochs": a.epochs or default_epochs,
           "model_name": a.encoder or BASE_CONFIG["model_name"], "full_finetune": a.full_finetune,
           "learning_rate": a.lr or (2e-5 if a.full_finetune else BASE_CONFIG["learning_rate"]),
           "head_learning_rate": a.head_lr if a.full_finetune else None,
           "warmup_steps": 100 if fewshot else BASE_CONFIG["warmup_steps"],
           "batch_size": a.batch_size, "seed": a.seed, "k_shot": a.k_shot,
           "model": a.model, "text_only": a.model == "text_only",
           "centrality_top_n": a.top_n if a.model == "ours" else None,
           "fine_mode": a.fine_mode, "graph_variant": a.graph_variant, "ablation": a.ablation,
           "feature_cache": not a.no_feature_cache, "batching": a.batching, "split_seed": C.SPLIT_SEED,
           **ABLATIONS[a.ablation]}
    C.set_seed(a.seed)
    device = C.get_device()
    dtype = amp_dtype(a.amp, device)
    print(f"[{name}] device={device} amp={dtype}")

    df = C.load_dataset()
    if fewshot:
        train_df, val_df, test_df = C.make_fewshot_split(df, a.k_shot, a.seed)
    else:
        train_df, val_df, test_df = C.make_split(df)
    if a.max_samples:
        train_df, val_df, test_df = (d.sample(min(len(d), a.max_samples), random_state=0)
                                     for d in (train_df, val_df, test_df))

    graphs = None
    if not cfg["text_only"]:
        graphs = load_graph_tensors(a.graph_variant, cfg["centrality_top_n"], a.fine_mode)
        cov = {s: float(np.mean([i in graphs for i in d["id"]])) for s, d in
               [("train", train_df), ("val", val_df), ("test", test_df)]}
        print(f"graph coverage: {cov}")
        cfg["graph_coverage"] = cov
        cfg["graph_sizes_train"] = graph_size_stats(graphs, train_df["id"])

    # Unpruned graphs (original KAPALM: ~1,000 coarse nodes per article, 2.5 GB of tensors) do not fit a
    # 24 GB Mac with the default settings: every DataLoader worker holds its own copy of all graphs, and
    # the MPS allocator caches blocks for every batch shape. Neither changes what the model computes.
    large_graphs = graphs is not None and ((cfg["graph_sizes_train"]["coarse_nodes"] or {}).get("mean", 0) > 100)
    # with 'fork' (Linux) workers share the parent's graphs copy-on-write, so only spawn platforms need this
    if large_graphs and a.num_workers and torch.multiprocessing.get_start_method() != "fork":
        print(f"large graphs: DataLoader workers {a.num_workers} -> 0 (each worker would copy all graphs)")
        a.num_workers = 0
    empty_cache_every = 50 if (large_graphs and device.type == "mps") else 0
    cfg["dataloader_workers"] = a.num_workers
    cfg["mps_empty_cache_every"] = empty_cache_every

    if a.no_feature_cache:
        features, tokenizer = None, AutoTokenizer.from_pretrained(cfg["model_name"])
    else:
        fdir, _, meta = feature_paths(cfg["model_name"], cfg["max_seq_length"])
        if not meta.exists():
            sys.exit("feature cache missing: run `python -m revision.training.precompute_features` first")
        features, tokenizer = FeatureStore(fdir), None

    shuffle_gen = torch.Generator()

    def token_lengths(d):
        if features is not None:
            ids = d["id"].to_numpy()
            return features.offsets[ids + 1] - features.offsets[ids]
        return [len(x) for x in tokenizer(d["fulltext"].tolist(), truncation=True,
                                          max_length=cfg["max_seq_length"])["input_ids"]]

    def loader(d, shuffle, bs=cfg["batch_size"]):
        ds = NewsDataset(d, graphs, features, tokenizer, cfg["max_seq_length"])
        pad = tokenizer.pad_token_id if tokenizer is not None else 0  # XLM-R pads with 1, not 0
        common = dict(collate_fn=functools.partial(collate, pad_token_id=pad), num_workers=a.num_workers, persistent_workers=a.num_workers > 0)
        if a.batching == "length_grouped":
            sampler = LengthGroupedBatchSampler(token_lengths(d), bs, shuffle, shuffle_gen if shuffle else None)
            return DataLoader(ds, batch_sampler=sampler, **common)
        return DataLoader(ds, batch_size=bs, shuffle=shuffle, generator=shuffle_gen if shuffle else None, **common)

    train_loader = loader(train_df, True, min(cfg["batch_size"], len(train_df)))
    val_loader = loader(val_df, False, min(cfg["batch_size"], len(val_df)))
    test_loader = loader(test_df, False)

    model = KAPALM(cfg, use_feature_cache=not a.no_feature_cache).to(device)
    cfg["trainable_params"] = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if a.full_finetune:
        enc = [p for n, p in model.named_parameters() if n.startswith("bert.") and p.requires_grad]
        head = [p for n, p in model.named_parameters() if not n.startswith("bert.") and p.requires_grad]
        optimizer = torch.optim.AdamW([{"params": enc, "lr": cfg["learning_rate"]},
                                       {"params": head, "lr": cfg["head_learning_rate"]}], weight_decay=0.01)
        cfg["warmup_steps"] = int(0.1 * len(train_loader) * cfg["num_epochs"])
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"])
    scheduler = get_linear_schedule_with_warmup(optimizer, cfg["warmup_steps"], len(train_loader) * cfg["num_epochs"])
    scaler = torch.amp.GradScaler("cuda") if (device.type == "cuda" and dtype == torch.float16) else None

    # As in the original: best_val_f1 starts at 0, so a checkpoint is only taken once val F1 > 0;
    # if that never happens the final model is used.
    start_epoch, best_f1, log, train_time, peak_mem = 0, 0.0, [], 0.0, 0
    # Full-scale runs checkpoint every epoch and resume after an interruption. Few-shot runs
    # take minutes, so (like the original script) they keep the best state in memory and an
    # interrupted few-shot run simply restarts.
    last = ckpt_dir / "last.pt"
    best_state = None
    st = None
    if last.exists() and not fewshot:
        try:
            st = torch.load(last, map_location=device, weights_only=False)
        except Exception as e:  # noqa: BLE001
            print(f"could not read {last} ({e}); starting this run from scratch")
    if st is not None:
        model.load_state_dict(st["model"])
        optimizer.load_state_dict(st["optimizer"])
        scheduler.load_state_dict(st["scheduler"])
        torch.set_rng_state(st["rng_cpu"].cpu())  # map_location moved it to the GPU; the RNG state must be on CPU
        start_epoch, best_f1, log, train_time = st["epoch"] + 1, st["best_f1"], st["log"], st["train_time"]
        peak_mem = st.get("peak_mem", 0)
        print(f"resuming from epoch {start_epoch}")

    model.train()
    for epoch in range(start_epoch, cfg["num_epochs"]):
        t0 = time.perf_counter()
        shuffle_gen.manual_seed(a.seed * 1000 + epoch)  # same order per epoch whether or not the run resumed
        total, preds, labels = 0.0, [], []
        for step, batch in enumerate(train_loader):
            b = to_device(batch, device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(b, dtype)
            loss = F.cross_entropy(logits.float(), b["labels"])
            if scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
            else:
                loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["max_grad_norm"])
            if scaler:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            scheduler.step()
            if step % 50 == 0:
                peak_mem = max(peak_mem, gpu_memory_bytes(device))  # sampled before the cache is released
                if empty_cache_every:
                    torch.mps.empty_cache()
            total += loss.item()
            preds.append(logits.argmax(1).cpu())
            labels.append(batch["labels"])
        preds, labels = torch.cat(preds).numpy(), torch.cat(labels).numpy()
        val = metrics(predict(model, val_loader, device, dtype))
        dt = time.perf_counter() - t0
        train_time += dt
        row = {"epoch": epoch + 1, "train_loss": total / len(train_loader), "train_acc": accuracy_score(labels, preds),
               "train_f1": precision_recall_fscore_support(labels, preds, average="binary", zero_division=0)[2],
               **{f"val_{k}": v for k, v in val.items()}, "epoch_time_sec": dt}
        log.append(row)
        print(f"[{name}] epoch {epoch + 1}/{cfg['num_epochs']} loss={row['train_loss']:.4f} "
              f"val_f1={val['f1']:.4f} val_auc={val['roc_auc']:.4f} ({dt:.0f}s)", flush=True)
        if val["f1"] > best_f1:
            best_f1 = val["f1"]
            snapshot = {"model": copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()}),
                        "epoch": epoch, "val_f1": best_f1}
            if fewshot:
                best_state = snapshot
            else:
                atomic_save(snapshot, ckpt_dir / "best.pt")
        if not fewshot:
            atomic_save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                         "scheduler": scheduler.state_dict(), "rng_cpu": torch.get_rng_state(), "epoch": epoch,
                         "best_f1": best_f1, "log": log, "train_time": train_time, "peak_mem": peak_mem}, last)

    pd.DataFrame(log).to_csv(res_dir / "training_log.csv", index=False)
    if best_state is None and (ckpt_dir / "best.pt").exists():
        best_state = torch.load(ckpt_dir / "best.pt", map_location="cpu", weights_only=False)
    if best_state is None:  # val F1 never exceeded 0: use the final model, as the original did
        best_state = {"model": model.state_dict(), "epoch": cfg["num_epochs"] - 1, "val_f1": 0.0}
    best = best_state
    model.load_state_dict(best["model"])
    val_pred, test_pred = predict(model, val_loader, device, dtype), predict(model, test_loader, device, dtype)
    val_pred.to_csv(res_dir / "val_predictions.csv", index=False)
    test_pred.to_csv(res_dir / "test_predictions.csv", index=False)
    test = metrics(test_pred)
    report = classification_report(test_pred["label"], test_pred["pred"], target_names=["real", "fake"], digits=4)
    print(report)
    results = {"run": name, "best_epoch": int(best["epoch"]) + 1, "best_val_f1": best["val_f1"],
               **{f"test_{k}": v for k, v in test.items()}, "training_time_sec": train_time,
               "mean_epoch_time_sec": float(np.mean([r["epoch_time_sec"] for r in log])) if log else None,
               "peak_gpu_memory_gb": peak_mem / 1e9,
               "device": str(device), "config": cfg}
    (res_dir / "classification_report.txt").write_text(report)
    # results.json marks the run as finished, so it is written last and atomically
    write_json_atomic(results, res_dir / "results.json")
    last.unlink(missing_ok=True)  # finished; keep best.pt only (full-scale)
    if fewshot and ckpt_dir.exists() and not any(ckpt_dir.iterdir()):
        ckpt_dir.rmdir()
    print(f"[{name}] test F1={test['f1']:.4f} acc={test['accuracy']:.4f} -> {res_dir}")


if __name__ == "__main__":
    main()
