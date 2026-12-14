"""
Precompute the output of IndoBERT's frozen layers once.

In every KAPALM variant (and the matched text-only baseline) only the last encoder
layer of IndoBERT is trainable; embeddings, layers 0..10 and the pooler are frozen.
Their output is therefore a fixed function of the input, so we compute it once and
train on the cached input to layer 11. That makes a 100-epoch run on Apple Silicon
roughly 12x cheaper.

Only difference from running the full model every step: dropout inside the frozen
layers is off (eval mode). This applies equally to all compared models.
To run the original end-to-end path instead, use `train.py --no-feature-cache`.

Storage: float16 memmap of shape [total_tokens, 768] + per-article offsets.
Sequences are stored unpadded (truncation at 512 tokens, like the original).

    python -m revision.training.precompute_features
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from revision import config as C  # noqa: E402

MODEL_NAME = C.TEXT_MODEL  # IndoBERT, or bert-base-uncased for Politifact/Gossipcop
MAX_LEN = 512


def feature_paths(model_name=MODEL_NAME, max_len=MAX_LEN):
    d = C.FEATURE_DIR / f"{model_name.replace('/', '__')}_L{max_len}"
    return d, d / "hidden.f16", d / "meta.json"


def main(tokens_per_batch: int = 16384):
    from transformers import AutoModel, AutoTokenizer

    C.ensure_dirs()
    out_dir, hid_path, meta_path = feature_paths()
    if meta_path.exists():  # meta.json is written last, so its presence means the cache is complete
        print(f"feature cache already complete: {out_dir}")
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    df = C.load_dataset()
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    enc = tok(df["fulltext"].tolist(), truncation=True, max_length=MAX_LEN)["input_ids"]
    lengths = np.array([len(x) for x in enc], dtype=np.int64)
    offsets = np.concatenate([[0], np.cumsum(lengths)])
    total = int(offsets[-1])
    print(f"{len(df):,} articles, {total:,} tokens -> {total * 768 * 2 / 1e9:.1f} GB")

    device = C.get_device()
    model = AutoModel.from_pretrained(MODEL_NAME).to(device).eval()
    n_layers = model.config.num_hidden_layers
    hidden = np.memmap(hid_path, dtype=np.float16, mode="w+", shape=(total, model.config.hidden_size))

    order = np.argsort(lengths)
    batches, cur, cur_max = [], [], 0
    for i in order:
        if cur and max(cur_max, lengths[i]) * (len(cur) + 1) > tokens_per_batch:
            batches.append(cur)
            cur, cur_max = [], 0
        cur.append(i)
        cur_max = max(cur_max, lengths[i])
    if cur:
        batches.append(cur)

    with torch.no_grad():
        for b in tqdm(batches, desc="frozen IndoBERT layers"):
            L = int(lengths[b].max())
            ids = torch.zeros(len(b), L, dtype=torch.long)
            mask = torch.zeros(len(b), L, dtype=torch.long)
            for j, i in enumerate(b):
                ids[j, : lengths[i]] = torch.tensor(enc[i])
                mask[j, : lengths[i]] = 1
            out = model(input_ids=ids.to(device), attention_mask=mask.to(device), output_hidden_states=True)
            h = out.hidden_states[n_layers - 1].float().cpu().numpy()  # input to the last layer
            for j, i in enumerate(b):
                hidden[offsets[i]: offsets[i + 1]] = h[j, : lengths[i]].astype(np.float16)
    hidden.flush()
    tmp = Path(str(meta_path) + ".tmp")
    with open(tmp, "w") as f:
        json.dump({"model_name": MODEL_NAME, "max_len": MAX_LEN, "hidden_size": model.config.hidden_size,
                   "frozen_layers": n_layers - 1, "n_articles": len(df), "total_tokens": total,
                   "offsets": offsets.tolist()}, f)
    tmp.replace(meta_path)  # atomic: meta.json marks the cache as complete
    print(f"saved -> {out_dir}")


if __name__ == "__main__":
    main()
