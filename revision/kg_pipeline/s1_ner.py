"""
Stage 1 - Named-entity extraction (BERT NER), same settings as graph_pipeline_indo.py:
cahya/bert-base-indonesian-NER, aggregation_strategy='simple', text truncated to
1500 chars, a mention is kept if len(clean_word) > 2 and score > 0.5.

All raw NER spans are stored (not just kept ones) so the error analysis can
report what the confidence/length filter removes.

    python -m revision.kg_pipeline.s1_ner
"""

import sys
from pathlib import Path

import pandas as pd
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from revision import config as C  # noqa: E402


def main(batch_size: int = 32, chunk: int = 2048):
    from transformers import AutoModelForTokenClassification, AutoTokenizer, pipeline

    C.ensure_dirs()
    df = C.load_dataset()
    part_dir = C.KG_DIR / "s1_parts"
    part_dir.mkdir(exist_ok=True)

    device = C.get_device()
    ner = pipeline(
        "ner",
        model=AutoModelForTokenClassification.from_pretrained(C.NER_MODEL),
        tokenizer=AutoTokenizer.from_pretrained(C.NER_MODEL),
        aggregation_strategy="simple",
        device=device,
    )

    # The original 1500-char cut assumed < 512 tokens; long lowercase Malay text can
    # exceed that and crashed the original pipeline. Cut at the 510th token instead
    # and record which articles needed it.
    tok = ner.tokenizer
    texts, token_cut = [], []
    for t in df["fulltext"].str[: C.NER_MAX_CHARS]:
        enc = tok(t, add_special_tokens=False, return_offsets_mapping=True)
        if len(enc["input_ids"]) > 510:
            t = t[: enc["offset_mapping"][509][1]]
            token_cut.append(True)
        else:
            token_cut.append(False)
        texts.append(t)
    pd.DataFrame({"id": df["id"], "ner_token_truncated": token_cut}).to_parquet(
        C.KG_DIR / "s1_truncation.parquet", index=False)
    print(f"{sum(token_cut):,} articles exceeded 510 tokens within {C.NER_MAX_CHARS} chars")
    ids = df["id"].tolist()
    for start in tqdm(range(0, len(df), chunk), desc="NER chunks"):
        out_path = part_dir / f"part_{start:06d}.parquet"
        if out_path.exists():
            continue
        batch_texts = texts[start: start + chunk]
        results = ner(batch_texts, batch_size=batch_size)
        rows = []
        for article_id, ents in zip(ids[start: start + chunk], results):
            for k, e in enumerate(ents):
                clean = e["word"].replace("##", "").strip()
                rows.append({
                    "id": article_id,
                    "order": k,
                    "word": e["word"],
                    "clean_word": clean,
                    "entity_group": e["entity_group"],
                    "score": float(e["score"]),
                    "start": int(e["start"]) if e["start"] is not None else -1,
                    "end": int(e["end"]) if e["end"] is not None else -1,
                    "kept": len(clean) > C.NER_MIN_LEN - 1 and float(e["score"]) > C.NER_MIN_SCORE,
                })
        pd.DataFrame(rows, columns=["id", "order", "word", "clean_word", "entity_group", "score",
                                    "start", "end", "kept"]).to_parquet(out_path.with_suffix(".tmp"), index=False)
        out_path.with_suffix(".tmp").rename(out_path)

    mentions = pd.concat([pd.read_parquet(p) for p in sorted(part_dir.glob("part_*.parquet"))],
                         ignore_index=True)
    mentions.to_parquet(C.NER_PATH, index=False)
    print(f"Saved {len(mentions):,} raw mentions ({mentions['kept'].sum():,} kept) "
          f"for {mentions['id'].nunique():,} articles -> {C.NER_PATH}")


if __name__ == "__main__":
    main()
