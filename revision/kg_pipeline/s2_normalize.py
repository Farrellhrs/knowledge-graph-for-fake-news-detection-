"""
Stage 2 - LLM entity normalization.

The original pipeline sent each article's entity list to Gemini with a prompt that
contains only the entity names (no article text). Because the prompt is
context-free, normalizing each *unique* mention once is equivalent and ~100x
cheaper, so we batch unique mentions across the corpus. The instruction text is
kept verbatim from graph_pipeline_indo.py; only the LLM backend changed
(OpenAI, model set by OPENAI_MODEL, JSON output; see kg_pipeline/llm.py).

Requires OPENAI_API_KEY in the environment.

    python -m revision.kg_pipeline.s2_normalize
"""

import json
import os
import sys
import threading
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from revision import config as C  # noqa: E402
from revision.parallel import threaded_map  # noqa: E402

PROMPT = """
        You are an expert entity normalizer for English news articles. Your task is to normalize and standardize the following extracted entities to improve their accuracy for knowledge graph construction.

        Instructions:
        1. Clean up any OCR errors or tokenization artifacts
        2. Expand abbreviations to full forms when appropriate
        3. Standardize proper nouns to their most common form
        4. For organizations, use official names
        5. For locations, use standard geographical names
        6. For persons, use proper name formatting
        7. Use proper English capitalization and spelling

        Original entities to normalize (JSON array):
        {entities}

        Please return the normalized entities in the following JSON format:
        {{
            "original_entity_1": "normalized_entity_1",
            "original_entity_2": "normalized_entity_2",
            ...
        }}

        Only return the JSON object, no additional text.
        """

BATCH = int(os.environ.get("LLM_BATCH", 80))  # mentions per request


def normalize_batch(client, names):
    from revision.kg_pipeline.llm import chat_json
    return chat_json(client, PROMPT.format(entities=json.dumps(names, ensure_ascii=False)))


def main(workers: int = 8):
    from openai import OpenAI

    if not os.environ.get("OPENAI_API_KEY"):
        sys.exit("OPENAI_API_KEY is not set: add it to the .env file in the repo root (see .env.example)")
    client = OpenAI()

    mentions = pd.read_parquet(C.NER_PATH)
    unique = sorted(mentions.loc[mentions["kept"], "clean_word"].unique().tolist())
    print(f"{len(unique):,} unique kept mentions")

    progress_path = C.KG_DIR / "s2_normalization_batches.jsonl"
    done = {}
    if progress_path.exists():
        for line in progress_path.open():
            try:
                done.update(json.loads(line)["mapping"])
            except json.JSONDecodeError:
                pass  # last line cut off by an interruption; that batch is simply redone
    todo = [m for m in unique if m not in done]
    batches = [todo[i:i + BATCH] for i in range(0, len(todo), BATCH)]
    print(f"{len(done):,} already normalized, {len(batches)} batches to go (model={C.OPENAI_MODEL})")

    lock = threading.Lock()
    tokens = [0, 0, 0]

    def run(names):
        for attempt in range(4):
            try:
                mapping, usage = normalize_batch(client, names)
                break
            except Exception as e:  # noqa: BLE001
                err = e
        else:
            return names, None, str(err)
        # The LLM may drop or rename keys; anything missing stays unnormalized.
        result = {n: {"normalized": str(mapping[n]).strip() if n in mapping and mapping[n] else n,
                      "llm_returned": n in mapping} for n in names}
        return names, result, usage

    with progress_path.open("a") as fh:
        for names, result, usage in threaded_map(run, batches, workers, "normalizing", ordered=False):
            if result is None:
                print(f"  batch failed after retries: {usage}")
                continue
            with lock:
                tokens[0] += usage[0]
                tokens[1] += usage[1]
                tokens[2] += usage[2]
                fh.write(json.dumps({"mapping": result}, ensure_ascii=False) + "\n")
                fh.flush()
                done.update(result)

    missing = [m for m in unique if m not in done]
    from revision.kg_pipeline.llm import temperature_used
    out = {"model": C.OPENAI_MODEL, "temperature": temperature_used(),
           "reasoning_effort": os.environ.get("OPENAI_REASONING_EFFORT", "model default"), "n_unique": len(unique), "n_failed_batches_mentions": len(missing),
           "mapping": done}
    with open(C.NORMALIZATION_PATH, "w") as f:
        json.dump(out, f, ensure_ascii=False)
    changed = sum(v["normalized"] != k for k, v in done.items())
    print(f"Saved normalization for {len(done):,} mentions ({changed:,} changed) -> {C.NORMALIZATION_PATH}")
    print(f"Tokens this run: input={tokens[0]:,} output={tokens[1]:,} (reasoning {tokens[2]:,}); "
          f"unresolved={len(missing)}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8, help="concurrent LLM requests")
    main(ap.parse_args().workers)
