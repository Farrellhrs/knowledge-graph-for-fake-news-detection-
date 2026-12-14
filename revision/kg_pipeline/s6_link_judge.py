"""
Stage 6 - Estimate entity-linking (and normalization) precision on a sample.

1. `sample`  draws a stratified sample of linked mentions (language x automatic
             verdict from s5) and writes
             results/kg_error_analysis/link_annotation_sheet.csv
             for human annotation (columns human_link_correct / human_norm_correct:
             1 = correct, 0 = incorrect, blank = cannot tell).
2. `judge`   asks an LLM judge (OPENAI_MODEL) the same questions, with the article
             snippet as context.
3. `score`   reports precision with Wilson 95% CIs, re-weighted from strata to the
             full population of links, and LLM-vs-human agreement (Cohen's kappa)
             once the sheet has been filled in.

    python -m revision.kg_pipeline.s6_link_judge sample --n 600
    python -m revision.kg_pipeline.s6_link_judge judge
    python -m revision.kg_pipeline.s6_link_judge score
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from revision import config as C  # noqa: E402
from revision.parallel import threaded_map  # noqa: E402

OUT = C.RESULTS_DIR / "kg_error_analysis"
SHEET = OUT / "link_annotation_sheet.csv"
JUDGED = OUT / "link_llm_judgements.csv"

JUDGE_PROMPT = """You are verifying an automatic entity-linking system for {corpus}.

Article excerpt (around the mention):
\"\"\"{snippet}\"\"\"

Mention extracted by NER: "{raw}" (NER type: {etype})
Mention after LLM normalization: "{norm}"
Wikidata item it was linked to: {qid} - "{label}" ({desc})

Answer two questions:
1. norm_correct: Does the normalized form refer to the same thing as the mention in this article? (1 yes, 0 no)
2. link_correct: Is the Wikidata item the entity the article actually refers to? (1 yes, 0 no). If the mention is
   not a named entity at all (e.g. a date, number, common noun), the link is incorrect (0).
Use null if it is impossible to tell.

Return JSON: {{"norm_correct": 0|1|null, "link_correct": 0|1|null, "reason": "<one short sentence>"}}"""


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan, np.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, c - h, c + h


def sample(n, seed=13, force=False):
    if SHEET.exists() and not force:
        print(f"{SHEET} already exists (it may contain human labels); not overwriting. Use --force to redraw.")
        return
    lq = pd.read_parquet(OUT / "link_quality.parquet")
    df = C.load_dataset()[["id", "fulltext", "language", "source", "label"]]
    lq = lq.merge(df, on="id")
    strata = lq.groupby(["language", "verdict"])
    per = max(1, n // strata.ngroups)
    s = pd.concat([g.sample(min(len(g), per), random_state=seed) for _, g in strata], ignore_index=True)
    pop = lq.groupby(["language", "verdict"]).size().rename("stratum_population").reset_index()
    s = s.merge(pop, on=["language", "verdict"])
    s["snippet"] = s["fulltext"].str[:600]
    s["human_norm_correct"] = ""
    s["human_link_correct"] = ""
    s["human_notes"] = ""
    cols = ["id", "order", "language", "source", "snippet", "raw_name", "entity_type", "normalized_name", "qid",
            "wd_label", "wd_description", "verdict", "stratum_population",
            "human_norm_correct", "human_link_correct", "human_notes"]
    s[cols].sample(frac=1, random_state=seed).to_csv(SHEET, index=False)  # shuffled: hides the verdict ordering
    print(f"wrote {len(s)} rows -> {SHEET}")


def mention_window(text, raw, width=700):
    """~width characters of the NER input around the first occurrence of the mention (case-insensitive)."""
    t = text[: C.NER_MAX_CHARS]
    pos = t.lower().find(raw.lower())
    if pos < 0:
        return t[:width]
    start = max(0, min(pos - width // 2, len(t) - width))
    return ("..." if start else "") + t[start:start + width] + ("..." if start + width < len(t) else "")


def judge(workers=8):
    from openai import OpenAI

    from revision.kg_pipeline.llm import chat_json
    if not os.environ.get("OPENAI_API_KEY"):
        sys.exit("OPENAI_API_KEY is not set: add it to the .env file in the repo root (see .env.example)")
    client = OpenAI()
    s = pd.read_csv(SHEET)
    # The judge sees a window around the mention (NER reads the first NER_MAX_CHARS characters, so a mention
    # can lie beyond the sheet's 600-character snippet, which would make a correct link look wrong).
    text = C.load_dataset().set_index("id")["fulltext"]
    s["context"] = [mention_window(text[i], raw) for i, raw in zip(s["id"], s["raw_name"].astype(str))]

    def one(r):
        prompt = JUDGE_PROMPT.format(corpus=C.CORPUS_DESCRIPTION, snippet=r.context, raw=r.raw_name, etype=r.entity_type, norm=r.normalized_name,
                                     qid=r.qid, label=r.wd_label, desc=r.wd_description)
        for _ in range(3):
            try:
                j, _ = chat_json(client, prompt)
                return {"id": r.id, "order": r.order, "llm_norm_correct": j.get("norm_correct"),
                        "llm_link_correct": j.get("link_correct"), "llm_reason": j.get("reason", "")}
            except Exception as e:  # noqa: BLE001
                err = str(e)
        return {"id": r.id, "order": r.order, "llm_norm_correct": None, "llm_link_correct": None,
                "llm_reason": f"ERROR {err}"}

    prev = pd.read_csv(JUDGED) if JUDGED.exists() else pd.DataFrame(columns=["id", "order", "llm_reason"])
    prev = prev[~prev["llm_reason"].astype(str).str.startswith("ERROR")]  # keep good judgements, redo errors
    done = set(zip(prev["id"], prev["order"]))
    todo = [r for r in s.itertuples(index=False) if (r.id, r.order) not in done]
    rows = prev.to_dict("records")
    try:
        for row in threaded_map(one, todo, workers, "LLM judge"):
            rows.append(row)
    finally:  # save progress even when interrupted
        pd.DataFrame(rows).to_csv(JUDGED, index=False)
    print(f"-> {JUDGED} (model={C.OPENAI_MODEL})")
    errors = [r["llm_reason"] for r in rows if str(r["llm_reason"]).startswith("ERROR")]
    if errors:  # failed rows are retried on the next run
        sys.exit(f"{len(errors)}/{len(rows)} judgements failed, e.g. {errors[0][:300]}")


def _estimate(s, col):
    """Per-stratum precision + population-weighted overall precision."""
    d = s[s[col].isin([0, 1, 0.0, 1.0])].copy()
    d[col] = d[col].astype(int)
    rows = []
    for (lang, verdict), g in d.groupby(["language", "verdict"]):
        p, lo, hi = wilson(g[col].sum(), len(g))
        rows.append({"language": lang, "verdict": verdict, "n": len(g), "precision": p, "ci_low": lo, "ci_high": hi,
                     "population": int(g["stratum_population"].iloc[0])})
    if not rows:  # nothing judged yet (e.g. every LLM call failed)
        return {"by_stratum": [], "annotated": 0}
    t = pd.DataFrame(rows)
    out = {"by_stratum": t.round(4).to_dict("records")}
    for lang in ["all"] + sorted(t["language"].unique()):
        tt = t if lang == "all" else t[t["language"] == lang]
        if len(tt):
            w = tt["population"] / tt["population"].sum()
            p = float((w * tt["precision"]).sum())
            # variance of a stratified estimator
            var = float((w ** 2 * tt["precision"] * (1 - tt["precision"]) / tt["n"]).sum())
            out[f"weighted_precision_{lang}"] = {"estimate": round(p, 4), "ci_low": round(p - 1.96 * var ** .5, 4),
                                                 "ci_high": round(p + 1.96 * var ** .5, 4),
                                                 "annotated": int(tt["n"].sum())}
    return out


def score():
    from sklearn.metrics import cohen_kappa_score
    s = pd.read_csv(SHEET)
    res = {}
    if JUDGED.exists():
        s = s.merge(pd.read_csv(JUDGED), on=["id", "order"], how="left")
        res["llm_judge"] = {"link": _estimate(s, "llm_link_correct"), "normalization": _estimate(s, "llm_norm_correct")}
    human = pd.to_numeric(s["human_link_correct"], errors="coerce")
    if human.notna().sum() > 0:
        s["human_link_correct"] = human
        s["human_norm_correct"] = pd.to_numeric(s["human_norm_correct"], errors="coerce")
        res["human"] = {"link": _estimate(s, "human_link_correct"), "normalization": _estimate(s, "human_norm_correct")}
        if JUDGED.exists():
            both = s.dropna(subset=["human_link_correct", "llm_link_correct"])
            res["agreement_link"] = {"n": int(len(both)),
                                     "cohen_kappa": round(cohen_kappa_score(both["human_link_correct"].astype(int),
                                                                            both["llm_link_correct"].astype(int)), 4),
                                     "raw_agreement": round(float((both["human_link_correct"] == both["llm_link_correct"]).mean()), 4)}
    res["llm_judge_model"] = C.OPENAI_MODEL
    with open(OUT / "link_precision.json", "w") as f:
        json.dump(res, f, indent=2, default=float)
    print(json.dumps(res, indent=2, default=float))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["sample", "judge", "score"])
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--force", action="store_true", help="redraw the sample (overwrites human labels!)")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    {"sample": lambda: sample(a.n, force=a.force), "judge": lambda: judge(a.workers), "score": score}[a.step]()
