"""
Dataset-bias analysis of IndoMalayHoax-56k (the "dataset bias" analysis promised in
the paper's contributions).

Questions answered, all on the fixed full-scale split (train -> test):
  1. How strongly is the label tied to the *source* and *language* of an article?
     (label distribution per source, Cramer's V)
  2. How far do shallow artefacts get? Logistic-regression baselines on
       language only | length/format features only | TF-IDF words | TF-IDF characters
     If artefacts alone reach the F1 of the neural models, the benchmark mostly
     measures source style, which the paper should say.
  3. Which surface cues does a linear model use? (top-weighted n-grams per class)
  4. Is there train/test leakage through duplicate texts (after normalisation)?

    python -m revision.analysis.dataset_bias
Outputs: revision/results/dataset_bias/{summary.json, tables.md, top_features.csv}
"""

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from revision import config as C  # noqa: E402

OUT = C.RESULTS_DIR / "dataset_bias"


def cramers_v(a, b):
    table = pd.crosstab(a, b)
    chi2 = chi2_contingency(table, correction=False)[0]
    n = table.values.sum()
    return float(np.sqrt(chi2 / (n * (min(table.shape) - 1))))


def surface_features(texts):
    t = pd.Series(texts)
    words = t.str.split().str.len()
    return np.column_stack([
        np.log1p(words), np.log1p(t.str.len()),
        t.str.count(r"[A-Z]") / t.str.len().clip(lower=1),        # uppercase ratio (Malay text is lowercased)
        t.str.contains(r"[\"“”]").astype(float),                  # quotation marks
        t.str.contains(r"[?!]").astype(float),
        t.str.count(r"\d") / t.str.len().clip(lower=1),
    ])


def evaluate(name, Xtr, ytr, Xte, yte, test_lang):
    clf = LogisticRegression(max_iter=2000, C=1.0)
    clf.fit(Xtr, ytr)
    pred = clf.predict(Xte)
    row = {"features": name, "f1_fake": f1_score(yte, pred), "macro_f1": f1_score(yte, pred, average="macro")}
    for lang in ["id", "ms"]:
        m = test_lang == lang
        row[f"f1_fake_{lang}"] = f1_score(yte[m], pred[m]) if m.any() else np.nan
    return row, clf


def norm_text(t):
    return re.sub(r"\s+", " ", re.sub(r"[^0-9a-z ]", " ", t.lower())).strip()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df = C.load_dataset()
    tr, _, te = C.make_split(df)
    summary = {}

    # 1. label vs source / language
    by_source = df.groupby("source")["label"].agg(n="size", fake_share="mean").reset_index()
    by_lang = df.groupby("language")["label"].agg(n="size", fake_share="mean").reset_index()
    single_label_sources = by_source[(by_source["fake_share"] == 0) | (by_source["fake_share"] == 1)]["source"]
    summary["label_by_source"] = by_source.round(4).to_dict("records")
    summary["label_by_language"] = by_lang.round(4).to_dict("records")
    summary["cramers_v_source_label"] = round(cramers_v(df["source"], df["label"]), 4)
    summary["cramers_v_language_label"] = round(cramers_v(df["language"], df["label"]), 4)
    summary["share_articles_from_single_label_sources"] = round(float(df["source"].isin(single_label_sources).mean()), 4)
    summary["indonesian_label_fully_determined_by_source"] = bool(
        df[df["language"] == "id"].groupby("source")["label"].nunique().max() == 1)

    # 2. shallow baselines
    ytr, yte = tr["label"].to_numpy(), te["label"].to_numpy()
    lang_te = te["language"].to_numpy()
    rows = []
    maj = int(pd.Series(ytr).mode()[0])
    rows.append({"features": "majority class", "f1_fake": f1_score(yte, np.full_like(yte, maj)),
                 "macro_f1": f1_score(yte, np.full_like(yte, maj), average="macro"),
                 "f1_fake_id": np.nan, "f1_fake_ms": np.nan})
    oh = OneHotEncoder(handle_unknown="ignore")
    r, _ = evaluate("language only", oh.fit_transform(tr[["language"]]), ytr, oh.transform(te[["language"]]), yte, lang_te)
    rows.append(r)
    sc = StandardScaler()
    r, _ = evaluate("length / format features", sc.fit_transform(surface_features(tr["fulltext"])), ytr,
                    sc.transform(surface_features(te["fulltext"])), yte, lang_te)
    rows.append(r)
    word = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=200_000, sublinear_tf=True)
    r, word_clf = evaluate("TF-IDF word 1-2 grams", word.fit_transform(tr["fulltext"]), ytr,
                           word.transform(te["fulltext"]), yte, lang_te)
    rows.append(r)
    char = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3, max_features=300_000, sublinear_tf=True)
    r, _ = evaluate("TF-IDF char 2-5 grams", char.fit_transform(tr["fulltext"]), ytr,
                    char.transform(te["fulltext"]), yte, lang_te)
    rows.append(r)
    base = pd.DataFrame(rows)
    summary["shallow_baselines"] = base.round(4).to_dict("records")

    # 3. top cues of the word model
    vocab = np.array(word.get_feature_names_out())
    coef = word_clf.coef_[0]
    order = np.argsort(coef)
    top = pd.DataFrame({"fake_cue": vocab[order[::-1][:30]], "fake_weight": coef[order[::-1][:30]].round(3),
                        "real_cue": vocab[order[:30]], "real_weight": coef[order[:30]].round(3)})
    top.to_csv(OUT / "top_features.csv", index=False)
    summary["top_fake_cues"] = top["fake_cue"].head(15).tolist()
    summary["top_real_cues"] = top["real_cue"].head(15).tolist()

    # 4. duplicate leakage
    ntr = set(tr["fulltext"].map(norm_text))
    dup = te["fulltext"].map(norm_text).isin(ntr)
    summary["test_articles_with_normalised_duplicate_in_train"] = int(dup.sum())
    summary["test_duplicate_share"] = round(float(dup.mean()), 4)

    with open(OUT / "summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=float)
    L = ["## Label by source", "", "| Source | Articles | Fake share |", "|---|---|---|"]
    L += [f"| {r['source']} | {r['n']} | {r['fake_share']:.3f} |" for r in summary["label_by_source"]]
    L += ["", f"Cramér's V(source, label) = {summary['cramers_v_source_label']}; "
              f"V(language, label) = {summary['cramers_v_language_label']}. "
              f"Indonesian label fully determined by source: {summary['indonesian_label_fully_determined_by_source']}.",
          "", "## Shallow baselines (test F1, fake class)", "",
          "| Features | F1 | Macro-F1 | F1 Indonesian | F1 Malay |", "|---|---|---|---|---|"]
    L += [f"| {r['features']} | {100 * r['f1_fake']:.2f} | {100 * r['macro_f1']:.2f} | "
          f"{100 * r['f1_fake_id']:.2f} | {100 * r['f1_fake_ms']:.2f} |" for r in summary["shallow_baselines"]]
    L += ["", f"Top fake cues: {', '.join(summary['top_fake_cues'])}",
          f"Top real cues: {', '.join(summary['top_real_cues'])}",
          f"Test articles duplicated in train (after normalisation): {summary['test_articles_with_normalised_duplicate_in_train']} "
          f"({100 * summary['test_duplicate_share']:.2f}%)"]
    (OUT / "tables.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
