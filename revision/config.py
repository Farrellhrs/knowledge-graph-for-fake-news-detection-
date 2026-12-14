"""
Shared configuration for the revision experiments (IndoMalayHoax-56k).

Large artifacts (NER output, Wikidata cache, graphs, cached text features,
checkpoints) live in WORK_DIR, outside the git repo. Override with env vars:
    KAPALM_DATASET  path to the 56k CSV (columns: text, label, source); default dataset/indomalayhoax_56k.csv
    KAPALM_WORK     directory for large artifacts

Settings and API keys can be put in a `.env` file at the repo root (copy
`.env.example`); it is loaded automatically. Variables already set in the shell
take precedence over the file.
"""

import os
import random
from pathlib import Path

import numpy as np
import pandas as pd

REPO_DIR = Path(__file__).resolve().parent.parent


def _load_dotenv(path):
    """Minimal .env reader (KEY=VALUE lines, optional `export`, quotes, # comments)."""
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.removeprefix("export ").split("=", 1)
        value = value.strip()
        if value[:1] in ("'", '"') and value.find(value[0], 1) > 0:
            value = value[1:value.find(value[0], 1)]  # quoted; anything after the closing quote is ignored
        else:
            value = value.split(" #", 1)[0].strip()
        if value:
            os.environ.setdefault(key.strip(), value)


_load_dotenv(REPO_DIR / ".env")
REVISION_DIR = REPO_DIR / "revision"
PROJECT_DIR = REPO_DIR.parent

# Which corpus: KAPALM_DATA=indomalay (default, IndoMalayHoax-56k) | politifact | gossipcop.
# The English datasets get their own work and results sub-directories, so nothing of the 56k runs is touched.
DATA_NAME = os.environ.get("KAPALM_DATA", "indomalay")
ENGLISH_DATASETS = ("politifact", "gossipcop")
assert DATA_NAME == "indomalay" or DATA_NAME in ENGLISH_DATASETS, f"unknown KAPALM_DATA={DATA_NAME}"
ENGLISH = DATA_NAME in ENGLISH_DATASETS
# IndoMalayHoax-56k ships in the repo (Git LFS) as dataset/indomalayhoax_56k.csv; the original file name next to
# the repo is still accepted (both files are byte-identical, so article ids = row indices are the same).
_in_repo = REPO_DIR / "dataset" / "indomalayhoax_56k.csv"
_default_dataset = (REPO_DIR / "dataset" / f"{DATA_NAME}_01.csv" if ENGLISH
                    else _in_repo if _in_repo.exists()
                    else PROJECT_DIR / "indomalay_remove_dibawah 10 kata dihapus_56k.xlsx - Sheet1.csv")
DATASET_PATH = Path(os.environ.get("KAPALM_DATASET", _default_dataset))
_work = Path(os.environ.get("KAPALM_WORK", PROJECT_DIR / "work"))
WORK_DIR = _work / DATA_NAME if ENGLISH else _work
RESULTS_DIR = REVISION_DIR / "results" / DATA_NAME if ENGLISH else REVISION_DIR / "results"

# Knowledge-graph pipeline artifacts
KG_DIR = WORK_DIR / "kg"
NER_PATH = KG_DIR / "s1_ner_mentions.parquet"
NORMALIZATION_PATH = KG_DIR / "s2_normalization.json"
LINKS_PATH = KG_DIR / "s3_links.parquet"            # per (article, normalized entity)
WIKIDATA_CACHE = KG_DIR / "wikidata_cache.sqlite"
SUBGRAPH_DIR = KG_DIR / "entity_subgraphs"           # one pickle per main QID
GRAPHS_DIR = KG_DIR / "graphs"                       # graphs/<variant>/graph_<id>.gpickle
ARTICLE_STATS_PATH = KG_DIR / "s4_article_graph_stats.parquet"

# Text-feature cache (frozen IndoBERT layers 0..L-2)
FEATURE_DIR = WORK_DIR / "text_features"
RUNS_DIR = WORK_DIR / "runs"

# Pipeline settings (kept identical to preprocess/graph_pipeline_indo.py)
# English datasets: the NER model of the original English pipeline (preprocess/graph_pipeline.py) and the
# text encoder of the original Politifact/Gossipcop scripts.
NER_MODEL = "dslim/bert-base-NER" if ENGLISH else "cahya/bert-base-indonesian-NER"
TEXT_MODEL = "bert-base-uncased" if ENGLISH else "indolem/indobert-base-uncased"
CORPUS_DESCRIPTION = f"English {DATA_NAME} (fact-checked claims / headlines)" if ENGLISH else "Indonesian and Malay news"
NER_MAX_CHARS = 1500
NER_MIN_SCORE = 0.5
NER_MIN_LEN = 3                 # original: len(clean_word) > 2
WIKIDATA_SEARCH_LANGUAGE = "en"  # original pipeline searched with language='en'
WIKIDATA_SEARCH_LIMIT = 3
SUBGRAPH_MAX_DEPTH = 2
SUBGRAPH_MAX_RELATIONSHIPS = 30
OPENAI_MODEL = os.environ.get("OPENAI_MODEL", "gpt-5.6-luna")

WIKIDATA_USER_AGENT = (
    "IndoMalayKAPALM/1.1 (academic research; "
    "https://github.com/Farrellhrs/knowledge-graph-for-fake-news-detection-)"
)

SPLIT_SEED = 42
LABEL_MAP = {0: "real", 1: "fake"}

# The 10 shared random seeds for the revision. Every model (ours, original KAPALM,
# text-only, and the baselines run by co-authors) must use exactly these seeds so
# that results can be paired by seed in the significance tests.
SEEDS = [2870320330, 3702237268, 3349891312, 3648936308, 3768078696,
         4128769719, 2094899680, 2111109250, 3661552347, 2024611185]
IMPACT_SEEDS = SEEDS[:3]  # link-noise / filtering experiments
FEWSHOT_KS = [2, 4, 8, 16, 100]


def load_dataset() -> pd.DataFrame:
    """Load the dataset and assign a stable integer id (= row index)."""
    if ENGLISH:
        return _load_english()
    df = pd.read_csv(DATASET_PATH)
    df = df.rename(columns={"text": "fulltext"})
    df.insert(0, "id", np.arange(len(df)))
    df["fulltext"] = df["fulltext"].astype(str)
    df["language"] = np.where(df["source"] == "malaya", "ms", "id")
    return df


def _load_english() -> pd.DataFrame:
    """Politifact / Gossipcop (columns FullText, hoax). Exact duplicate texts (after lower-casing and
    whitespace normalisation) are removed so that no text is in both train and test: one copy is kept when all
    copies share a label, all copies are dropped when the copies disagree (122 texts in Gossipcop)."""
    raw = pd.read_csv(DATASET_PATH)
    df = pd.DataFrame({"fulltext": raw["FullText"].astype(str), "label": raw["hoax"].astype(int)})
    key = df["fulltext"].str.lower().str.split().str.join(" ")
    conflicting = df.groupby(key)["label"].transform("nunique") > 1
    df = df[~conflicting & ~key.duplicated()].reset_index(drop=True)
    df.insert(0, "id", np.arange(len(df)))
    df["source"] = DATA_NAME
    df["language"] = "en"
    return df


def make_split(df: pd.DataFrame, seed: int = SPLIT_SEED):
    """80/10/10 stratified split, identical procedure to the original scripts.

    The split is fixed (seed 42) for every run so that all models are evaluated
    on the same test articles, which is what the paired significance tests need.
    """
    from sklearn.model_selection import train_test_split
    train_df, temp_df = train_test_split(df, test_size=0.2, random_state=seed, stratify=df["label"])
    val_df, test_df = train_test_split(temp_df, test_size=0.5, random_state=seed, stratify=temp_df["label"])
    return train_df, val_df, test_df


def make_fewshot_split(df: pd.DataFrame, n_shot: int, seed: int):
    """Few-shot split, identical to create_few_shot_split() in few_shot/indomalay:
    k articles per class for train, k per class for validation (sampled with seed+1),
    every remaining article is the test set. The split depends on the seed, so a
    given seed yields the same split for every model."""
    real, fake = df[df["label"] == 0], df[df["label"] == 1]
    n_shot = min(n_shot, min(len(real), len(fake)) // 2)
    train_real, train_fake = real.sample(n=n_shot, random_state=seed), fake.sample(n=n_shot, random_state=seed)
    rem_real, rem_fake = real.drop(train_real.index), fake.drop(train_fake.index)
    val_real = rem_real.sample(n=min(n_shot, len(rem_real)), random_state=seed + 1)
    val_fake = rem_fake.sample(n=min(n_shot, len(rem_fake)), random_state=seed + 1)
    test_real, test_fake = rem_real.drop(val_real.index), rem_fake.drop(val_fake.index)

    def mix(*parts):
        return pd.concat(parts).sample(frac=1, random_state=seed).reset_index(drop=True)

    return mix(train_real, train_fake), mix(val_real, val_fake), mix(test_real, test_fake)


def set_seed(seed: int):
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def get_device():
    import torch
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def ensure_dirs():
    for d in [KG_DIR, SUBGRAPH_DIR, GRAPHS_DIR, FEATURE_DIR, RUNS_DIR, RESULTS_DIR]:
        d.mkdir(parents=True, exist_ok=True)
