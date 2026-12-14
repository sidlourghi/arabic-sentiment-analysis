"""Load the HARD dataset, derive sentiment labels, clean, balance, and split."""

import csv
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent


def load_config(path=ROOT / "config.yaml"):
    """Parse the flat key: value config.yaml without needing a YAML library."""
    config = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if not line or ":" not in line:
            continue
        key, value = line.split(":", 1)
        value = value.strip()
        if value.replace(".", "", 1).isdigit():
            value = float(value) if "." in value else int(value)
        config[key.strip()] = value
    return config


def load_raw(raw_file):
    """Read the UTF-16 tab-separated HARD file into a DataFrame, extracting the sibling .zip first if needed."""
    raw_file = Path(raw_file)
    if not raw_file.exists():
        zip_path = raw_file.with_suffix(".zip")
        with zipfile.ZipFile(zip_path) as z:
            z.extract(raw_file.name, path=raw_file.parent)
    with open(raw_file, encoding="utf-16") as f:
        reader = csv.reader(f, delimiter="\t")
        header = next(reader)
        rows = [row for row in reader if len(row) == len(header)]
    return pd.DataFrame(rows, columns=header)


def rating_to_label(df):
    """Map 1-5 star ratings to positive (4-5) / negative (1-2), dropping neutral (3)."""
    df = df.copy()
    df["rating"] = df["rating"].astype(int)
    df = df[df["rating"] != 3]
    df["label"] = (df["rating"] >= 4).astype(int)
    return df


def clean_reviews(df):
    """Drop empty and exact-duplicate review texts (after stripping whitespace)."""
    df = df.copy()
    df["review"] = df["review"].str.strip()
    before = len(df)
    df = df[df["review"].str.len() > 0]
    n_empty = before - len(df)

    before = len(df)
    df = df.drop_duplicates(subset="review")
    n_dupes = before - len(df)

    return df.reset_index(drop=True), n_empty, n_dupes


def balanced_sample(df, max_per_class, seed=42):
    """Sample up to max_per_class rows per label, seeded for reproducibility."""
    parts = []
    for label in sorted(df["label"].unique()):
        group = df[df["label"] == label]
        n = min(len(group), max_per_class)
        parts.append(group.sample(n=n, random_state=seed))
    sampled = pd.concat(parts).sample(frac=1, random_state=seed)
    return sampled.reset_index(drop=True)


def split_train_test(df, test_size=0.2, seed=42):
    """Stratified 80/20 split by label."""
    rng = np.random.RandomState(seed)
    train_parts, test_parts = [], []
    for label in sorted(df["label"].unique()):
        group = df[df["label"] == label].sample(frac=1, random_state=rng.randint(1_000_000))
        n_test = round(len(group) * test_size)
        test_parts.append(group.iloc[:n_test])
        train_parts.append(group.iloc[n_test:])
    train = pd.concat(train_parts).sample(frac=1, random_state=seed).reset_index(drop=True)
    test = pd.concat(test_parts).sample(frac=1, random_state=seed).reset_index(drop=True)
    return train, test


def build_dataset(config=None, max_per_class=None, verbose=True):
    """Run the full pipeline: load, label, clean, balance, split. Returns (train, test, stats)."""
    config = config or load_config()
    max_per_class = max_per_class or config["max_per_class"]
    seed = config["seed"]

    raw = load_raw(ROOT / config["raw_file"])
    stats = {"n_raw": len(raw)}

    labeled = rating_to_label(raw)
    stats["n_dropped_neutral"] = stats["n_raw"] - len(labeled)

    cleaned, n_empty, n_dupes = clean_reviews(labeled)
    stats["n_empty_dropped"] = n_empty
    stats["n_duplicates_dropped"] = n_dupes
    stats["balance_before_sampling"] = cleaned["label"].value_counts().to_dict()

    sampled = balanced_sample(cleaned, max_per_class, seed=seed)
    stats["balance_after_sampling"] = sampled["label"].value_counts().to_dict()

    train, test = split_train_test(sampled, test_size=config["test_size"], seed=seed)
    overlap = set(train["review"]) & set(test["review"])
    stats["n_text_overlap_train_test"] = len(overlap)
    stats["n_train"] = len(train)
    stats["n_test"] = len(test)

    if verbose:
        for key, value in stats.items():
            print(f"{key}: {value}")

    return train, test, stats


def save_splits(train, test, config=None):
    config = config or load_config()
    out_cols = ["review", "label", "rating"]
    (ROOT / config["train_file"]).parent.mkdir(parents=True, exist_ok=True)
    train[out_cols].to_csv(ROOT / config["train_file"], index=False, encoding="utf-8")
    test[out_cols].to_csv(ROOT / config["test_file"], index=False, encoding="utf-8")


if __name__ == "__main__":
    cfg = load_config()
    train_df, test_df, run_stats = build_dataset(cfg)
    save_splits(train_df, test_df, cfg)
