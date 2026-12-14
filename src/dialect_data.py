"""Load and split dialectal (Darija) sources for the dialect-augmentation experiment: MAC (Moroccan
tweets) and DarjaSense (Algerian, Hirak-era social comments)."""

import xml.etree.ElementTree as ET
import zipfile

import pandas as pd

from src.data import ROOT, balanced_sample

_XLSX_NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
_ARABIC_LETTER = r"[؀-ۿ]"
_LATIN_LETTER = r"[A-Za-z]"


def load_mac_dialectal(path=ROOT / "data/raw/mac/MAC corpus.csv"):
    """Positive/negative dialectal tweets from MAC, deduped, mapped to this project's label scheme."""
    df = pd.read_csv(path)
    df = df[df["class"].isin(["dialectal", "diatectal"])]
    df = df[df["type"].isin(["positive", "negative"])]
    df = df.rename(columns={"tweets": "review"})
    df["review"] = df["review"].str.strip()
    df = df[df["review"].str.len() > 0].drop_duplicates(subset="review")
    df["label"] = (df["type"] == "positive").astype(int)
    return df.reset_index(drop=True)


def _read_xlsx_single_column(path):
    """Read column A of a simple one-sheet .xlsx: stdlib zipfile + XML only, no openpyxl dependency
    needed at pipeline-run time (same reasoning as the hand-rolled config.yaml loader in src/data.py)."""
    with zipfile.ZipFile(path) as z:
        sst = ET.fromstring(z.read("xl/sharedStrings.xml"))
        shared = [
            "".join(t.text or "" for t in si.iter(f"{_XLSX_NS}t")) for si in sst.findall(f"{_XLSX_NS}si")
        ]
        sheet = ET.fromstring(z.read("xl/worksheets/sheet1.xml"))
        values = []
        for row in sheet.iter(f"{_XLSX_NS}row"):
            cell = row.find(f"{_XLSX_NS}c")
            v = cell.find(f"{_XLSX_NS}v") if cell is not None else None
            if v is None or v.text is None:
                values.append("")
            elif cell.get("t") == "s":
                values.append(shared[int(v.text)])
            else:
                values.append(v.text)
    return values


def load_darjasense_dialectal(
    path=ROOT / "data/raw/darjasense/data/raw/Sentiment_dataset_of_Algerian_dialect (11760).xlsx",
):
    """Algerian Darja comments (2019 Hirak-era Facebook/YouTube/Twitter, DarjaSense dataset), deduped
    and filtered to mostly-Arabic-script rows: the raw export mixes in a lot of pure French/Arabizi
    text (e.g. "degage tebboun degage") that a word-TF-IDF model trained on Arabic script can't use."""
    rows = _read_xlsx_single_column(path)[1:]  # drop the "label,text" header row
    labels, texts = [], []
    for row in rows:
        label_str, _, text = row.partition(",")
        labels.append(label_str)
        texts.append(text.strip())
    df = pd.DataFrame({"label": labels, "review": texts})
    df = df[df["label"].isin(["0", "1"])]
    df["label"] = df["label"].astype(int)
    df = df[df["review"].str.len() > 0].drop_duplicates(subset="review")
    arabic_count = df["review"].str.count(_ARABIC_LETTER)
    latin_count = df["review"].str.count(_LATIN_LETTER)
    df = df[(arabic_count > 0) & (arabic_count >= latin_count)]
    return df.reset_index(drop=True)


def split_dialect_pool(df, n_eval_per_class=100, seed=42):
    """Hold out n_eval_per_class rows per label as a never-trained-on eval set; balance the rest for training."""
    eval_parts, pool_parts = [], []
    for label in (0, 1):
        group = df[df["label"] == label].sample(frac=1, random_state=seed)
        eval_parts.append(group.iloc[:n_eval_per_class])
        pool_parts.append(group.iloc[n_eval_per_class:])
    eval_df = pd.concat(eval_parts).sample(frac=1, random_state=seed).reset_index(drop=True)
    pool_df = pd.concat(pool_parts).reset_index(drop=True)
    cap = pool_df["label"].value_counts().min()
    train_df = balanced_sample(pool_df, max_per_class=cap, seed=seed)
    return train_df, eval_df
