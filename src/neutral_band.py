"""Derive a confidence band to display as 'Neutral' in the UI, from out-of-fold CV predictions on
train only (never the test set) -- the binary model has no trained Neutral class, so this is a
banding heuristic over its confidence, not a third prediction class."""

import json

import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from src.arabic import load_stopwords
from src.data import ROOT, load_config
from src.experiments import make_pipeline, process_text, select_pipeline

BAND_WIDTHS = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30]


def main():
    config = load_config()
    results = pd.read_csv(ROOT / config["cv_results_file"])
    setup = select_pipeline(results)
    stopwords = load_stopwords()

    train = pd.read_csv(ROOT / config["train_file"])
    texts = process_text(train["review"], setup["processing"], stopwords=stopwords)
    labels = train["label"].to_numpy()

    cv = StratifiedKFold(n_splits=config["cv_folds"], shuffle=True, random_state=config["seed"])
    pipe = make_pipeline(setup)
    proba = cross_val_predict(pipe, texts, labels, cv=cv, method="predict_proba")[:, 1]

    rows = []
    for width in BAND_WIDTHS:
        lo, hi = 0.5 - width / 2, 0.5 + width / 2
        in_band = (proba >= lo) & (proba <= hi)
        if in_band.sum() == 0:
            continue
        in_band_acc = ((proba[in_band] >= 0.5).astype(int) == labels[in_band]).mean()
        out_acc = ((proba[~in_band] >= 0.5).astype(int) == labels[~in_band]).mean()
        rows.append(
            {
                "width": width,
                "low": lo,
                "high": hi,
                "coverage": in_band.mean(),
                "in_band_accuracy": in_band_acc,
                "out_of_band_accuracy": out_acc,
            }
        )

    table = pd.DataFrame(rows)
    # pick the narrowest band whose in-band accuracy is already within 10 points of a coin flip
    candidates = table[table["in_band_accuracy"] <= 0.60]
    chosen = candidates.iloc[0] if len(candidates) else table.iloc[0]

    output = {"candidates": table.to_dict(orient="records"), "chosen": chosen.to_dict()}
    out_path = ROOT / "results" / "neutral_band.json"
    out_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(table.to_string(index=False))
    print(f"\nchosen band: [{chosen['low']:.3f}, {chosen['high']:.3f}]")
    print(f"in-band accuracy {chosen['in_band_accuracy']:.3f}, covers {chosen['coverage']:.1%} of train")
    print(f"saved to {out_path}")
    return output


if __name__ == "__main__":
    main()
