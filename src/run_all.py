"""Run every experiment in section 4.4 (E1-E6, model comparison, ablation, tuning), resuming from results/cv_results.csv; --quick uses ~5,000 rows and finishes in under a minute."""

import os

# Many small sequential fits (one per fold per experiment) run faster single-threaded
# than with BLAS spawning its own thread pool per call; set before numpy/sklearn import.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import warnings
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedKFold

from src.arabic import load_stopwords, remove_stopwords
from src.data import ROOT, load_config
from src.experiments import (
    NORM_STEPS,
    mean_f1,
    process_normalized,
    process_normalized_stopwords,
    run_cv,
    select_pipeline,
)

warnings.filterwarnings("ignore", message="'C' was deprecated", category=FutureWarning)

RESULT_COLUMNS = ["exp_id", "processing", "features", "model", "fold", "macro_f1", "accuracy"]


def load_results(path):
    return pd.read_csv(path) if Path(path).exists() else pd.DataFrame(columns=RESULT_COLUMNS)


def run_or_skip(results_df, exp_id, path, *run_cv_args, **run_cv_kwargs):
    """Run exp_id via run_cv unless it's already recorded in results_df, then save."""
    if exp_id in set(results_df["exp_id"]):
        print(f"skip {exp_id} (already in {path})")
        return results_df
    print(f"running {exp_id} ...")
    new_rows = run_cv(exp_id, *run_cv_args, **run_cv_kwargs)
    results_df = pd.concat([results_df, new_rows], ignore_index=True)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(path, index=False)
    print(f"  mean macro_f1 = {new_rows['macro_f1'].mean():.4f}")
    return results_df


def main(quick=False):
    config = load_config()
    results_path = ROOT / (
        config["cv_results_file"].replace(".csv", "_quick.csv") if quick else config["cv_results_file"]
    )
    train = pd.read_csv(ROOT / config["train_file"])

    if quick:
        n_per_class = min(config["quick_max_per_class"], train["label"].value_counts().min())
        train = (
            train.groupby("label")
            .sample(n=n_per_class, random_state=config["seed"])
            .sample(frac=1, random_state=config["seed"])
            .reset_index(drop=True)
        )
    print(f"using {len(train)} training rows (quick={quick})")

    texts_raw, labels = train["review"], train["label"]
    stopwords = load_stopwords()
    n_folds = config["quick_cv_folds"] if quick else config["cv_folds"]
    cv = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=config["seed"])

    text_variants = {
        "none": texts_raw,
        "normalized": process_normalized(texts_raw),
        "normalized_stopwords": process_normalized_stopwords(texts_raw, stopwords=stopwords),
    }
    results = load_results(results_path)

    e_specs = {
        "E1": ("none", "word_uni"),
        "E2": ("normalized", "word_uni"),
        "E3": ("normalized_stopwords", "word_uni"),
    }
    for exp_id, (proc, feat) in e_specs.items():
        results = run_or_skip(
            results, exp_id, results_path, proc, feat, "logreg", text_variants[proc], labels, cv
        )

    winner_proc = select_pipeline(results)["processing"]
    print(f"E2 vs E3 winner: {winner_proc}")

    e_specs_2 = {
        "E4": (winner_proc, "word_uni_bi"),
        "E5": (winner_proc, "char_wb_2_5"),
        "E6": (winner_proc, "word_char_union"),
    }
    for exp_id, (proc, feat) in e_specs_2.items():
        results = run_or_skip(
            results, exp_id, results_path, proc, feat, "logreg", text_variants[proc], labels, cv
        )

    setup = select_pipeline(results)
    best_proc, best_feat = setup["processing"], setup["features"]
    print(f"best of E1-E6: processing={best_proc}, features={best_feat}")

    model_specs = {"model_nb": "nb", "model_lr": "logreg", "model_svc": "svc"}
    for exp_id, model_key in model_specs.items():
        results = run_or_skip(
            results,
            exp_id,
            results_path,
            best_proc,
            best_feat,
            model_key,
            text_variants[best_proc],
            labels,
            cv,
        )

    best_model_key = model_specs[max(model_specs, key=lambda e: mean_f1(results, e))]
    print(f"best model overall: {best_model_key}")
    best_linear_key = model_specs[max(["model_lr", "model_svc"], key=lambda e: mean_f1(results, e))]
    print(f"best linear model (for tuning): {best_linear_key}")

    steps_used = list(NORM_STEPS) + ([("stopwords", None)] if best_proc == "normalized_stopwords" else [])
    for step_name, _ in steps_used:
        remaining_norm = [s for s in NORM_STEPS if s[0] != step_name]
        texts_ablated = process_normalized(texts_raw, steps=remaining_norm)
        if step_name == "stopwords":
            proc_label = "normalized_stopwords_minus_stopwords"
        else:
            if best_proc == "normalized_stopwords":
                texts_ablated = texts_ablated.apply(lambda t: remove_stopwords(t, stopwords))
            proc_label = f"{best_proc}_minus_{step_name}"
        exp_id = f"ablation_minus_{step_name}"
        results = run_or_skip(
            results, exp_id, results_path, proc_label, best_feat, best_model_key, texts_ablated, labels, cv
        )

    results = run_or_skip(
        results,
        "ablation_full",
        results_path,
        best_proc,
        best_feat,
        best_model_key,
        text_variants[best_proc],
        labels,
        cv,
    )

    for c in [0.1, 0.3, 1, 3, 10]:
        exp_id = f"tuning_C_{c}"
        results = run_or_skip(
            results,
            exp_id,
            results_path,
            best_proc,
            best_feat,
            best_linear_key,
            text_variants[best_proc],
            labels,
            cv,
            model_params={"C": c},
        )

    print(f"done. results saved to {results_path}")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    main(quick=args.quick)
