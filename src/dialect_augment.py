"""Extension to 4.4/4.5: augment training with real Darija tweets/comments and measure whether it
actually helps dialect handling, without re-touching the held-out HARD test set (test used once, 3.4).

Three candidates are compared: v1 (HARD only), v2 (HARD + MAC, Moroccan), v3 (HARD + MAC + DarjaSense,
Algerian). v3 exists because MAC is Moroccan, not Algerian - DarjaSense adds real Algerian-dialect
training rows, which is what the Darija probe (data/darija_probe.csv) actually targets."""

import json

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold

from src.arabic import load_stopwords
from src.data import ROOT, load_config
from src.dialect_data import load_darjasense_dialectal, load_mac_dialectal, split_dialect_pool
from src.experiments import make_pipeline, mean_f1, process_text, select_pipeline
from src.finalize import run_darija_probe


def cv_with_dialect(exp_id, setup, hard_texts, hard_labels, extra_pools, cv):
    """Same StratifiedKFold splits as E6 (pure-HARD validation folds); dialect rows are added to
    training folds only. extra_pools is a list of (texts, labels) pairs to add to every training fold."""
    rows = []
    for fold, (train_idx, val_idx) in enumerate(cv.split(hard_texts, hard_labels)):
        pipe = make_pipeline(setup)
        X_train = pd.concat([hard_texts.iloc[train_idx], *(p[0] for p in extra_pools)], ignore_index=True)
        y_train = pd.concat([hard_labels.iloc[train_idx], *(p[1] for p in extra_pools)], ignore_index=True)
        pipe.fit(X_train, y_train)
        preds = pipe.predict(hard_texts.iloc[val_idx])
        y_val = hard_labels.iloc[val_idx]
        rows.append(
            {
                "exp_id": exp_id,
                "processing": f"{setup['processing']}_plus_dialect",
                "features": setup["features"],
                "model": setup["model"],
                "fold": fold,
                "macro_f1": f1_score(y_val, preds, average="macro"),
                "accuracy": accuracy_score(y_val, preds),
            }
        )
    return pd.DataFrame(rows)


def build_augmented_pipeline(setup, hard_texts, hard_labels, extra_pools):
    """Fit a fresh pipeline on HARD training data plus any number of extra (texts, labels) pools."""
    X = pd.concat([hard_texts, *(p[0] for p in extra_pools)], ignore_index=True)
    y = pd.concat([hard_labels, *(p[1] for p in extra_pools)], ignore_index=True)
    pipe = make_pipeline(setup)
    pipe.fit(X, y)
    return pipe


def get_or_train(path, setup, hard_texts, hard_labels, extra_pools):
    """Load a cached augmented model, or fit and save one."""
    if path.exists():
        return joblib.load(path)["pipeline"]
    pipe = build_augmented_pipeline(setup, hard_texts, hard_labels, extra_pools)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipeline": pipe, "setup": setup}, path)
    print(f"saved augmented model to {path}")
    return pipe


def main():
    config = load_config()
    results_path = ROOT / config["cv_results_file"]
    results = pd.read_csv(results_path)
    setup = select_pipeline(results)
    stopwords = load_stopwords()

    train = pd.read_csv(ROOT / config["train_file"])
    hard_texts = process_text(train["review"], setup["processing"], stopwords=stopwords)
    hard_labels = train["label"]

    mac = load_mac_dialectal()
    mac_train, mac_eval = split_dialect_pool(mac, seed=config["seed"])
    mac_train_texts = process_text(mac_train["review"], setup["processing"], stopwords=stopwords)
    mac_pool = (mac_train_texts, mac_train["label"])

    darjasense = load_darjasense_dialectal()
    dz_train, dz_eval = split_dialect_pool(darjasense, seed=config["seed"])
    dz_train_texts = process_text(dz_train["review"], setup["processing"], stopwords=stopwords)
    dz_pool = (dz_train_texts, dz_train["label"])

    candidates = {
        "E6_plus_dialect": [mac_pool],
        "E6_plus_darjasense": [dz_pool],
        "E6_plus_all_dialect": [mac_pool, dz_pool],
    }
    cv = StratifiedKFold(n_splits=config["cv_folds"], shuffle=True, random_state=config["seed"])
    for exp_id, extra_pools in candidates.items():
        if exp_id in set(results["exp_id"]):
            print(f"skip {exp_id} cv (already in cv_results.csv)")
            continue
        new_rows = cv_with_dialect(exp_id, setup, hard_texts, hard_labels, extra_pools, cv)
        results = pd.concat([results, new_rows], ignore_index=True)
    results.to_csv(results_path, index=False)

    e6 = mean_f1(results, "E6")
    e6_std = results.loc[results["exp_id"] == "E6", "macro_f1"].std()
    cv_scores = {exp_id: mean_f1(results, exp_id) for exp_id in candidates}
    print(f"E6 (hard only) mean macro_f1 = {e6:.4f} (std {e6_std:.4f})")
    for exp_id, score in cv_scores.items():
        print(f"{exp_id} mean macro_f1 = {score:.4f} (delta {score - e6:+.4f})")

    pipe_v1 = joblib.load(ROOT / config["model_file"])["pipeline"]
    pipe_v2 = get_or_train(ROOT / config["model_dialect_file"], setup, hard_texts, hard_labels, [mac_pool])
    pipe_v3 = get_or_train(
        ROOT / config["model_dialect_v2_file"], setup, hard_texts, hard_labels, [mac_pool, dz_pool]
    )
    pipelines = {"v1": pipe_v1, "v2": pipe_v2, "v3": pipe_v3}

    mac_eval_texts = process_text(mac_eval["review"], setup["processing"], stopwords=stopwords)
    dz_eval_texts = process_text(dz_eval["review"], setup["processing"], stopwords=stopwords)
    mac_f1 = {
        name: f1_score(mac_eval["label"], pipe.predict(mac_eval_texts), average="macro")
        for name, pipe in pipelines.items()
    }
    dz_f1 = {
        name: f1_score(dz_eval["label"], pipe.predict(dz_eval_texts), average="macro")
        for name, pipe in pipelines.items()
    }
    print(
        f"held-out MAC eval ({len(mac_eval)} rows): " + ", ".join(f"{k}={v:.4f}" for k, v in mac_f1.items())
    )
    print(
        f"held-out DarjaSense eval ({len(dz_eval)} rows): "
        + ", ".join(f"{k}={v:.4f}" for k, v in dz_f1.items())
    )

    probe_acc = {
        "v2": run_darija_probe(
            pipe_v2, setup, stopwords, config, out_name="darija_probe_predictions_dialect.csv"
        ),
        "v3": run_darija_probe(
            pipe_v3, setup, stopwords, config, out_name="darija_probe_predictions_dialect_v2.csv"
        ),
    }

    # v3 is adopted only if it doesn't regress on CV or on the Moroccan eval, and actually improves on
    # the Algerian eval (the whole reason DarjaSense was added) - computed, not assumed.
    adopt_v3 = bool(
        (cv_scores["E6_plus_all_dialect"] >= e6 - e6_std)
        and (mac_f1["v3"] >= mac_f1["v2"] - 0.01)
        and (dz_f1["v3"] > dz_f1["v2"])
    )
    adopted_version = "v3" if adopt_v3 else "v2"

    output = {
        "setup": setup,
        "cv_hard_only_E6": e6,
        "cv_hard_only_E6_std": e6_std,
        "cv_hard_plus_dialect_E6": cv_scores["E6_plus_dialect"],
        "cv_hard_plus_darjasense_E6": cv_scores["E6_plus_darjasense"],
        "cv_hard_plus_all_dialect_E6": cv_scores["E6_plus_all_dialect"],
        "mac_eval_n": len(mac_eval),
        "mac_eval_macro_f1_v1": mac_f1["v1"],
        "mac_eval_macro_f1_v2": mac_f1["v2"],
        "mac_eval_macro_f1_v3": mac_f1["v3"],
        "darjasense_eval_n": len(dz_eval),
        "darjasense_eval_macro_f1_v1": dz_f1["v1"],
        "darjasense_eval_macro_f1_v2": dz_f1["v2"],
        "darjasense_eval_macro_f1_v3": dz_f1["v3"],
        "darija_probe_accuracy_v2": probe_acc["v2"],
        "darija_probe_accuracy_v3": probe_acc["v3"],
        "adopted_version": adopted_version,
        "adopted_for_app": adopted_version != "v1",
    }
    out_path = ROOT / "results" / "dialect_augment_results.json"
    out_path.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"adopted version for the app: {adopted_version}")
    print(f"saved summary to {out_path}")
    return output


if __name__ == "__main__":
    main()
