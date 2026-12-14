"""Text processing variants, feature builders, and the 5-fold CV runner shared by every experiment in run_all.py."""

import pandas as pd
from sklearn import clone
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from src.arabic import (
    normalize_alef,
    normalize_ta_marbuta,
    normalize_ya,
    reduce_repeats,
    remove_diacritics,
    remove_noise,
    remove_stopwords,
    remove_tatweel,
)

NORM_STEPS = [
    ("remove_diacritics", remove_diacritics),
    ("remove_tatweel", remove_tatweel),
    ("normalize_alef", normalize_alef),
    ("normalize_ya", normalize_ya),
    ("normalize_ta_marbuta", normalize_ta_marbuta),
    ("remove_noise", remove_noise),
    ("reduce_repeats", reduce_repeats),
]

MAX_FEATURES = 30_000


def apply_steps(text, steps):
    for _, fn in steps:
        text = fn(text)
    return text


def process_normalized(texts, steps=NORM_STEPS):
    return texts.apply(lambda t: apply_steps(t, steps))


def process_normalized_stopwords(texts, steps=NORM_STEPS, stopwords=None):
    return process_normalized(texts, steps).apply(lambda t: remove_stopwords(t, stopwords))


def process_text(texts, processing_name, stopwords=None):
    """Apply the named processing variant to a text Series."""
    if processing_name == "none":
        return texts
    if processing_name == "normalized":
        return process_normalized(texts)
    if processing_name == "normalized_stopwords":
        return process_normalized_stopwords(texts, stopwords=stopwords)
    raise ValueError(f"unknown processing_name: {processing_name}")


def tfidf(**kwargs):
    return TfidfVectorizer(min_df=2, max_features=MAX_FEATURES, **kwargs)


def make_features(features_key):
    if features_key == "word_uni":
        return tfidf(ngram_range=(1, 1))
    if features_key == "word_uni_bi":
        return tfidf(ngram_range=(1, 2))
    if features_key == "char_wb_2_5":
        return tfidf(analyzer="char_wb", ngram_range=(2, 5))
    if features_key == "word_char_union":
        return FeatureUnion(
            [("word", tfidf(ngram_range=(1, 2))), ("char", tfidf(analyzer="char_wb", ngram_range=(2, 5)))]
        )
    raise ValueError(f"unknown features_key: {features_key}")


def make_model(model_key, **params):
    if model_key == "logreg":
        return LogisticRegression(max_iter=1000, **params)
    if model_key == "nb":
        return MultinomialNB(**params)
    if model_key == "svc":
        return LinearSVC(**params)
    raise ValueError(f"unknown model_key: {model_key}")


def make_pipeline(setup):
    """Build a fresh, unfitted sklearn Pipeline from a select_pipeline() dict."""
    return Pipeline(
        [
            ("features", make_features(setup["features"])),
            ("clf", make_model(setup["model"], **setup["params"])),
        ]
    )


def run_cv(exp_id, processing_name, features_key, model_key, texts, labels, cv, model_params=None):
    """Fit+evaluate a fresh Pipeline per fold using the shared StratifiedKFold splits."""
    pipeline = make_pipeline({"features": features_key, "model": model_key, "params": model_params or {}})
    rows = []
    for fold, (train_idx, val_idx) in enumerate(cv.split(texts, labels)):
        pipe = clone(pipeline)
        pipe.fit(texts.iloc[train_idx], labels.iloc[train_idx])
        preds = pipe.predict(texts.iloc[val_idx])
        y_val = labels.iloc[val_idx]
        rows.append(
            {
                "exp_id": exp_id,
                "processing": processing_name,
                "features": features_key,
                "model": model_key,
                "fold": fold,
                "macro_f1": f1_score(y_val, preds, average="macro"),
                "accuracy": accuracy_score(y_val, preds),
            }
        )
    return pd.DataFrame(rows)


def mean_f1(results_df, exp_id):
    subset = results_df[results_df["exp_id"] == exp_id]
    return subset["macro_f1"].mean() if len(subset) else float("-inf")


def select_pipeline(results_df):
    """Replays the 4.4 decision cascade (best of E1-E6 -> best model -> best C); ablation rows are excluded since they explain which steps matter, not a setup to adopt."""
    exp_ids = set(results_df["exp_id"])
    winner_proc = (
        "normalized" if mean_f1(results_df, "E2") >= mean_f1(results_df, "E3") else "normalized_stopwords"
    )
    e_lookup = {
        "E1": ("none", "word_uni"),
        "E2": ("normalized", "word_uni"),
        "E3": ("normalized_stopwords", "word_uni"),
        "E4": (winner_proc, "word_uni_bi"),
        "E5": (winner_proc, "char_wb_2_5"),
        "E6": (winner_proc, "word_char_union"),
    }
    present_e = [e for e in e_lookup if e in exp_ids]
    best_e = max(present_e, key=lambda e: mean_f1(results_df, e)) if present_e else "E3"
    best_proc, best_feat = e_lookup.get(best_e, (winner_proc, "word_uni"))
    if best_proc == "none":
        best_proc = winner_proc

    model_ids = {"model_nb": "nb", "model_lr": "logreg", "model_svc": "svc"}
    present_models = [m for m in model_ids if m in exp_ids]
    best_model = best_linear = "logreg"
    if present_models:
        best_model = model_ids[max(present_models, key=lambda e: mean_f1(results_df, e))]
        present_linear = [m for m in ["model_lr", "model_svc"] if m in exp_ids]
        if present_linear:
            best_linear = model_ids[max(present_linear, key=lambda e: mean_f1(results_df, e))]

    params = {}
    tuning_ids = [e for e in exp_ids if str(e).startswith("tuning_C_")]
    if tuning_ids and best_model == best_linear:
        best_tuning_id = max(tuning_ids, key=lambda e: mean_f1(results_df, e))
        params = {"C": float(best_tuning_id.replace("tuning_C_", ""))}

    return {"processing": best_proc, "features": best_feat, "model": best_model, "params": params}


def predict_confidence(pipe, X):
    """P(positive); for LinearSVC (no predict_proba) use a sigmoid of its decision function as an uncalibrated stand-in."""
    clf = pipe.named_steps["clf"]
    if hasattr(clf, "predict_proba"):
        return pipe.predict_proba(X)[:, 1]
    from scipy.special import expit

    return expit(pipe.decision_function(X))
