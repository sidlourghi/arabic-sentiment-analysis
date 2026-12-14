"""Fit the best pipeline once, evaluate on test (3.4), probe Darija (3.5), plot top features (4.1); test-eval is skipped if results/test_metrics.json already exists."""

import json

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

from src.arabic import load_stopwords
from src.data import ROOT, load_config
from src.experiments import make_pipeline, predict_confidence, process_text, select_pipeline
from src.plots import ar, ar_labels


def evaluate(pipe, X_test, y_test):
    preds = pipe.predict(X_test)
    metrics = {
        "macro_f1": f1_score(y_test, preds, average="macro"),
        "accuracy": accuracy_score(y_test, preds),
        "classification_report": classification_report(y_test, preds, output_dict=True),
    }
    return metrics, preds


def plot_confusion(y_test, preds, path):
    cm = confusion_matrix(y_test, preds)
    ConfusionMatrixDisplay(cm, display_labels=[ar("سلبي"), ar("ايجابي")]).plot(cmap="Blues")
    plt.title(ar("مصفوفة الخلط - نموذج الاختبار النهائي"))
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def plot_top_features(pipe, path, n=20):
    clf = pipe.named_steps["clf"]
    if not hasattr(clf, "coef_"):
        print(f"model {type(clf).__name__} has no coef_, skipping feature plot")
        return
    names = pipe.named_steps["features"].get_feature_names_out()
    coefs = clf.coef_[0]
    order = coefs.argsort()
    top_neg, top_pos = order[:n], order[-n:]
    _, axes = plt.subplots(1, 2, figsize=(10, 7))
    axes[0].barh(ar_labels(names[top_neg]), coefs[top_neg], color="#c0392b")
    axes[0].set_title(ar("اهم 20 مؤشر سلبي"))
    axes[1].barh(ar_labels(names[top_pos]), coefs[top_pos], color="#27ae60")
    axes[1].set_title(ar("اهم 20 مؤشر ايجابي"))
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def run_darija_probe(pipe, setup, stopwords, config, out_name="darija_probe_predictions.csv"):
    probe = pd.read_csv(ROOT / config["darija_probe_file"])
    processed = process_text(probe["text"], setup["processing"], stopwords=stopwords)
    probe["predicted"] = pipe.predict(processed)
    probe["confidence_positive"] = predict_confidence(pipe, processed)
    probe["correct"] = probe["predicted"] == probe["label"]
    accuracy = probe["correct"].mean()
    probe.to_csv(ROOT / "results" / out_name, index=False)
    print(f"darija probe accuracy: {accuracy:.2%} ({probe['correct'].sum()}/{len(probe)})")
    return accuracy


def ensure_model(config, setup, stopwords):
    """Fit+save the final pipeline if not already saved; never touches test, so safe even when test_metrics.json already exists (models/ is gitignored, unlike the committed metrics)."""
    model_path = ROOT / config["model_file"]
    if model_path.exists():
        return joblib.load(model_path)["pipeline"]
    train = pd.read_csv(ROOT / config["train_file"])
    X_train = process_text(train["review"], setup["processing"], stopwords=stopwords)
    pipe = make_pipeline(setup)
    pipe.fit(X_train, train["label"])
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipeline": pipe, "setup": setup}, model_path)
    print(f"saved model to {model_path}")
    return pipe


def main():
    config = load_config()
    results = pd.read_csv(ROOT / config["cv_results_file"])
    setup = select_pipeline(results)
    stopwords = load_stopwords()
    pipe = ensure_model(config, setup, stopwords)

    metrics_path = ROOT / config["test_metrics_file"]
    if metrics_path.exists():
        print(f"{metrics_path} already exists, skipping (test set is used once)")
        return json.loads(metrics_path.read_text(encoding="utf-8"))

    print(f"final setup: {setup}")
    train = pd.read_csv(ROOT / config["train_file"])
    test = pd.read_csv(ROOT / config["test_file"])
    X_test = process_text(test["review"], setup["processing"], stopwords=stopwords)
    metrics, preds = evaluate(pipe, X_test, test["label"])

    baseline_setup = {"processing": "none", "features": "word_uni", "model": "logreg", "params": {}}
    baseline_pipe = make_pipeline(baseline_setup)
    baseline_pipe.fit(train["review"], train["label"])
    baseline_metrics, _ = evaluate(baseline_pipe, test["review"], test["label"])

    figures_dir = ROOT / config["figures_dir"]
    figures_dir.mkdir(parents=True, exist_ok=True)
    plot_confusion(test["label"], preds, figures_dir / "confusion_matrix.png")
    plot_top_features(pipe, figures_dir / "top_features.png")
    darija_accuracy = run_darija_probe(pipe, setup, stopwords, config)

    output = {
        "setup": setup,
        "best": {"macro_f1": metrics["macro_f1"], "accuracy": metrics["accuracy"]},
        "baseline_raw_E1": {
            "macro_f1": baseline_metrics["macro_f1"],
            "accuracy": baseline_metrics["accuracy"],
        },
        "classification_report": metrics["classification_report"],
        "darija_probe_accuracy": darija_accuracy,
    }
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"best setup test macro_f1={metrics['macro_f1']:.4f}, accuracy={metrics['accuracy']:.4f}")
    print(f"raw E1 baseline test macro_f1={baseline_metrics['macro_f1']:.4f}")
    print(f"saved metrics to {metrics_path}")
    return output


if __name__ == "__main__":
    main()
