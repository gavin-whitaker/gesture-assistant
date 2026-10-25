"""Offline benchmark of Heuristic, SVM, Random Forest, and MLP models.

Evaluates every model on the held-out test split produced by ``train.py``
and reports accuracy, macro precision / recall / F1, per-class accuracy,
inference latency, and confusion-matrix heatmaps (saved to ``reports/``).

Usage:
    python -m src.evaluate [--csv PATH]
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

from src import config  # noqa: E402
from src.models import MODEL_NAMES, load_model  # noqa: E402
from src.train import load_dataset, load_split  # noqa: E402

LABEL_IDS = list(range(config.NUM_CLASSES))


def predict_ids(name: str, model, X: np.ndarray, raw: np.ndarray) -> np.ndarray:
    """Predict integer class ids; the heuristic consumes raw landmarks."""
    if name == "heuristic":
        return np.array([config.CLASS_TO_ID[c] for c in model.predict(raw)])
    return np.asarray(model.predict(X), dtype=np.int64)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Accuracy and macro precision / recall / F1."""
    p, r, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=LABEL_IDS, average="macro", zero_division=0
    )
    return {"accuracy": accuracy_score(y_true, y_pred),
            "precision_macro": p, "recall_macro": r, "f1_macro": f1}


def per_class_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Fraction of each true class predicted correctly (per-class recall)."""
    out = {}
    for cid, name in config.ID_TO_CLASS.items():
        mask = y_true == cid
        out[name] = float((y_pred[mask] == cid).mean()) if mask.any() else float("nan")
    return out


def plot_confusion(y_true, y_pred, title: str, path: Path) -> None:
    """Save a row-normalized confusion matrix heatmap."""
    cm = confusion_matrix(y_true, y_pred, labels=LABEL_IDS)
    cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(cm_norm, annot=cm, fmt="d", cmap="Blues", vmin=0, vmax=1,
                xticklabels=config.CLASSES, yticklabels=config.CLASSES, ax=ax,
                cbar_kws={"label": "Row-normalized rate"})
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def load_available_models() -> dict:
    """Load every model whose artifact exists (the heuristic always does)."""
    models = {}
    for name in MODEL_NAMES:
        try:
            models[name] = load_model(name)
        except FileNotFoundError:
            print(f"[skip] {name}: no saved model found")
    return models


def evaluate(csv_path: Path = config.HAGRID_CSV, reports_dir: Path = config.REPORTS_DIR) -> pd.DataFrame:
    """Run the benchmark and write all reports."""
    _, X, y, raw = load_dataset(csv_path)
    _, test_idx = load_split(len(y))
    X_test, y_test, raw_test = X[test_idx], y[test_idx], raw[test_idx]
    reports_dir.mkdir(parents=True, exist_ok=True)

    summary, per_class = [], {}
    for name, model in load_available_models().items():
        t0 = time.perf_counter()
        y_pred = predict_ids(name, model, X_test, raw_test)
        latency_ms = (time.perf_counter() - t0) / len(y_test) * 1000
        metrics = compute_metrics(y_test, y_pred)
        metrics.update({"model": name, "latency_ms_per_sample": latency_ms})
        summary.append(metrics)
        per_class[name] = per_class_accuracy(y_test, y_pred)

        print(f"\n=== {name.upper()} ===")
        print(classification_report(y_test, y_pred, labels=LABEL_IDS,
                                    target_names=config.CLASSES, digits=4, zero_division=0))
        plot_confusion(y_test, y_pred, f"Confusion Matrix - {name}",
                       reports_dir / f"confusion_{name}.png")

    df = pd.DataFrame(summary).set_index("model")[
        ["accuracy", "precision_macro", "recall_macro", "f1_macro", "latency_ms_per_sample"]
    ]
    per_class_df = pd.DataFrame(per_class).T[config.CLASSES]
    df.to_csv(reports_dir / "metrics_summary.csv")
    per_class_df.to_csv(reports_dir / "per_class_accuracy.csv")
    with open(reports_dir / "metrics_summary.md", "w") as f:
        f.write(f"# Offline Benchmark (n_test={len(y_test)})\n\n")
        f.write(df.to_markdown(floatfmt=".4f"))
        f.write("\n\n## Per-class accuracy\n\n")
        f.write(per_class_df.to_markdown(floatfmt=".4f"))
        f.write("\n")

    print("\n=== SUMMARY ===")
    print(df.to_string(float_format=lambda v: f"{v:.4f}"))
    print("\n=== PER-CLASS ACCURACY ===")
    print(per_class_df.to_string(float_format=lambda v: f"{v:.4f}"))
    print(f"\nReports written to {reports_dir}")
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark all gesture models.")
    parser.add_argument("--csv", type=Path, default=config.HAGRID_CSV)
    parser.add_argument("--reports", type=Path, default=config.REPORTS_DIR)
    args = parser.parse_args()
    evaluate(args.csv, args.reports)


if __name__ == "__main__":
    main()
