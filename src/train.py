"""Train SVM, Random Forest, and MLP gesture classifiers.

Steps:
1. Load ``hagrid_landmarks.csv``.
2. Stratified 80/20 train/test split (indices saved for evaluation).
3. Optional mirror augmentation (x -> -x) so models handle both hands.
4. Optional hyperparameter tuning with ``GridSearchCV`` (``--tune``).
5. Save models to ``models/`` (joblib for sklearn, torch.save for the MLP).

Usage:
    python -m src.train [--csv PATH] [--tune] [--no-mirror-aug]
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split

from src import config
from src.feature_engineering import batch_extract
from src.models import (
    TorchMLPClassifier,
    build_random_forest,
    build_svm,
    save_sklearn,
)


def load_dataset(csv_path: Path = config.HAGRID_CSV):
    """Load the landmark CSV and return (df, X features, y ids, raw (N,21,3))."""
    if not csv_path.exists():
        raise FileNotFoundError(
            f"{csv_path} not found. Run `python -m src.dataset_extractor` first."
        )
    df = pd.read_csv(csv_path)
    X = df[config.FEATURE_COLUMNS].to_numpy(dtype=np.float32)
    y = df["label_id"].to_numpy(dtype=np.int64)
    raw = df[config.RAW_COLUMNS].to_numpy(dtype=np.float64).reshape(-1, 21, 3)
    return df, X, y, raw


def make_split(y: np.ndarray, split_file: Path = config.SPLIT_FILE,
               test_size: float = config.TEST_SIZE) -> tuple[np.ndarray, np.ndarray]:
    """Create and persist a stratified train/test split of row indices."""
    idx = np.arange(len(y))
    train_idx, test_idx = train_test_split(
        idx, test_size=test_size, stratify=y, random_state=config.SEED
    )
    split_file.parent.mkdir(parents=True, exist_ok=True)
    with open(split_file, "w") as f:
        json.dump({"train": train_idx.tolist(), "test": test_idx.tolist(),
                   "n_rows": int(len(y))}, f)
    return train_idx, test_idx


def load_split(n_rows: int, split_file: Path = config.SPLIT_FILE):
    """Load a persisted split, validating it matches the dataset size."""
    with open(split_file) as f:
        split = json.load(f)
    if split["n_rows"] != n_rows:
        raise ValueError("Split file does not match dataset; re-run training.")
    return np.array(split["train"]), np.array(split["test"])


def mirror_augment(raw: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return features and labels for horizontally mirrored hands."""
    mirrored = raw.copy()
    mirrored[:, :, 0] *= -1.0
    return batch_extract(mirrored), y.copy()


def tune_svm(X, y) -> dict:
    grid = GridSearchCV(
        build_svm(),
        {"svc__C": [1.0, 10.0, 50.0], "svc__gamma": ["scale", 0.01, 0.05]},
        cv=StratifiedKFold(3, shuffle=True, random_state=config.SEED),
        scoring="f1_macro", n_jobs=-1,
    )
    grid.fit(X, y)
    print(f"  SVM best params: {grid.best_params_} (cv F1={grid.best_score_:.4f})")
    return {"C": grid.best_params_["svc__C"], "gamma": grid.best_params_["svc__gamma"]}


def tune_rf(X, y) -> dict:
    grid = GridSearchCV(
        build_random_forest(),
        {"n_estimators": [100, 200], "max_depth": [None, 20]},
        cv=StratifiedKFold(3, shuffle=True, random_state=config.SEED),
        scoring="f1_macro", n_jobs=-1,
    )
    grid.fit(X, y)
    print(f"  RF best params: {grid.best_params_} (cv F1={grid.best_score_:.4f})")
    return grid.best_params_


def train_all(csv_path: Path, tune: bool = False, mirror_aug: bool = True) -> dict:
    """Train all models and persist artifacts plus metadata."""
    df, X, y, raw = load_dataset(csv_path)
    train_idx, test_idx = make_split(y)
    X_train, y_train = X[train_idx], y[train_idx]
    if mirror_aug:
        X_mir, y_mir = mirror_augment(raw[train_idx], y_train)
        X_train = np.vstack([X_train, X_mir])
        y_train = np.concatenate([y_train, y_mir])
    print(f"Dataset: {len(df)} rows | train={len(X_train)} (mirror_aug={mirror_aug}) "
          f"| test={len(test_idx)}")
    print("Class counts:", df["label"].value_counts().to_dict())

    meta: dict = {"classes": config.CLASSES, "feature_dim": config.FEATURE_DIM,
                  "n_train": int(len(X_train)), "n_test": int(len(test_idx)),
                  "mirror_aug": mirror_aug, "tuned": tune, "train_seconds": {},
                  "params": {}}

    svm_params = tune_svm(X_train, y_train) if tune else {"C": 10.0, "gamma": "scale"}
    rf_params = tune_rf(X_train, y_train) if tune else {"n_estimators": 100, "max_depth": None}

    print("Training SVM ...")
    t0 = time.perf_counter()
    svm = build_svm(**svm_params).fit(X_train, y_train)
    meta["train_seconds"]["svm"] = time.perf_counter() - t0
    save_sklearn(svm, config.SVM_PATH)

    print("Training Random Forest ...")
    t0 = time.perf_counter()
    rf = build_random_forest(**rf_params).fit(X_train, y_train)
    meta["train_seconds"]["rf"] = time.perf_counter() - t0
    save_sklearn(rf, config.RF_PATH)

    print("Training MLP ...")
    t0 = time.perf_counter()
    mlp = TorchMLPClassifier(verbose=True).fit(X_train, y_train)
    meta["train_seconds"]["mlp"] = time.perf_counter() - t0
    mlp.save(config.MLP_PATH)

    meta["params"] = {"svm": svm_params, "rf": rf_params,
                      "mlp": {"epochs": mlp.epochs, "lr": mlp.lr,
                              "batch_size": mlp.batch_size}}
    with open(config.METADATA_PATH, "w") as f:
        json.dump(meta, f, indent=2, default=str)

    for name, secs in meta["train_seconds"].items():
        print(f"  {name:<4} trained in {secs:.1f}s")
    print(f"Saved models to {config.MODELS_DIR}")
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Train gesture classifiers.")
    parser.add_argument("--csv", type=Path, default=config.HAGRID_CSV)
    parser.add_argument("--tune", action="store_true", help="Run GridSearchCV tuning.")
    parser.add_argument("--no-mirror-aug", action="store_true",
                        help="Disable horizontal mirror augmentation.")
    args = parser.parse_args()
    train_all(args.csv, tune=args.tune, mirror_aug=not args.no_mirror_aug)


if __name__ == "__main__":
    main()
