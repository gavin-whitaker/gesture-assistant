"""Model definitions: SVM, Random Forest, and a PyTorch MLP.

All models expose ``fit(X, y)``, ``predict(X)`` and ``predict_proba(X)``
where ``y`` holds integer class ids (see ``config.CLASS_TO_ID``).
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional

import joblib
import numpy as np
import torch
from torch import nn
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src import config


def build_svm(C: float = 10.0, gamma: str | float = "scale") -> Pipeline:
    """RBF SVM with feature standardization."""
    return Pipeline([
        ("scaler", StandardScaler()),
        ("svc", SVC(kernel="rbf", C=C, gamma=gamma, probability=True,
                    random_state=config.SEED)),
    ])


def build_random_forest(n_estimators: int = 100, max_depth: Optional[int] = None) -> RandomForestClassifier:
    """Random Forest classifier (scale-insensitive, no scaler needed)."""
    return RandomForestClassifier(
        n_estimators=n_estimators, max_depth=max_depth,
        n_jobs=-1, random_state=config.SEED,
    )


def save_sklearn(model, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)


def load_sklearn(path: Path):
    return joblib.load(path)


class GestureMLP(nn.Module):
    """InputDim -> 128 -> ReLU -> Dropout(0.2) -> 64 -> ReLU -> NumClasses."""

    def __init__(self, input_dim: int = config.FEATURE_DIM,
                 num_classes: int = config.NUM_CLASSES, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TorchMLPClassifier:
    """Scikit-learn style wrapper around :class:`GestureMLP`.

    Standardizes inputs internally, trains with Adam + cross-entropy, and
    keeps the weights with the best validation accuracy.
    """

    def __init__(self, input_dim: int = config.FEATURE_DIM,
                 num_classes: int = config.NUM_CLASSES,
                 epochs: int = config.MLP_EPOCHS,
                 batch_size: int = config.MLP_BATCH_SIZE,
                 lr: float = config.MLP_LR,
                 weight_decay: float = config.MLP_WEIGHT_DECAY,
                 val_fraction: float = 0.1,
                 seed: int = config.SEED,
                 verbose: bool = False,
                 class_names: Optional[list[str]] = None,
                 on_epoch: Optional[Callable[[int, int, float], None]] = None):
        self.input_dim = input_dim
        self.num_classes = num_classes
        if class_names is None and num_classes == config.NUM_CLASSES:
            class_names = list(config.CLASSES)
        self.class_names = class_names or [f"class_{i}" for i in range(num_classes)]
        self.on_epoch = on_epoch
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.weight_decay = weight_decay
        self.val_fraction = val_fraction
        self.seed = seed
        self.verbose = verbose
        self.model = GestureMLP(input_dim, num_classes)
        self.mean_ = np.zeros(input_dim, dtype=np.float32)
        self.std_ = np.ones(input_dim, dtype=np.float32)
        self.classes_ = np.arange(num_classes)
        self.history_: list[dict] = []

    def _standardize(self, X: np.ndarray) -> torch.Tensor:
        X = (np.asarray(X, dtype=np.float32) - self.mean_) / self.std_
        return torch.from_numpy(X)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "TorchMLPClassifier":
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.int64)

        self.mean_ = X.mean(axis=0)
        self.std_ = X.std(axis=0) + 1e-6

        idx = rng.permutation(len(X))
        n_val = int(len(X) * self.val_fraction) if len(X) >= 20 else 0
        val_idx, train_idx = idx[:n_val], idx[n_val:]
        X_train, y_train = self._standardize(X[train_idx]), torch.from_numpy(y[train_idx])
        X_val, y_val = self._standardize(X[val_idx]), torch.from_numpy(y[val_idx])

        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr,
                                     weight_decay=self.weight_decay)
        criterion = nn.CrossEntropyLoss()
        best_acc, best_state = -1.0, None

        for epoch in range(self.epochs):
            self.model.train()
            perm = torch.randperm(len(X_train))
            total_loss = 0.0
            for start in range(0, len(perm), self.batch_size):
                batch = perm[start:start + self.batch_size]
                optimizer.zero_grad()
                loss = criterion(self.model(X_train[batch]), y_train[batch])
                loss.backward()
                optimizer.step()
                total_loss += loss.item() * len(batch)

            if n_val:
                self.model.eval()
                with torch.no_grad():
                    val_acc = (self.model(X_val).argmax(1) == y_val).float().mean().item()
            else:
                val_acc = 0.0
            self.history_.append({"epoch": epoch, "loss": total_loss / len(X_train),
                                  "val_acc": val_acc})
            if val_acc >= best_acc:
                best_acc = val_acc
                best_state = {k: v.clone() for k, v in self.model.state_dict().items()}
            if self.verbose and (epoch + 1) % 25 == 0:
                print(f"  epoch {epoch + 1:>4}  loss={total_loss / len(X_train):.4f}  "
                      f"val_acc={val_acc:.4f}")
            if self.on_epoch:
                self.on_epoch(epoch + 1, self.epochs, val_acc)

        if best_state is not None:
            self.model.load_state_dict(best_state)
        self.model.eval()
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        self.model.eval()
        with torch.no_grad():
            logits = self.model(self._standardize(np.atleast_2d(X)))
            return torch.softmax(logits, dim=1).numpy()

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.predict_proba(X).argmax(axis=1)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "state_dict": self.model.state_dict(),
            "mean": self.mean_,
            "std": self.std_,
            "input_dim": self.input_dim,
            "num_classes": self.num_classes,
            "class_names": self.class_names,
        }, path)

    @classmethod
    def load(cls, path: Path) -> "TorchMLPClassifier":
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        clf = cls(input_dim=ckpt["input_dim"], num_classes=ckpt["num_classes"],
                  class_names=ckpt.get("class_names"))
        clf.model.load_state_dict(ckpt["state_dict"])
        clf.mean_ = np.asarray(ckpt["mean"], dtype=np.float32)
        clf.std_ = np.asarray(ckpt["std"], dtype=np.float32)
        clf.model.eval()
        return clf


def resolve_model_name(name: str) -> str:
    """Map 'auto' to the retrained custom model if one exists, else the MLP."""
    if name == "auto":
        return "custom" if config.USER_MLP_PATH.exists() else "mlp"
    return name


def model_class_names(model) -> list[str]:
    """Class names in the order of the model's integer outputs."""
    return list(getattr(model, "class_names", None) or config.CLASSES)


def load_model(name: str):
    """Load a trained model (or the heuristic) by short name."""
    name = resolve_model_name(name)
    if name == "custom":
        return TorchMLPClassifier.load(config.USER_MLP_PATH)
    if name == "heuristic":
        from src.baseline_heuristic import HeuristicClassifier
        return HeuristicClassifier()
    if name == "svm":
        return load_sklearn(config.SVM_PATH)
    if name == "rf":
        return load_sklearn(config.RF_PATH)
    if name == "mlp":
        return TorchMLPClassifier.load(config.MLP_PATH)
    raise ValueError(f"Unknown model: {name}")


MODEL_NAMES = ["heuristic", "svm", "rf", "mlp"]
APP_MODEL_CHOICES = ["auto", "custom"] + MODEL_NAMES
