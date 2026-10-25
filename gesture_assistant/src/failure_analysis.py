"""Robustness testing of the full pipeline under image perturbations.

For a class-balanced sample of held-out test images, each perturbation is
applied to the (cropped) image, MediaPipe is re-run, and every model is
evaluated. Perturbations:

* Low light: brightness scaled by 0.5, 0.3, 0.15
* Gaussian noise: sigma 10, 25, 50 (8-bit intensity units)
* Motion blur: horizontal kernel of 9, 15, 25 px
* Rotation: +-15, +-30, +-45 degrees

Missed detections count as wrong predictions in the end-to-end macro-F1.
F1 on detected hands only is also reported, separating detector failures
from classifier failures.

Usage:
    python -m src.failure_analysis [--per-class 60]
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import f1_score  # noqa: E402
from tqdm import tqdm  # noqa: E402

from src import config  # noqa: E402
from src.dataset_extractor import create_hands, detect_hand, load_annotations, load_image  # noqa: E402
from src.evaluate import load_available_models, predict_ids  # noqa: E402
from src.feature_engineering import extract_features_from_points  # noqa: E402
from src.train import load_split  # noqa: E402

MISSED = -1


def adjust_brightness(image: np.ndarray, factor: float) -> np.ndarray:
    """Scale intensities to simulate low light."""
    return np.clip(image.astype(np.float32) * factor, 0, 255).astype(np.uint8)


def add_gaussian_noise(image: np.ndarray, sigma: float, seed: int = config.SEED) -> np.ndarray:
    """Add zero-mean Gaussian noise with standard deviation ``sigma``."""
    rng = np.random.default_rng(seed)
    noisy = image.astype(np.float32) + rng.normal(0, sigma, image.shape)
    return np.clip(noisy, 0, 255).astype(np.uint8)


def motion_blur(image: np.ndarray, kernel_size: int) -> np.ndarray:
    """Apply a horizontal linear motion-blur kernel."""
    import cv2

    kernel = np.zeros((kernel_size, kernel_size), dtype=np.float32)
    kernel[kernel_size // 2, :] = 1.0 / kernel_size
    return cv2.filter2D(image, -1, kernel)


def rotate(image: np.ndarray, angle: float) -> np.ndarray:
    """Rotate about the image center, replicating border pixels."""
    import cv2

    h, w = image.shape[:2]
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(image, matrix, (w, h), borderMode=cv2.BORDER_REPLICATE)


def build_perturbations() -> list[tuple[str, str, Callable[[np.ndarray], np.ndarray]]]:
    """List of (family, level label, function)."""
    perts: list[tuple[str, str, Callable]] = [("clean", "none", lambda im: im)]
    perts += [("low_light", f"x{f}", lambda im, f=f: adjust_brightness(im, f))
              for f in (0.5, 0.3, 0.15)]
    perts += [("gaussian_noise", f"sigma={s}", lambda im, s=s: add_gaussian_noise(im, s))
              for s in (10, 25, 50)]
    perts += [("motion_blur", f"k={k}", lambda im, k=k: motion_blur(im, k))
              for k in (9, 15, 25)]
    perts += [("rotation", f"{a:+d}deg", lambda im, a=a: rotate(im, a))
              for a in (-45, -30, -15, 15, 30, 45)]
    return perts


def sample_test_images(per_class: int) -> pd.DataFrame:
    """Class-balanced sample of held-out rows (from the training split)."""
    df = pd.read_csv(config.HAGRID_CSV, usecols=["label", "label_id", "source_path"])
    _, test_idx = load_split(len(df))
    test = df.iloc[test_idx]
    n = min(per_class, int(test["label"].value_counts().min()))
    return test.groupby("label").sample(n=n, random_state=config.SEED).reset_index(drop=True)


def run_analysis(per_class: int = 60, reports_dir: Path = config.REPORTS_DIR) -> pd.DataFrame:
    sample = sample_test_images(per_class)
    annotations = load_annotations(config.RAW_HAGRID_DIR)
    models = load_available_models()
    y_true = sample["label_id"].to_numpy()

    base_images = [load_image(config.RAW_HAGRID_DIR / p, cls, annotations, crop=True)
                   for p, cls in zip(sample["source_path"], sample["label"])]

    records = []
    with create_hands(static=True) as hands:
        for family, level, fn in build_perturbations():
            preds = {name: np.full(len(sample), MISSED) for name in models}
            detected = np.zeros(len(sample), dtype=bool)
            feats, raws, det_idx = [], [], []
            for i, image in enumerate(tqdm(base_images, desc=f"{family}:{level}", leave=False)):
                if image is None:
                    continue
                det = detect_hand(hands, fn(image))
                if det is None:
                    continue
                detected[i] = True
                det_idx.append(i)
                feats.append(extract_features_from_points(det.points))
                raws.append(det.points)
            if det_idx:
                X, raw = np.stack(feats), np.stack(raws)
                for name, model in models.items():
                    preds[name][det_idx] = predict_ids(name, model, X, raw)

            for name in models:
                labels = list(range(config.NUM_CLASSES))
                f1_all = f1_score(y_true, preds[name], labels=labels, average="macro", zero_division=0)
                f1_det = (f1_score(y_true[detected], preds[name][detected], labels=labels,
                                   average="macro", zero_division=0) if detected.any() else 0.0)
                records.append({"family": family, "level": level, "model": name,
                                "detection_rate": detected.mean(),
                                "f1_end_to_end": f1_all, "f1_detected_only": f1_det})
            print(f"{family:<15} {level:<10} detection={detected.mean():.3f}  " +
                  "  ".join(f"{n}={r['f1_end_to_end']:.3f}"
                            for n, r in zip(models, records[-len(models):])))

    df = pd.DataFrame(records)
    clean = df[df.family == "clean"].set_index("model")["f1_end_to_end"]
    df["f1_drop"] = df.apply(lambda r: clean[r["model"]] - r["f1_end_to_end"], axis=1)
    write_reports(df, reports_dir, len(sample))
    return df


def write_reports(df: pd.DataFrame, reports_dir: Path, n_images: int) -> None:
    reports_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(reports_dir / "failure_analysis.csv", index=False)

    pivot = df.pivot_table(index=["family", "level"], columns="model",
                           values="f1_end_to_end", sort=False)
    det = df.groupby(["family", "level"], sort=False)["detection_rate"].first()
    pivot.insert(0, "detection_rate", det)
    worst = df[df.family != "clean"].groupby(["family", "model"])["f1_drop"].max().unstack()
    with open(reports_dir / "failure_analysis.md", "w") as f:
        f.write(f"# Failure Analysis (n={n_images} test images)\n\n")
        f.write("## End-to-end macro-F1 (missed detections count as errors)\n\n")
        f.write(pivot.to_markdown(floatfmt=".3f"))
        f.write("\n\n## Worst-case F1 drop vs. clean, per perturbation family\n\n")
        f.write(worst.to_markdown(floatfmt=".3f"))
        f.write("\n")

    families = [f for f in df.family.unique() if f != "clean"]
    fig, axes = plt.subplots(1, len(families), figsize=(5 * len(families), 4), sharey=True)
    for ax, family in zip(np.atleast_1d(axes), families):
        sub = df[df.family.isin(["clean", family])]
        levels = list(dict.fromkeys(sub["level"]))
        for model in sub.model.unique():
            vals = sub[sub.model == model].set_index("level").loc[levels, "f1_end_to_end"]
            ax.plot(levels, vals, marker="o", label=model)
        rates = sub.groupby("level", sort=False)["detection_rate"].first().loc[levels]
        ax.plot(levels, rates, "k--", alpha=0.5, label="detection rate")
        ax.set_title(family)
        ax.set_ylim(0, 1.02)
        ax.tick_params(axis="x", rotation=45)
        ax.grid(alpha=0.3)
    np.atleast_1d(axes)[0].set_ylabel("Macro-F1 (end-to-end)")
    np.atleast_1d(axes)[-1].legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    fig.savefig(reports_dir / "failure_analysis.png", dpi=150)
    plt.close(fig)
    print(f"\nFailure analysis reports written to {reports_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Robustness analysis under perturbations.")
    parser.add_argument("--per-class", type=int, default=60,
                        help="Number of test images per class to perturb.")
    parser.add_argument("--reports", type=Path, default=config.REPORTS_DIR)
    args = parser.parse_args()
    run_analysis(args.per_class, args.reports)


if __name__ == "__main__":
    main()
