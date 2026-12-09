"""Render presentation-ready figures into reports/presentation/.

Usage:
    python -m src.presentation_figures
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle
from PIL import Image

from src import config
from src.feature_engineering import landmarks_to_array, normalize_landmarks
from src.train import load_dataset, load_split

OUT = config.REPORTS_DIR / "presentation"
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
    (5, 9), (9, 13), (13, 17),
]


def save(fig, name: str) -> Path:
    path = OUT / name
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  {path.name}")
    return path


def style():
    plt.rcParams.update({
        "font.size": 11, "axes.titlesize": 13, "axes.labelsize": 11,
        "figure.facecolor": "white", "axes.facecolor": "white",
        "axes.grid": True, "grid.alpha": 0.25,
    })


# ------------------------------------------------------------------ plots
def benchmark_bars():
    df = pd.read_csv(config.REPORTS_DIR / "metrics_summary.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    colors = ["#7f8c8d", "#3498db", "#2ecc71", "#9b59b6"]
    axes[0].bar(df["model"], df["f1_macro"], color=colors)
    axes[0].set_ylim(0.95, 1.0)
    axes[0].set_ylabel("Macro F1")
    axes[0].set_title("Offline accuracy (n_test = 1,911)")
    for i, v in enumerate(df["f1_macro"]):
        axes[0].text(i, v + 0.001, f"{v:.3f}", ha="center", fontsize=9)
    axes[1].bar(df["model"], df["latency_ms_per_sample"], color=colors)
    axes[1].set_ylabel("ms per hand")
    axes[1].set_title("Classification latency")
    for i, v in enumerate(df["latency_ms_per_sample"]):
        axes[1].text(i, v + 0.002, f"{v:.3f}", ha="center", fontsize=9)
    fig.tight_layout()
    save(fig, "01_benchmark.png")


def per_class_heatmap():
    df = pd.read_csv(config.REPORTS_DIR / "per_class_accuracy.csv", index_col=0)
    fig, ax = plt.subplots(figsize=(8, 3.5))
    im = ax.imshow(df.values, vmin=0.9, vmax=1.0, cmap="RdYlGn")
    ax.set_xticks(range(len(df.columns)))
    ax.set_xticklabels(df.columns)
    ax.set_yticks(range(len(df.index)))
    ax.set_yticklabels(df.index)
    for i in range(df.shape[0]):
        for j in range(df.shape[1]):
            ax.text(j, i, f"{df.values[i, j]:.3f}", ha="center", va="center", fontsize=9)
    ax.set_title("Per-class accuracy")
    fig.colorbar(im, ax=ax, fraction=0.03)
    fig.tight_layout()
    save(fig, "02_per_class.png")


def failure_plot():
    src = config.REPORTS_DIR / "failure_analysis.png"
    if src.exists():
        (OUT / "03_failure_analysis.png").write_bytes(src.read_bytes())
        print("  03_failure_analysis.png (copied)")


def feature_ablation_plot():
    df = pd.read_csv(config.REPORTS_DIR / "ablation_features.csv")
    pivot = df.pivot(index="features", columns="model", values="f1_clean")
    order = ["coords (63)", "dists (15)", "angles (15)", "dists+angles (30)",
             "coords+dists (78)", "coords+angles (78)", "all (93)"]
    pivot = pivot.reindex(order)
    fig, ax = plt.subplots(figsize=(10, 4.5))
    pivot.plot(kind="bar", ax=ax, color=["#3498db", "#2ecc71", "#9b59b6"], width=0.8)
    ax.set_ylim(0.2, 1.05)
    ax.set_ylabel("Macro F1 (clean test)")
    ax.set_title("Feature-block ablation")
    ax.legend(title="model")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=25, ha="right")
    fig.tight_layout()
    save(fig, "04_feature_ablation.png")


def rotation_plot():
    df = pd.read_csv(config.REPORTS_DIR / "ablation_rotation.csv")
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for (feat, model), g in df.groupby(["features", "model"]):
        if feat not in ("all (93)", "dists+angles (30)", "rules"):
            continue
        style_kw = {"linestyle": "--"} if feat == "dists+angles (30)" else {}
        ax.plot(g["degrees"], g["f1"], label=f"{model}/{feat}", marker="o",
                markersize=3, **style_kw)
    ax.set_xlabel("In-plane rotation (degrees)")
    ax.set_ylabel("Macro F1")
    ax.set_title("Rotation robustness by feature set")
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    save(fig, "05_rotation.png")


def mirror_plot():
    df = pd.read_csv(config.REPORTS_DIR / "ablation_mirror.csv")
    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(df))
    w = 0.35
    ax.bar(x - w / 2, df["f1_original"], w, label="original hand", color="#3498db")
    ax.bar(x + w / 2, df["f1_mirrored"], w, label="mirrored (other hand)", color="#e67e22")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{m}\naug={a}" for m, a in zip(df["model"], df["mirror_aug"])])
    ax.set_ylim(0.97, 1.0)
    ax.set_ylabel("Macro F1")
    ax.set_title("Mirror augmentation: original vs. other-hand test")
    ax.legend()
    fig.tight_layout()
    save(fig, "06_mirror_aug.png")


def learning_curve_plot():
    df = pd.read_csv(config.REPORTS_DIR / "ablation_learning_curve.csv")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for m, g in df.groupby("model"):
        ax.plot(g["n_train_images"], g["f1"], marker="o", label=m)
    ax.set_xscale("log")
    ax.set_xlabel("Training images (before mirroring)")
    ax.set_ylabel("Macro F1")
    ax.set_title("Learning curve")
    ax.set_ylim(0.97, 1.0)
    ax.legend()
    fig.tight_layout()
    save(fig, "07_learning_curve.png")


def confidence_plot():
    df = pd.read_csv(config.REPORTS_DIR / "ablation_confidence.csv")
    fig, ax1 = plt.subplots(figsize=(8, 4.5))
    ax1.plot(df["threshold"], df["coverage"], "o-", color="#3498db", label="coverage")
    ax1.set_xlabel("Minimum confidence")
    ax1.set_ylabel("Coverage (fraction of frames kept)", color="#3498db")
    ax2 = ax1.twinx()
    ax2.plot(df["threshold"], df["accuracy_kept"], "s-", color="#2ecc71", label="accuracy on kept")
    ax2.set_ylabel("Accuracy on kept frames", color="#2ecc71")
    ax2.set_ylim(0.98, 1.005)
    ax1.set_title("MLP confidence threshold: coverage vs. accuracy")
    ax1.axvline(0.6, color="gray", linestyle="--", alpha=0.6, label="default 0.6")
    fig.tight_layout()
    save(fig, "08_confidence.png")


def debounce_plot():
    df = pd.read_csv(config.REPORTS_DIR / "ablation_debounce.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for jitter, g in df.groupby("jitter"):
        axes[0].plot(range(len(g)), g["false_per_100"], marker="o", label=f"jitter={jitter}")
        axes[1].plot(range(len(g)), g["hit_rate"], marker="o", label=f"jitter={jitter}")
    labels = df[df["jitter"] == 0]["config"].tolist()
    for ax, title, ylabel in ((axes[0], "False fires", "False / 100 held gestures"),
                              (axes[1], "Hit rate", "Correct fires / held gestures")):
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=8)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.legend(fontsize=8)
    fig.suptitle("Temporal filtering on simulated 30 fps streams", y=1.02)
    fig.tight_layout()
    save(fig, "09_debounce.png")


# --------------------------------------------------------------- diagrams
def pipeline_diagram():
    fig, ax = plt.subplots(figsize=(12, 3.2))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 3)
    ax.axis("off")
    boxes = [
        (0.3, "Webcam\n720p"), (2.3, "MediaPipe\nHands"), (4.3, "93-D\nfeatures"),
        (6.3, "Classifier\n(MLP/RF/SVM)"), (8.3, "Debounce\n+ triggers"),
        (10.3, "Macro\nrunner"),
    ]
    for x, text in boxes:
        ax.add_patch(FancyBboxPatch((x, 0.9), 1.6, 1.3, boxstyle="round,pad=0.05,rounding_size=0.15",
                                    facecolor="#eef5ff", edgecolor="#2c3e50", linewidth=1.5))
        ax.text(x + 0.8, 1.55, text, ha="center", va="center", fontsize=10)
    for x in (1.9, 3.9, 5.9, 7.9, 9.9):
        ax.annotate("", xy=(x + 0.4, 1.55), xytext=(x, 1.55),
                    arrowprops=dict(arrowstyle="->", color="#2c3e50", lw=1.5))
    ax.set_title("Live pipeline", fontsize=14, pad=8)
    save(fig, "10_pipeline.png")


def feature_diagram():
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8))
    # Load one palm sample for a real skeleton
    df, _, y, raw = load_dataset()
    palm = raw[y == 0][0]
    norm = normalize_landmarks(palm)

    def draw_hand(ax, points, title, extra=None):
        ax.set_aspect("equal")
        ax.set_title(title)
        ax.axis("off")
        pts = points[:, :2].copy()
        pts[:, 1] *= -1  # image coords -> plot coords
        for a, b in HAND_CONNECTIONS:
            ax.plot([pts[a, 0], pts[b, 0]], [pts[a, 1], pts[b, 1]],
                    color="#7f8c8d", lw=1.5, zorder=1)
        ax.scatter(pts[:, 0], pts[:, 1], c="#2c3e50", s=18, zorder=2)
        if extra:
            extra(ax, pts)

    def add_dists(ax, pts):
        tips = [0, 4, 8, 12, 16, 20]
        for i, a in enumerate(tips):
            for b in tips[i + 1:]:
                ax.plot([pts[a, 0], pts[b, 0]], [pts[a, 1], pts[b, 1]],
                        color="#3498db", lw=0.8, alpha=0.7, zorder=0)

    def add_angles(ax, pts):
        chains = [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12],
                  [13, 14, 15, 16], [17, 18, 19, 20]]
        for chain in chains:
            for i in range(len(chain) - 2):
                a, b, c = chain[i], chain[i + 1], chain[i + 2]
                circ = Circle(pts[b], 0.04, fill=False, color="#e74c3c", lw=1.2, zorder=3)
                ax.add_patch(circ)

    draw_hand(axes[0], norm, "63 coords\n(wrist-centered, unit scale)")
    draw_hand(axes[1], norm, "15 fingertip distances\n(rotation-invariant)", add_dists)
    draw_hand(axes[2], norm, "15 joint angles\n(rotation-invariant)", add_angles)
    fig.suptitle("93-D feature vector", fontsize=14)
    fig.tight_layout()
    save(fig, "11_features.png")


def system_diagram():
    fig, ax = plt.subplots(figsize=(11, 5.5))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 5.5)
    ax.axis("off")

    def box(x, y, w, h, text, color="#eef5ff"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.12",
                                    facecolor=color, edgecolor="#2c3e50", linewidth=1.3))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=9)

    box(0.3, 4.0, 3.2, 1.1, "PySide6 dashboard\nLive / Bindings / Macros /\nGestures / Settings", "#dff0d8")
    box(4.0, 4.0, 3.0, 1.1, "EngineThread (QThread)\ncamera + AssistantCore", "#fcf8e3")
    box(7.5, 4.0, 3.0, 1.1, "Menu bar icon\nStart / Stop / Quit", "#dff0d8")

    box(0.3, 2.3, 2.4, 1.1, "Recognizer\nMediaPipe + model", "#eef5ff")
    box(3.0, 2.3, 2.4, 1.1, "Debouncer\n7 frames / 5 agree", "#eef5ff")
    box(5.7, 2.3, 2.4, 1.1, "TriggerEngine\ntap / hold / combo", "#eef5ff")
    box(8.4, 2.3, 2.3, 1.1, "MacroRunner\n12 step types", "#eef5ff")

    box(0.3, 0.4, 3.2, 1.3, "profile.json\nsettings, macros, bindings", "#f5eef8")
    box(3.9, 0.4, 3.2, 1.3, "custom samples + MLP\nuser retraining", "#f5eef8")
    box(7.5, 0.4, 3.0, 1.3, "macOS actions\nmedia keys, apps,\nwindow tiling, scripts", "#fdebd0")

    for x1, x2, y in ((3.5, 4.0, 4.55), (7.0, 7.5, 4.55)):
        ax.annotate("", xy=(x2, y), xytext=(x1, y),
                    arrowprops=dict(arrowstyle="->", color="#2c3e50", lw=1.2))
    for x in (1.5, 4.2, 6.9, 9.5):
        ax.annotate("", xy=(x, 3.4), xytext=(x, 4.0),
                    arrowprops=dict(arrowstyle="->", color="#2c3e50", lw=1.0))
    ax.annotate("", xy=(2.0, 1.7), xytext=(5.5, 2.3),
                arrowprops=dict(arrowstyle="->", color="#7f8c8d", lw=1.0, connectionstyle="arc3,rad=0.2"))
    ax.annotate("", xy=(9.0, 1.7), xytext=(9.5, 2.3),
                arrowprops=dict(arrowstyle="->", color="#7f8c8d", lw=1.0))
    ax.set_title("App architecture", fontsize=14)
    save(fig, "12_architecture.png")


def trigger_diagram():
    fig, ax = plt.subplots(figsize=(10, 3.5))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4)
    ax.axis("off")
    rows = [
        (3.0, "tap", "episode starts → fire once\n(deferred if a hold/combo also exists for that gesture)"),
        (2.1, "repeat", "re-fire every cooldown while held (volume up / down)"),
        (1.2, "hold", "fire once the episode lasts N seconds (default: OK 1 s → quit)"),
        (0.3, "combo", "gesture A ends, then B within T seconds (two-gesture shortcuts)"),
    ]
    colors = ["#3498db", "#1abc9c", "#e67e22", "#9b59b6"]
    for (y, name, desc), c in zip(rows, colors):
        ax.add_patch(FancyBboxPatch((0.3, y), 1.6, 0.7, boxstyle="round,pad=0.04,rounding_size=0.1",
                                    facecolor=c, edgecolor="#2c3e50", alpha=0.85))
        ax.text(1.1, y + 0.35, name, ha="center", va="center", color="white",
                fontsize=11, fontweight="bold")
        ax.text(2.2, y + 0.35, desc, ha="left", va="center", fontsize=10)
    ax.set_title("Trigger types", fontsize=14)
    save(fig, "13_triggers.png")


# --------------------------------------------------------- sample images
def gesture_grid():
    root = config.RAW_HAGRID_DIR
    fig, axes = plt.subplots(2, 3, figsize=(10, 7))
    for ax, cls in zip(axes.flat, config.CLASSES):
        folder = root / cls
        files = sorted(folder.glob("*.jpg")) + sorted(folder.glob("*.png"))
        img = Image.open(files[len(files) // 3]).convert("RGB")
        ax.imshow(img)
        ax.set_title(cls, fontsize=14)
        ax.axis("off")
    fig.suptitle("HaGRID examples (6 classes)", fontsize=15)
    fig.tight_layout()
    save(fig, "14_gesture_examples.png")


def copy_confusion():
    for name in ("heuristic", "svm", "rf", "mlp"):
        src = config.REPORTS_DIR / f"confusion_{name}.png"
        if src.exists():
            (OUT / f"15_confusion_{name}.png").write_bytes(src.read_bytes())
            print(f"  15_confusion_{name}.png (copied)")


def copy_icon():
    src = Path(__file__).resolve().parent.parent / "app" / "assets" / "icon.png"
    if src.exists():
        (OUT / "16_app_icon.png").write_bytes(src.read_bytes())
        print("  16_app_icon.png (copied)")


def main() -> None:
    style()
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"Writing figures to {OUT}")
    benchmark_bars()
    per_class_heatmap()
    failure_plot()
    feature_ablation_plot()
    rotation_plot()
    mirror_plot()
    learning_curve_plot()
    confidence_plot()
    debounce_plot()
    pipeline_diagram()
    feature_diagram()
    system_diagram()
    trigger_diagram()
    gesture_grid()
    copy_confusion()
    copy_icon()
    print("Done.")


if __name__ == "__main__":
    main()
