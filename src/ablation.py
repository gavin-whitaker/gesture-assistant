"""Ablation studies on the HaGRID landmark dataset (same split as training).

1. Feature blocks: which of coordinates / distances / angles matter, on the
   clean test set and under in-plane rotation of the test hands.
2. Mirror augmentation: with vs. without, tested on original and mirrored
   (other-hand) test hands.
3. Training-set size: learning curves.
4. Confidence threshold: accuracy vs. coverage of the MLP.
5. Temporal filtering: simulated webcam streams (held gestures, jitter,
   dropped frames, transition poses) through the real debouncer + trigger
   engine, compared with firing on every per-frame label change.

Usage:
    python -m src.ablation [--quick]
"""

from __future__ import annotations

import argparse
import time
from collections import deque

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from src import config
from src.baseline_heuristic import HeuristicClassifier
from src.debouncer import TemporalDebouncer
from src.feature_engineering import batch_extract
from src.models import TorchMLPClassifier, build_random_forest, build_svm
from src.profile import Binding
from src.train import load_dataset, load_split
from src.triggers import TriggerEngine

N_COORD, N_DIST = config.NUM_COORD_FEATURES, config.NUM_DISTANCE_FEATURES
BLOCKS = {
    "coords": np.arange(0, N_COORD),
    "dists": np.arange(N_COORD, N_COORD + N_DIST),
    "angles": np.arange(N_COORD + N_DIST, config.FEATURE_DIM),
}
FEATURE_SETS = {
    "coords (63)": ["coords"],
    "dists (15)": ["dists"],
    "angles (15)": ["angles"],
    "dists+angles (30)": ["dists", "angles"],
    "coords+dists (78)": ["coords", "dists"],
    "coords+angles (78)": ["coords", "angles"],
    "all (93)": ["coords", "dists", "angles"],
}
ROTATIONS = [-90, -60, -45, -30, -15, 0, 15, 30, 45, 60, 90]
MODELS = ["svm", "rf", "mlp"]
FPS = 30


def columns(blocks: list[str]) -> np.ndarray:
    return np.concatenate([BLOCKS[b] for b in blocks])


def make_model(name: str, dim: int, quick: bool):
    if name == "svm":
        return build_svm()
    if name == "rf":
        return build_random_forest()
    return TorchMLPClassifier(input_dim=dim, epochs=40 if quick else config.MLP_EPOCHS)


def rotate(raw: np.ndarray, degrees: float) -> np.ndarray:
    """Rotate hands in the image plane about the wrist."""
    t = np.deg2rad(degrees)
    rot = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    out = raw.copy()
    xy = raw[:, :, :2] - raw[:, :1, :2]
    out[:, :, :2] = xy @ rot.T + raw[:, :1, :2]
    return out


def mirror(raw: np.ndarray) -> np.ndarray:
    out = raw.copy()
    out[:, :, 0] *= -1.0
    return out


def macro_f1(y, pred) -> float:
    return float(f1_score(y, pred, average="macro"))


# --------------------------------------------------------------------------
def feature_ablation(raw_tr, y_tr, raw_te, y_te, quick):
    X_tr = batch_extract(np.concatenate([raw_tr, mirror(raw_tr)]))
    y_tr2 = np.concatenate([y_tr, y_tr])
    X_rot = {a: batch_extract(rotate(raw_te, a)) for a in ROTATIONS}
    rows, sweep = [], []
    for set_name, blocks in FEATURE_SETS.items():
        cols = columns(blocks)
        for m in MODELS:
            t0 = time.perf_counter()
            model = make_model(m, len(cols), quick).fit(X_tr[:, cols], y_tr2)
            secs = time.perf_counter() - t0
            f1 = {a: macro_f1(y_te, model.predict(X_rot[a][:, cols])) for a in ROTATIONS}
            rows.append({"features": set_name, "dim": len(cols), "model": m,
                         "f1_clean": f1[0], "acc_clean": accuracy_score(
                             y_te, model.predict(X_rot[0][:, cols])),
                         "f1_rot45": (f1[45] + f1[-45]) / 2,
                         "f1_rot90": (f1[90] + f1[-90]) / 2, "train_s": secs})
            sweep += [{"features": set_name, "model": m, "degrees": a, "f1": f1[a]}
                      for a in ROTATIONS]
            print(f"  {set_name:<20} {m:<4} F1={f1[0]:.4f} rot45={rows[-1]['f1_rot45']:.4f}"
                  f" rot90={rows[-1]['f1_rot90']:.4f}")
    heur = HeuristicClassifier()
    for a in ROTATIONS:
        pred = [config.CLASS_TO_ID[p] for p in heur.predict(rotate(raw_te, a))]
        sweep.append({"features": "rules", "model": "heuristic", "degrees": a,
                      "f1": macro_f1(y_te, pred)})
    return pd.DataFrame(rows), pd.DataFrame(sweep)


def mirror_ablation(raw_tr, y_tr, raw_te, y_te, quick):
    X_te, X_te_m = batch_extract(raw_te), batch_extract(mirror(raw_te))
    rows = []
    for aug in (False, True):
        raw_fit = np.concatenate([raw_tr, mirror(raw_tr)]) if aug else raw_tr
        y_fit = np.concatenate([y_tr, y_tr]) if aug else y_tr
        X_fit = batch_extract(raw_fit)
        for m in MODELS:
            model = make_model(m, config.FEATURE_DIM, quick).fit(X_fit, y_fit)
            rows.append({"mirror_aug": aug, "model": m,
                         "f1_original": macro_f1(y_te, model.predict(X_te)),
                         "f1_mirrored": macro_f1(y_te, model.predict(X_te_m))})
            print(f"  mirror_aug={aug!s:<5} {m:<4} orig={rows[-1]['f1_original']:.4f} "
                  f"mirrored={rows[-1]['f1_mirrored']:.4f}")
    return pd.DataFrame(rows)


def learning_curve(raw_tr, y_tr, raw_te, y_te, quick):
    rng = np.random.default_rng(config.SEED)
    X_te = batch_extract(raw_te)
    rows = []
    for frac in (0.02, 0.05, 0.1, 0.25, 0.5, 1.0):
        idx = np.concatenate([
            rng.choice(np.where(y_tr == c)[0], max(3, int(frac * (y_tr == c).sum())),
                       replace=False)
            for c in np.unique(y_tr)])
        X_fit = batch_extract(np.concatenate([raw_tr[idx], mirror(raw_tr[idx])]))
        y_fit = np.concatenate([y_tr[idx], y_tr[idx]])
        for m in MODELS:
            model = make_model(m, config.FEATURE_DIM, quick).fit(X_fit, y_fit)
            rows.append({"fraction": frac, "n_train_images": len(idx), "model": m,
                         "f1": macro_f1(y_te, model.predict(X_te))})
            print(f"  frac={frac:<5} n={len(idx):<5} {m:<4} F1={rows[-1]['f1']:.4f}")
    return pd.DataFrame(rows)


def confidence_sweep(mlp, X_te, y_te):
    proba = mlp.predict_proba(X_te)
    conf, pred = proba.max(1), proba.argmax(1)
    rows = []
    for t in np.round(np.arange(0.3, 1.0, 0.05), 2):
        keep = conf >= t
        rows.append({"threshold": t, "coverage": keep.mean(),
                     "accuracy_kept": (pred[keep] == y_te[keep]).mean() if keep.any() else np.nan,
                     "errors_per_1000_frames": ((pred != y_te) & keep).mean() * 1000})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
def simulate_streams(mlp, raw_te, y_te, n_videos, jitter, rng, drop_p=0.05):
    """Synthetic 30 fps streams: per-frame labels plus ground-truth segments."""
    by_class = {c: raw_te[y_te == c] for c in np.unique(y_te)}
    videos = []
    for _ in range(n_videos):
        frames, segments = [], []
        for _ in range(10):
            g = int(rng.integers(len(by_class)))
            start = len(frames)
            for _ in range(int(rng.integers(20, 61))):          # hold 0.67-2 s
                frames.append(by_class[g][rng.integers(len(by_class[g]))])
            segments.append((start, len(frames), g))
            for _ in range(int(rng.integers(3, 9))):            # transition poses
                c = int(rng.integers(len(by_class)))
                frames.append(by_class[c][rng.integers(len(by_class[c]))])
            frames += [None] * int(rng.integers(0, 16))          # hand leaves
        videos.append((frames, segments))

    pts = [f for v in videos for f in v[0] if f is not None]
    arr = np.stack(pts)
    scale = np.linalg.norm(arr[:, :, :2] - arr[:, :1, :2], axis=2).max(1)
    arr = arr + rng.normal(0, 1, arr.shape) * (jitter * scale)[:, None, None]
    proba = mlp.predict_proba(batch_extract(arr))
    labels = np.where(proba.max(1) >= config.MIN_CONFIDENCE, proba.argmax(1), -1)

    out, k = [], 0
    for frames, segments in videos:
        seq = []
        for f in frames:
            if f is None or rng.random() < drop_p:
                seq.append(None)
            else:
                seq.append(None if labels[k] < 0 else config.CLASSES[labels[k]])
            k += f is not None
        out.append((seq, segments))
    return out


def run_strategy(seq, window, threshold, cooldown):
    """Return fired (frame, gesture) pairs. window=0 means no temporal filter."""
    engine = TriggerEngine([Binding(id=g, gesture=g, macro=g) for g in config.CLASSES],
                           cooldown_seconds=cooldown)
    deb = TemporalDebouncer(window, threshold) if window else None
    fires = []
    for i, label in enumerate(seq):
        if deb is not None:
            deb.buffer.append(label)
            label = deb.stable_label
        for ev in engine.update(label, None, now=i / FPS):
            fires.append((i, ev.binding.gesture))
    return fires


def score(videos, window, threshold, cooldown):
    hits = false = n_seg = 0
    latencies = []
    for seq, segments in videos:
        fires = run_strategy(seq, window, threshold, cooldown)
        n_seg += len(segments)
        got = set()
        for frame, g in fires:
            seg = max((s for s in segments if s[0] <= frame), default=None, key=lambda s: s[0])
            if seg is None:
                false += 1
                continue
            idx = segments.index(seg)
            if config.CLASSES[seg[2]] == g and idx not in got:
                got.add(idx)
                latencies.append((frame - seg[0]) / FPS * 1000)
            else:
                false += 1
        hits += len(got)
    return {"hit_rate": hits / n_seg, "false_per_100": false / n_seg * 100,
            "latency_ms": float(np.median(latencies)) if latencies else np.nan}


DEBOUNCE_CONFIGS = [("none", 0, 0, 0.0), ("none + 1 s cooldown", 0, 0, 1.0),
                    ("3/2", 3, 2, 1.0), ("5/3", 5, 3, 1.0), ("7/5 (default)", 7, 5, 1.0),
                    ("9/7", 9, 7, 1.0), ("15/11", 15, 11, 1.0)]


def debounce_ablation(mlp, raw_te, y_te, quick):
    rng = np.random.default_rng(config.SEED)
    n = 20 if quick else 60
    rows = []
    for jitter in (0.0, 0.02, 0.04, 0.06):
        videos = simulate_streams(mlp, raw_te, y_te, n, jitter, rng)
        for name, w, t, cd in DEBOUNCE_CONFIGS:
            rows.append({"jitter": jitter, "config": name, "window": w, "threshold": t,
                         **score(videos, w, t, cd)})
            r = rows[-1]
            print(f"  jitter={jitter:.2f} {name:<22} hit={r['hit_rate']:.3f} "
                  f"false/100={r['false_per_100']:.1f} latency={r['latency_ms']:.0f}ms")
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
def to_md(df: pd.DataFrame) -> str:
    return df.to_markdown(index=False, floatfmt=".4f")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ablation studies.")
    parser.add_argument("--quick", action="store_true", help="Fewer MLP epochs / videos.")
    args = parser.parse_args()

    df, _X, y, raw = load_dataset()
    tr, te = load_split(len(df))
    raw_tr, y_tr, raw_te, y_te = raw[tr], y[tr], raw[te], y[te]
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out = config.REPORTS_DIR

    print("1. Feature blocks + rotation")
    feats, sweep = feature_ablation(raw_tr, y_tr, raw_te, y_te, args.quick)
    print("2. Mirror augmentation")
    mir = mirror_ablation(raw_tr, y_tr, raw_te, y_te, args.quick)
    print("3. Learning curve")
    lc = learning_curve(raw_tr, y_tr, raw_te, y_te, args.quick)

    mlp = TorchMLPClassifier.load(config.MLP_PATH)
    print("4. Confidence threshold")
    conf = confidence_sweep(mlp, batch_extract(raw_te), y_te)
    print("5. Temporal filtering (simulated streams)")
    deb = debounce_ablation(mlp, raw_te, y_te, args.quick)

    for name, frame in [("ablation_features", feats), ("ablation_rotation", sweep),
                        ("ablation_mirror", mir), ("ablation_learning_curve", lc),
                        ("ablation_confidence", conf), ("ablation_debounce", deb)]:
        frame.to_csv(out / f"{name}.csv", index=False)

    md = ["# Ablation studies", "",
          f"Split: {len(tr)} train images (x2 with mirroring), {len(te)} test images.", "",
          "## 1. Feature blocks (macro-F1; rot = mean of +/- angle)", "", to_md(feats), "",
          "## 2. Mirror augmentation", "", to_md(mir), "",
          "## 3. Learning curve", "", to_md(lc.pivot(index=["fraction", "n_train_images"],
                                                     columns="model", values="f1")
                                            .reset_index()), "",
          "## 4. MLP confidence threshold", "", to_md(conf), "",
          "## 5. Temporal filtering on simulated streams", "",
          "Hit rate = held gestures that fired correctly; false/100 = wrong or duplicate "
          "fires per 100 held gestures; latency = median time from gesture start to fire.",
          "", to_md(deb)]
    (out / "ablation.md").write_text("\n".join(md) + "\n")
    print(f"Wrote {out / 'ablation.md'}")


if __name__ == "__main__":
    main()
