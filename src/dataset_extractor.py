"""Extract MediaPipe hand keypoints from image folders into a feature CSV.

Expected input layout (HaGRID subset or custom webcam captures)::

    <input>/<class_name>/*.jpg
    <input>/annotations/<class_name>.json   # optional HaGRID bboxes

When HaGRID annotations are present, each image is cropped around the
annotated gesture box before detection, because hands occupy a small part
of HaGRID's full-body frames.

Output CSV columns: ``label, label_id, source_path, handedness``, the
engineered feature vector ``f0..f92`` and the raw aspect-corrected landmarks
``r0..r62`` (used by the heuristic baseline and for augmentation).

Usage:
    python -m src.dataset_extractor [--input DIR] [--output CSV]
                                    [--limit-per-class N] [--no-crop]
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
from tqdm import tqdm

from src import config
from src.feature_engineering import extract_features_from_points, landmarks_to_array

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


@dataclass
class HandDetection:
    """Result of running MediaPipe Hands on one image."""

    points: np.ndarray          # (21, 3) aspect-corrected (pixel-scale) coords
    landmarks: Any              # raw MediaPipe NormalizedLandmarkList
    handedness: str             # "Left" or "Right" as reported by MediaPipe
    score: float                # handedness classification confidence


def create_hands(static: bool = True):
    """Create a configured MediaPipe Hands instance."""
    params = config.MP_STATIC_CONFIG if static else config.MP_STREAM_CONFIG
    return mp.solutions.hands.Hands(**params)


def detect_hand(hands, image_bgr: np.ndarray) -> Optional[HandDetection]:
    """Run MediaPipe on a BGR image and return the first detected hand."""
    if image_bgr is None or image_bgr.size == 0:
        return None
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)
    if not result.multi_hand_landmarks:
        return None
    lms = result.multi_hand_landmarks[0]
    h, w = image_bgr.shape[:2]
    handed = "Right"
    score = 1.0
    if result.multi_handedness:
        cls = result.multi_handedness[0].classification[0]
        handed, score = cls.label, float(cls.score)
    return HandDetection(landmarks_to_array(lms, (w, h)), lms, handed, score)


def crop_to_bbox(image: np.ndarray, bbox: list[float], pad: float = 0.6) -> np.ndarray:
    """Crop a square region around a normalized ``[x, y, w, h]`` HaGRID box.

    Args:
        image: BGR image.
        bbox: Top-left x, y, width, height normalized to [0, 1].
        pad: Fractional padding added on each side relative to the box size.
    """
    h, w = image.shape[:2]
    bx, by, bw, bh = bbox
    cx, cy = (bx + bw / 2) * w, (by + bh / 2) * h
    side = max(bw * w, bh * h) * (1 + 2 * pad)
    x0, y0 = int(max(0, cx - side / 2)), int(max(0, cy - side / 2))
    x1, y1 = int(min(w, cx + side / 2)), int(min(h, cy + side / 2))
    if x1 <= x0 or y1 <= y0:
        return image
    return image[y0:y1, x0:x1]


def load_annotations(input_dir: Path) -> dict[str, dict]:
    """Load HaGRID annotation JSONs keyed by class, if available."""
    ann_dir = input_dir / "annotations"
    annotations: dict[str, dict] = {}
    if not ann_dir.is_dir():
        return annotations
    for cls in config.CLASSES:
        path = ann_dir / f"{cls}.json"
        if path.exists():
            with open(path) as f:
                annotations[cls] = json.load(f)
    return annotations


def gesture_bbox(annotation: dict, cls: str) -> Optional[list[float]]:
    """Return the bbox whose label matches the target gesture class."""
    for box, label in zip(annotation.get("bboxes", []), annotation.get("labels", [])):
        if label == cls:
            return box
    return None


def list_images(class_dir: Path, limit: Optional[int] = None) -> list[Path]:
    """Sorted image paths in a class folder, optionally truncated."""
    paths = sorted(p for p in class_dir.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)
    return paths[:limit] if limit else paths


def load_image(path: Path, cls: str, annotations: dict[str, dict], crop: bool) -> Optional[np.ndarray]:
    """Read an image and optionally crop it to its annotated gesture box."""
    image = cv2.imread(str(path))
    if image is None:
        return None
    if crop and cls in annotations:
        ann = annotations[cls].get(path.stem)
        box = gesture_bbox(ann, cls) if ann else None
        if box is not None:
            image = crop_to_bbox(image, box)
    return image


def build_row(det: HandDetection, cls: str, source: str) -> dict:
    """Assemble one CSV row from a detection."""
    feats = extract_features_from_points(det.points)
    row = {
        "label": cls,
        "label_id": config.CLASS_TO_ID[cls],
        "source_path": source,
        "handedness": det.handedness,
    }
    row.update({c: v for c, v in zip(config.FEATURE_COLUMNS, feats)})
    row.update({c: v for c, v in zip(config.RAW_COLUMNS, det.points.flatten())})
    return row


def extract_dataset(
    input_dir: Path,
    output_csv: Path,
    limit_per_class: Optional[int] = None,
    crop: bool = True,
) -> pd.DataFrame:
    """Run MediaPipe over every class folder and write the feature CSV."""
    annotations = load_annotations(input_dir) if crop else {}
    if crop and not annotations:
        print("No annotations found; processing full images without cropping.")

    rows: list[dict] = []
    stats: dict[str, tuple[int, int]] = {}
    with create_hands(static=True) as hands:
        for cls in config.CLASSES:
            class_dir = input_dir / cls
            if not class_dir.is_dir():
                print(f"[skip] missing class folder: {class_dir}")
                continue
            paths = list_images(class_dir, limit_per_class)
            detected = 0
            for path in tqdm(paths, desc=f"{cls:<8}", unit="img"):
                image = load_image(path, cls, annotations, crop)
                det = detect_hand(hands, image) if image is not None else None
                if det is None:
                    continue
                rows.append(build_row(det, cls, str(path.relative_to(input_dir))))
                detected += 1
            stats[cls] = (detected, len(paths))

    df = pd.DataFrame(rows)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_csv, index=False)

    print("\nDetection summary:")
    for cls, (det, total) in stats.items():
        rate = det / total if total else 0.0
        print(f"  {cls:<8} {det:>6}/{total:<6} ({rate:6.1%})")
    print(f"Wrote {len(df)} rows to {output_csv}")
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract hand keypoint features to CSV.")
    parser.add_argument("--input", type=Path, default=config.RAW_HAGRID_DIR)
    parser.add_argument("--output", type=Path, default=config.HAGRID_CSV)
    parser.add_argument("--limit-per-class", type=int, default=None)
    parser.add_argument("--no-crop", action="store_true",
                        help="Disable cropping to HaGRID annotation boxes.")
    args = parser.parse_args()
    extract_dataset(args.input, args.output, args.limit_per_class, crop=not args.no_crop)


if __name__ == "__main__":
    main()
