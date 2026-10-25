"""Download a HaGRID subset from Kaggle and keep only the 6 target classes.

Uses the ``innominate817/hagrid-sample-30k-384p`` dataset (~860 MB, ~1.7k
images per class at 384p with HaGRID bounding-box annotations). Only the
target classes and their annotation JSONs are extracted:

    data/raw_hagrid/<class>/*.jpg
    data/raw_hagrid/annotations/<class>.json

Requires Kaggle API credentials (``~/.kaggle/kaggle.json``,
``~/.kaggle/access_token`` or the ``KAGGLE_*`` environment variables).

Usage:
    python -m src.data_download [--zip PATH] [--keep-zip]
"""

from __future__ import annotations

import argparse
import shutil
import zipfile
from pathlib import Path

from tqdm import tqdm

from src import config

DATASET_SLUG = "innominate817/hagrid-sample-30k-384p"
ZIP_NAME = "hagrid-sample-30k-384p.zip"


def download_zip(dest_dir: Path) -> Path:
    """Download the dataset archive with the Kaggle API and return its path."""
    from kaggle.api.kaggle_api_extended import KaggleApi

    dest_dir.mkdir(parents=True, exist_ok=True)
    api = KaggleApi()
    api.authenticate()
    print(f"Downloading {DATASET_SLUG} to {dest_dir} ...")
    api.dataset_download_files(DATASET_SLUG, path=str(dest_dir), unzip=False, quiet=False)
    zip_path = dest_dir / ZIP_NAME
    if not zip_path.exists():
        candidates = sorted(dest_dir.glob("*.zip"))
        if not candidates:
            raise FileNotFoundError("Kaggle download finished but no zip was found.")
        zip_path = candidates[0]
    return zip_path


def _target_for_member(name: str, out_dir: Path) -> Path | None:
    """Map an archive member to its output path, or None if not needed."""
    parts = Path(name).parts
    if len(parts) < 2 or name.endswith("/"):
        return None
    parent, filename = parts[-2], parts[-1]
    if parent == "ann_train_val" and filename.endswith(".json"):
        cls = filename[:-5]
        if cls in config.CLASSES:
            return out_dir / "annotations" / filename
        return None
    if parent.startswith("train_val_"):
        cls = parent[len("train_val_"):]
        if cls in config.CLASSES and filename.lower().endswith(".jpg"):
            return out_dir / cls / filename
    return None


def extract_target_classes(zip_path: Path, out_dir: Path) -> dict[str, int]:
    """Extract only the target classes and annotations from the archive."""
    counts = {cls: 0 for cls in config.CLASSES}
    with zipfile.ZipFile(zip_path) as zf:
        members = zf.namelist()
        for name in tqdm(members, desc="Extracting", unit="file"):
            target = _target_for_member(name, out_dir)
            if target is None:
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(name) as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst)
            if target.parent.name in counts:
                counts[target.parent.name] += 1
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--zip", type=Path, default=None,
                        help="Use an already-downloaded archive instead of downloading.")
    parser.add_argument("--out", type=Path, default=config.RAW_HAGRID_DIR)
    parser.add_argument("--keep-zip", action="store_true",
                        help="Keep the downloaded archive after extraction.")
    args = parser.parse_args()

    zip_path = args.zip or download_zip(config.DATA_DIR / "downloads")
    counts = extract_target_classes(zip_path, args.out)
    for cls, n in counts.items():
        print(f"  {cls:<8} {n:>6} images")
    if args.zip is None and not args.keep_zip:
        zip_path.unlink(missing_ok=True)
    print(f"Done. Images are in {args.out}")


if __name__ == "__main__":
    main()
