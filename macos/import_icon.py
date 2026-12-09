"""Turn a generated icon image into the app's icon assets.

Expects a dark rounded square with light line art on a white background.
Writes app/assets/icon.png (1024 px, transparent outside the square, with
macOS's standard margin) and app/assets/tray.png (the line art only, as an
alpha mask for the menu bar).

Usage: python -m macos.import_icon macos/icon_source.jpeg
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

ASSETS = Path(__file__).resolve().parent.parent / "app" / "assets"
CANVAS = 1024
CONTENT = 824          # Apple's icon grid: 824 px artwork on a 1024 px canvas
TRAY_SIZE = 44         # 22 pt menu bar icon at 2x
TRAY_CONTENT = 40


def _crop_square(bgr: np.ndarray) -> np.ndarray:
    """BGRA crop of the dark rounded square with a transparent outside."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    ys, xs = np.where(gray < 100)
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    crop, g = bgr[y0:y1, x0:x1].copy(), gray[y0:y1, x0:x1]

    # Exterior = light pixels connected to the corners; feather its edge.
    light = (g > 128).astype(np.uint8)
    exterior = np.zeros((g.shape[0] + 2, g.shape[1] + 2), np.uint8)
    for seed in ((0, 0), (g.shape[1] - 1, 0), (0, g.shape[0] - 1),
                 (g.shape[1] - 1, g.shape[0] - 1)):
        if light[seed[1], seed[0]]:
            cv2.floodFill(light, exterior, seed, 2)
    edge = cv2.dilate((light == 2).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0

    alpha = np.full(g.shape, 255, np.uint8)
    alpha[edge] = np.clip((250 - g[edge].astype(int)) * 255 // 250, 0, 255)
    crop[edge] = 0
    return np.dstack([crop, alpha])


def _line_art(bgra: np.ndarray) -> np.ndarray:
    """Alpha mask of the colored line art inside the square."""
    b, r = bgra[..., 0].astype(int), bgra[..., 2].astype(int)
    alpha = np.clip((b - r - 20) * 255 // 80, 0, 255).astype(np.uint8)
    alpha[bgra[..., 3] < 255] = 0
    ys, xs = np.where(alpha > 0)
    art = alpha[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    side = max(art.shape)
    square = np.zeros((side, side), np.uint8)
    oy, ox = (side - art.shape[0]) // 2, (side - art.shape[1]) // 2
    square[oy:oy + art.shape[0], ox:ox + art.shape[1]] = art
    return square


def _place(img: np.ndarray, canvas: int, content: int) -> np.ndarray:
    resized = cv2.resize(img, (content, content), interpolation=cv2.INTER_AREA)
    out = np.zeros((canvas, canvas) + img.shape[2:], np.uint8)
    o = (canvas - content) // 2
    out[o:o + content, o:o + content] = resized
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("image", type=Path)
    args = parser.parse_args()
    bgr = cv2.imread(str(args.image))
    if bgr is None:
        raise SystemExit(f"Could not read {args.image}")

    ASSETS.mkdir(parents=True, exist_ok=True)
    square = _crop_square(bgr)
    cv2.imwrite(str(ASSETS / "icon.png"), _place(square, CANVAS, CONTENT))
    mask = _place(_line_art(square), TRAY_SIZE, TRAY_CONTENT)
    tray = np.dstack([np.zeros_like(mask)] * 3 + [mask])
    cv2.imwrite(str(ASSETS / "tray.png"), tray)
    print(f"Wrote {ASSETS / 'icon.png'} and {ASSETS / 'tray.png'}")


if __name__ == "__main__":
    main()
