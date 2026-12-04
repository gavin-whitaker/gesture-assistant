"""Render the app icon to macos/GestureAssistant.icns (macOS iconutil)."""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from PySide6.QtGui import QGuiApplication

from app.icon import app_pixmap

OUT = Path(__file__).resolve().parent / "GestureAssistant.icns"
SIZES = (16, 32, 128, 256, 512)


def main() -> None:
    QGuiApplication(sys.argv)
    with tempfile.TemporaryDirectory() as tmp:
        iconset = Path(tmp) / "GestureAssistant.iconset"
        iconset.mkdir()
        for size in SIZES:
            app_pixmap(size).save(str(iconset / f"icon_{size}x{size}.png"))
            app_pixmap(size * 2).save(str(iconset / f"icon_{size}x{size}@2x.png"))
        subprocess.run(["iconutil", "-c", "icns", str(iconset), "-o", str(OUT)], check=True)
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    if shutil.which("iconutil") is None:
        sys.exit("iconutil not found (macOS only)")
    main()
