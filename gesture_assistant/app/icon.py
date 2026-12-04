"""App and menu bar icons, loaded from app/assets (see macos/import_icon.py)."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QIcon, QPainter, QPixmap

ASSETS = Path(__file__).resolve().parent / "assets"
LINE_COLOR = QColor("#70C8DD")
ACTIVE_DOT = QColor("#2ECC71")


def app_pixmap(size: int = 512) -> QPixmap:
    return QPixmap(str(ASSETS / "icon.png")).scaled(
        size, size, Qt.AspectRatioMode.KeepAspectRatio,
        Qt.TransformationMode.SmoothTransformation)


def app_icon() -> QIcon:
    return QIcon(str(ASSETS / "icon.png"))


def tray_icon(active: bool) -> QIcon:
    """Menu bar icon. Off: a template image macOS tints for light/dark menu bars.
    On: the line art in its own color with a green dot."""
    pm = QPixmap(str(ASSETS / "tray.png"))
    if not active:
        pm.setDevicePixelRatio(2.0)
        icon = QIcon(pm)
        icon.setIsMask(True)
        return icon
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceIn)
    p.fillRect(pm.rect(), LINE_COLOR)
    p.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceOver)
    p.setBrush(ACTIVE_DOT)
    p.setPen(Qt.PenStyle.NoPen)
    s = pm.width()
    p.drawEllipse(QRectF(s - 14, s - 14, 13, 13))
    p.end()
    pm.setDevicePixelRatio(2.0)
    return QIcon(pm)
