"""App and menu bar icons drawn with QPainter (no image assets needed)."""

from __future__ import annotations

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QFont, QIcon, QLinearGradient, QPainter, QPainterPath, QPixmap


def app_pixmap(size: int = 512) -> QPixmap:
    """Rounded-square app icon with a raised hand."""
    pm = QPixmap(size, size)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    margin = size * 0.08
    rect = QRectF(margin, margin, size - 2 * margin, size - 2 * margin)
    grad = QLinearGradient(rect.topLeft(), rect.bottomRight())
    grad.setColorAt(0, QColor("#5B7CFA"))
    grad.setColorAt(1, QColor("#8E44EC"))
    path = QPainterPath()
    path.addRoundedRect(rect, size * 0.2, size * 0.2)
    p.fillPath(path, grad)
    font = QFont("Apple Color Emoji")
    font.setPixelSize(int(size * 0.5))
    p.setFont(font)
    p.drawText(rect, Qt.AlignmentFlag.AlignCenter, "\u270B")
    p.end()
    return pm


def app_icon() -> QIcon:
    icon = QIcon()
    for s in (16, 32, 64, 128, 256, 512):
        icon.addPixmap(app_pixmap(s))
    return icon


def tray_icon(active: bool) -> QIcon:
    """Menu bar icon: a hand, with a dot when the camera is running."""
    size = 44
    pm = QPixmap(size, size)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    font = QFont("Apple Color Emoji")
    font.setPixelSize(30)
    p.setFont(font)
    p.drawText(QRectF(0, 0, size, size), Qt.AlignmentFlag.AlignCenter, "\u270B")
    if active:
        p.setBrush(QColor("#2ECC71"))
        p.setPen(Qt.PenStyle.NoPen)
        p.drawEllipse(QRectF(size - 16, size - 16, 14, 14))
    p.end()
    pm.setDevicePixelRatio(2.0)
    return QIcon(pm)
