"""Entry point for the Gesture Assistant desktop app.

Run from source:  python -m app [--background]
"""

from __future__ import annotations

import logging
import sys
from logging.handlers import RotatingFileHandler

from PySide6.QtCore import QTimer
from PySide6.QtNetwork import QLocalServer, QLocalSocket
from PySide6.QtWidgets import QApplication

from src import config

INSTANCE_KEY = "com.gavinwhitaker.gestureassistant.instance"


def setup_logging() -> None:
    config.LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    handler = RotatingFileHandler(config.LOG_PATH, maxBytes=1_000_000, backupCount=2)
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    logging.basicConfig(level=logging.INFO, handlers=[handler, logging.StreamHandler()])


def notify_running_instance() -> bool:
    """If another copy is running, ask it to show its window and return True."""
    sock = QLocalSocket()
    sock.connectToServer(INSTANCE_KEY)
    if sock.waitForConnected(300):
        sock.write(b"show")
        sock.waitForBytesWritten(300)
        sock.disconnectFromServer()
        return True
    return False


def main() -> None:
    setup_logging()
    background = "--background" in sys.argv
    app = QApplication(sys.argv)
    app.setApplicationName("Gesture Assistant")
    app.setQuitOnLastWindowClosed(False)
    if notify_running_instance():
        return

    # Heavy imports (torch, MediaPipe) happen after the single-instance check.
    from app.controller import ProfileController
    from app.engine import EngineThread
    from app.icon import app_icon
    from app.main_window import MainWindow

    app.setWindowIcon(app_icon())
    controller = ProfileController()
    engine = EngineThread(controller.profile, controller.samples)
    window = MainWindow(controller, engine)

    QLocalServer.removeServer(INSTANCE_KEY)
    server = QLocalServer()
    server.listen(INSTANCE_KEY)
    server.newConnection.connect(lambda: (server.nextPendingConnection(), window.show_dashboard()))

    if background:
        engine.preview_enabled = False
    else:
        window.show_dashboard()
    if controller.profile.settings.start_on_launch:
        QTimer.singleShot(300, window.live.toggle)
    app.aboutToQuit.connect(lambda: engine.stop_engine(wait=True))
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
