"""Entry point for the Gesture Assistant desktop app.

Run from source:  python -m app [--background]
"""

from __future__ import annotations

import logging
import os
import sys
from logging.handlers import RotatingFileHandler

from PySide6.QtCore import QTimer
from PySide6.QtNetwork import QLocalServer, QLocalSocket
from PySide6.QtWidgets import QApplication

from src import config

# An absolute socket path: a bare name would live in $TMPDIR, which differs between
# Finder-launched and terminal-launched processes, letting two copies fight over the camera.
INSTANCE_KEY = str(config.APP_SUPPORT_DIR / "instance.sock")


def setup_logging() -> None:
    config.LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    handler = RotatingFileHandler(config.LOG_PATH, maxBytes=1_000_000, backupCount=2)
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    logging.basicConfig(level=logging.INFO, handlers=[handler, logging.StreamHandler()])
    logging.getLogger("matplotlib").setLevel(logging.WARNING)


def persist_matplotlib_cache() -> None:
    """MediaPipe imports matplotlib; the frozen app otherwise rebuilds its font cache
    in a fresh temp dir on every launch."""
    cache = config.APP_SUPPORT_DIR / "matplotlib"
    cache.mkdir(parents=True, exist_ok=True)
    os.environ["MPLCONFIGDIR"] = str(cache)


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
    persist_matplotlib_cache()
    background = "--background" in sys.argv
    app = QApplication(sys.argv)
    app.setApplicationName("Gesture Assistant")
    app.setQuitOnLastWindowClosed(False)
    if notify_running_instance():
        return
    # Claim the socket before the slow imports below so a second launch during
    # startup finds this instance instead of starting its own.
    QLocalServer.removeServer(INSTANCE_KEY)
    server = QLocalServer()
    server.listen(INSTANCE_KEY)

    # Heavy imports (torch, MediaPipe) happen after the single-instance check.
    from app.controller import ProfileController
    from app.engine import EngineThread
    from app.icon import app_icon
    from app.main_window import MainWindow

    app.setWindowIcon(app_icon())
    controller = ProfileController()
    engine = EngineThread(controller.profile, controller.samples)
    window = MainWindow(controller, engine)
    engine_log = logging.getLogger("engine")
    engine.log_message.connect(engine_log.info)
    engine.error.connect(engine_log.error)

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
