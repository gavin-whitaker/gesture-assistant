"""Main dashboard window and menu bar icon."""

from __future__ import annotations

from PySide6.QtGui import QAction
from PySide6.QtWidgets import QMainWindow, QMenu, QSystemTrayIcon, QTabWidget

from app.controller import ProfileController
from app.engine import EngineThread
from app.icon import app_icon, tray_icon
from app.views.bindings import BindingsView
from app.views.gestures import GesturesView
from app.views.live import LiveView
from app.views.macros_view import MacrosView
from app.views.settings import SettingsView


class MainWindow(QMainWindow):
    def __init__(self, controller: ProfileController, engine: EngineThread):
        super().__init__()
        self.controller = controller
        self.engine = engine
        self.quitting = False
        self.setWindowTitle("Gesture Assistant")
        self.setWindowIcon(app_icon())
        self.resize(1100, 760)

        self.live = LiveView(controller, engine)
        tabs = QTabWidget()
        tabs.addTab(self.live, "Live")
        tabs.addTab(BindingsView(controller), "Bindings")
        tabs.addTab(MacrosView(controller, log=self.live.append_log), "Macros")
        tabs.addTab(GesturesView(controller, engine), "Gestures")
        tabs.addTab(SettingsView(controller), "Settings")
        self.setCentralWidget(tabs)

        self._build_tray()
        controller.changed.connect(self._profile_changed)
        engine.running_changed.connect(self._running_changed)

    # ------------------------------------------------------------ menu bar
    def _build_tray(self) -> None:
        self.tray = QSystemTrayIcon(tray_icon(False), self)
        self.tray.setToolTip("Gesture Assistant")
        menu = QMenu()
        self.status_action = QAction("Camera off", menu)
        self.status_action.setEnabled(False)
        self.toggle_action = QAction("Start assistant", menu)
        self.toggle_action.triggered.connect(self.live.toggle)
        show = QAction("Open dashboard", menu)
        show.triggered.connect(self.show_dashboard)
        quit_action = QAction("Quit Gesture Assistant", menu)
        quit_action.triggered.connect(self.quit_app)
        for a in (self.status_action, self.toggle_action, show):
            menu.addAction(a)
        menu.addSeparator()
        menu.addAction(quit_action)
        self.tray.setContextMenu(menu)
        self.tray_menu = menu
        self.tray.show()

    def _running_changed(self, running: bool) -> None:
        self.tray.setIcon(tray_icon(running))
        self.status_action.setText("Camera on" if running else "Camera off")
        self.toggle_action.setText("Stop assistant" if running else "Start assistant")

    def _profile_changed(self, reload_model: bool) -> None:
        self.engine.update_profile(self.controller.profile, reload_model)

    # -------------------------------------------------------------- window
    def show_dashboard(self) -> None:
        self.engine.preview_enabled = True
        self.showNormal()
        self.raise_()
        self.activateWindow()

    def closeEvent(self, event) -> None:
        """Closing the window keeps the assistant running in the menu bar."""
        if self.quitting:
            event.accept()
            return
        event.ignore()
        self.hide()
        self.engine.preview_enabled = False

    def quit_app(self) -> None:
        from PySide6.QtWidgets import QApplication

        self.quitting = True
        self.engine.stop_engine(wait=True)
        self.tray.hide()
        QApplication.quit()
