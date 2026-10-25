"""OS automation layer mapping confirmed gestures to desktop actions.

Uses PyAutoGUI media/system keys. On macOS the app-switch shortcut is
Cmd+Tab and the OK gesture posts a Notification Center banner; elsewhere it
uses Alt+Tab and a console message.

macOS note: the terminal / IDE running this must be granted Accessibility
permission (System Settings > Privacy & Security > Accessibility) for key
events to be delivered.
"""

from __future__ import annotations

import platform
import subprocess
import time
from typing import Callable, Optional, Sequence

from src import config

IS_MAC = platform.system() == "Darwin"

# PyAutoGUI cannot send media keys on macOS ('playpause' maps to nothing and
# volume keys are sent as plain key codes, which the OS ignores), so on macOS
# we post NSSystemDefined media-key events (NX_KEYTYPE_* codes) directly.
MAC_MEDIA_KEYS = {"volumeup": 0, "volumedown": 1, "volumemute": 7,
                  "playpause": 16, "nexttrack": 17, "prevtrack": 18}


def post_mac_media_key(key: str) -> None:
    """Send a hardware-style media key press (down + up) on macOS."""
    import AppKit
    import Quartz

    key_type = MAC_MEDIA_KEYS[key]
    for down in (True, False):
        event = AppKit.NSEvent.otherEventWithType_location_modifierFlags_timestamp_windowNumber_context_subtype_data1_data2_(
            Quartz.NSSystemDefined, (0, 0), 0xA00 if down else 0xB00, 0, 0, 0, 8,
            (key_type << 16) | ((0xA if down else 0xB) << 8), -1,
        )
        Quartz.CGEventPost(Quartz.kCGHIDEventTap, event.CGEvent())


class DesktopActions:
    """Execute (or simulate, in dry-run mode) the action for a gesture."""

    def __init__(self, dry_run: bool = False,
                 custom_hotkey: Optional[Sequence[str]] = None,
                 logger: Callable[[str], None] = print):
        self.dry_run = dry_run
        self.custom_hotkey = list(custom_hotkey) if custom_hotkey else None
        self.log = logger
        self._pyautogui = None
        if not dry_run:
            import pyautogui

            pyautogui.FAILSAFE = True   # slam mouse to a corner to abort
            pyautogui.PAUSE = 0.0
            self._pyautogui = pyautogui

        self._handlers: dict[str, Callable[[], None]] = {
            "play_pause": lambda: self._press("playpause"),
            "mute": lambda: self._press("volumemute"),
            "volume_up": lambda: self._press("volumeup"),
            "volume_down": lambda: self._press("volumedown"),
            "app_switch": lambda: self._hotkey("command" if IS_MAC else "alt", "tab"),
            "custom_hotkey": self._custom,
            "quit": lambda: None,  # handled by the live app loop
        }

    def _press(self, key: str) -> None:
        if not self._pyautogui:
            return
        if IS_MAC and key in MAC_MEDIA_KEYS:
            post_mac_media_key(key)
        else:
            self._pyautogui.press(key)

    def _hotkey(self, *keys: str) -> None:
        if self._pyautogui:
            self._pyautogui.hotkey(*keys)

    def _custom(self) -> None:
        if self.custom_hotkey:
            self._hotkey(*self.custom_hotkey)
            return
        if self.dry_run:
            return
        message = "OK gesture detected"
        if IS_MAC:
            subprocess.Popen(
                ["osascript", "-e",
                 f'display notification "{message}" with title "Gesture Assistant"'],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
        else:
            self.log(f"[notification] {message}")

    def execute(self, gesture: str) -> Optional[str]:
        """Run the action mapped to ``gesture``; return its description."""
        action = config.ACTION_MAP.get(gesture)
        if action is None:
            return None
        description = config.ACTION_DESCRIPTIONS[action]
        prefix = "[dry-run] " if self.dry_run else ""
        self.log(f"{prefix}{time.strftime('%H:%M:%S')} {gesture} -> {description}")
        try:
            self._handlers[action]()
        except Exception as exc:  # never let an OS error kill the live loop
            self.log(f"[error] action '{action}' failed: {exc}")
        return description
