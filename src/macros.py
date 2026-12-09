"""Macro steps and their executor.

A macro is an ordered list of step dicts, e.g.
``[{"type": "open_app", "app": "Cursor"}, {"type": "window", "position": "left_half"}]``.
``STEP_TYPES`` describes every step type and its fields so the dashboard can
build editing forms automatically.

macOS notes: key events, window moves and AppleScript to other apps need the
Accessibility (and, for AppleScript, Automation) permission.
"""

from __future__ import annotations

import logging
import platform
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Callable, Optional

log = logging.getLogger(__name__)
IS_MAC = platform.system() == "Darwin"

# PyAutoGUI cannot send media keys on macOS ('playpause' maps to nothing and
# volume keys are sent as plain key codes, which the OS ignores), so on macOS
# we post NSSystemDefined media-key events (NX_KEYTYPE_* codes) directly.
MAC_MEDIA_KEYS = {"volumeup": 0, "volumedown": 1, "brightnessup": 2, "brightnessdown": 3,
                  "volumemute": 7, "playpause": 16, "nexttrack": 17, "prevtrack": 18}
MEDIA_KEY_LABELS = {"playpause": "Play / pause", "nexttrack": "Next track",
                    "prevtrack": "Previous track", "volumeup": "Volume up",
                    "volumedown": "Volume down", "volumemute": "Mute",
                    "brightnessup": "Brightness up", "brightnessdown": "Brightness down"}

# Fractions of the visible screen: (left, top, width, height).
WINDOW_POSITIONS: dict[str, tuple[float, float, float, float]] = {
    "left_half": (0, 0, 0.5, 1), "right_half": (0.5, 0, 0.5, 1),
    "top_half": (0, 0, 1, 0.5), "bottom_half": (0, 0.5, 1, 0.5),
    "top_left": (0, 0, 0.5, 0.5), "top_right": (0.5, 0, 0.5, 0.5),
    "bottom_left": (0, 0.5, 0.5, 0.5), "bottom_right": (0.5, 0.5, 0.5, 0.5),
    "left_third": (0, 0, 1 / 3, 1), "center_third": (1 / 3, 0, 1 / 3, 1),
    "right_third": (2 / 3, 0, 1 / 3, 1),
    "maximize": (0, 0, 1, 1), "center": (0.15, 0.1, 0.7, 0.8),
}


@dataclass(frozen=True)
class StepField:
    name: str
    label: str
    kind: str                      # str, text, int, float, choice, keys, app
    default: Any = ""
    choices: tuple = ()


@dataclass(frozen=True)
class StepType:
    label: str
    fields: tuple[StepField, ...] = ()


STEP_TYPES: dict[str, StepType] = {
    "hotkey": StepType("Keyboard shortcut", (StepField("keys", "Shortcut", "keys", ["command", "tab"]),)),
    "press_key": StepType("Press key", (StepField("key", "Key", "str", "enter"),
                                        StepField("presses", "Times", "int", 1))),
    "type_text": StepType("Type text", (StepField("text", "Text", "text", ""),)),
    "media_key": StepType("Media / system key", (StepField("key", "Key", "choice", "playpause",
                                                            tuple(MEDIA_KEY_LABELS)),)),
    "open_app": StepType("Open app", (StepField("app", "Application", "app", ""),)),
    "open_url": StepType("Open URL / file", (StepField("url", "URL or path", "str", "https://"),)),
    "window": StepType("Move / resize window", (StepField("position", "Position", "choice", "left_half",
                                                           tuple(WINDOW_POSITIONS)),)),
    "applescript": StepType("AppleScript", (StepField("script", "Script", "text", ""),)),
    "shell": StepType("Shell command", (StepField("command", "Command", "text", ""),)),
    "notification": StepType("Notification", (StepField("title", "Title", "str", "Gesture Assistant"),
                                              StepField("message", "Message", "str", ""))),
    "delay": StepType("Wait", (StepField("ms", "Milliseconds", "int", 300),)),
    "quit_assistant": StepType("Close the camera"),
}


def default_step(step_type: str) -> dict:
    spec = STEP_TYPES[step_type]
    return {"type": step_type, **{f.name: (list(f.default) if isinstance(f.default, list)
                                           else f.default) for f in spec.fields}}


def validate_step(step: dict) -> list[str]:
    """Return problems with a step (empty list if valid)."""
    stype = step.get("type")
    if stype not in STEP_TYPES:
        return [f"Unknown step type '{stype}'."]
    errors = []
    for f in STEP_TYPES[stype].fields:
        value = step.get(f.name)
        if f.kind in ("str", "text", "app") and not str(value or "").strip() and f.name != "message":
            errors.append(f"{STEP_TYPES[stype].label}: '{f.label}' is empty.")
        elif f.kind == "keys" and (not isinstance(value, list) or not value):
            errors.append(f"{STEP_TYPES[stype].label}: no keys set.")
        elif f.kind == "choice" and value not in f.choices:
            errors.append(f"{STEP_TYPES[stype].label}: invalid choice '{value}'.")
        elif f.kind in ("int", "float"):
            try:
                if float(value) < 0:
                    errors.append(f"{STEP_TYPES[stype].label}: '{f.label}' must be >= 0.")
            except (TypeError, ValueError):
                errors.append(f"{STEP_TYPES[stype].label}: '{f.label}' must be a number.")
    return errors


def describe_step(step: dict) -> str:
    stype = step.get("type", "?")
    spec = STEP_TYPES.get(stype)
    if spec is None:
        return f"Unknown step ({stype})"
    if stype == "hotkey":
        return f"Shortcut: {'+'.join(step.get('keys', []))}"
    if stype == "media_key":
        return MEDIA_KEY_LABELS.get(step.get("key"), step.get("key", ""))
    if stype == "window":
        return f"Window: {str(step.get('position', '')).replace('_', ' ')}"
    if stype == "delay":
        return f"Wait {step.get('ms')} ms"
    if not spec.fields:
        return spec.label
    detail = str(step.get(spec.fields[0].name, "")).strip().splitlines()
    first = detail[0] if detail else ""
    return f"{spec.label}: {first[:40]}{'...' if len(first) > 40 else ''}"


def window_rect(position: str, visible: tuple[float, float, float, float]) -> tuple[int, int, int, int]:
    """Target (x, y, width, height) in top-left-origin screen points."""
    vx, vy, vw, vh = visible
    fx, fy, fw, fh = WINDOW_POSITIONS[position]
    return (round(vx + fx * vw), round(vy + fy * vh), round(fw * vw), round(fh * vh))


def _visible_screen_frame() -> tuple[float, float, float, float]:
    """Main screen's usable area (minus menu bar and Dock), top-left origin."""
    import AppKit

    screen = AppKit.NSScreen.mainScreen()
    full, vis = screen.frame(), screen.visibleFrame()
    top = full.size.height - (vis.origin.y + vis.size.height)
    return (vis.origin.x, top, vis.size.width, vis.size.height)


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


def _osascript(script: str, timeout: float = 10.0) -> None:
    result = subprocess.run(["osascript", "-e", script], capture_output=True,
                            text=True, timeout=timeout)
    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip() or "AppleScript failed")


def _as_string(text: str) -> str:
    return '"' + str(text).replace("\\", "\\\\").replace('"', '\\"') + '"'


class StepExecutor:
    """Executes individual steps against the OS."""

    def __init__(self, on_quit: Optional[Callable[[], None]] = None):
        self.on_quit = on_quit
        self._pyautogui = None

    @property
    def pyautogui(self):
        if self._pyautogui is None:
            import pyautogui

            pyautogui.FAILSAFE = True
            pyautogui.PAUSE = 0.02
            self._pyautogui = pyautogui
        return self._pyautogui

    def run(self, step: dict) -> None:
        handler = getattr(self, f"_do_{step['type']}", None)
        if handler is None:
            raise ValueError(f"Unknown step type '{step['type']}'")
        handler(step)

    def _do_hotkey(self, step):
        self.pyautogui.hotkey(*step["keys"])

    def _do_press_key(self, step):
        self.pyautogui.press(step["key"], presses=int(step.get("presses", 1)))

    def _do_type_text(self, step):
        self.pyautogui.write(step["text"], interval=0.01)

    def _do_media_key(self, step):
        if IS_MAC:
            post_mac_media_key(step["key"])
        else:
            self.pyautogui.press(step["key"])

    def _do_open_app(self, step):
        app = step["app"]
        subprocess.run(["open", app] if app.startswith("/") else ["open", "-a", app],
                       check=True, capture_output=True, timeout=10)

    def _do_open_url(self, step):
        subprocess.run(["open", step["url"]], check=True, capture_output=True, timeout=10)

    def _do_window(self, step):
        x, y, w, h = window_rect(step["position"], _visible_screen_frame())
        _osascript(
            'tell application "System Events"\n'
            '  set p to first application process whose frontmost is true\n'
            '  tell front window of p\n'
            f'    set position to {{{x}, {y}}}\n'
            f'    set size to {{{w}, {h}}}\n'
            '  end tell\n'
            'end tell'
        )

    def _do_applescript(self, step):
        _osascript(step["script"], timeout=30)

    def _do_shell(self, step):
        subprocess.run(step["command"], shell=True, timeout=60, capture_output=True)

    def _do_notification(self, step):
        _osascript(f"display notification {_as_string(step.get('message', ''))} "
                   f"with title {_as_string(step.get('title', 'Gesture Assistant'))}")

    def _do_delay(self, step):
        time.sleep(float(step.get("ms", 0)) / 1000.0)

    def _do_quit_assistant(self, step):
        if self.on_quit:
            self.on_quit()


class MacroRunner:
    """Runs macros one at a time on a background thread."""

    def __init__(self, dry_run: bool = False,
                 logger: Callable[[str], None] = log.info,
                 on_quit: Optional[Callable[[], None]] = None):
        self.dry_run = dry_run
        self.log = logger
        self.executor = StepExecutor(on_quit=on_quit)
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="macro")
        self._lock = threading.Lock()

    def run(self, name: str, steps: list[dict], wait: bool = False):
        """Queue a macro; quit steps run immediately so closing is never delayed."""
        if any(s.get("type") == "quit_assistant" for s in steps) and not self.dry_run:
            self.log(f"{name}")
            self.executor.run({"type": "quit_assistant"})
            return None
        future = self._pool.submit(self._run, name, steps)
        return future.result() if wait else future

    def _run(self, name: str, steps: list[dict]) -> bool:
        prefix = "[dry run] " if self.dry_run else ""
        self.log(f"{prefix}{name}")
        for step in steps:
            problems = validate_step(step)
            if problems:
                self.log(f"  skipped: {problems[0]}")
                continue
            if self.dry_run:
                self.log(f"  - {describe_step(step)}")
                continue
            try:
                self.executor.run(step)
            except Exception as exc:  # never let a failing step kill the app
                self.log(f"  failed '{describe_step(step)}': {exc}")
                return False
        return True

    def shutdown(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)
