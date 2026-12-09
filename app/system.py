"""macOS integration: permissions, launch at login, Finder helpers."""

from __future__ import annotations

import ctypes
import plistlib
import subprocess
import sys
from pathlib import Path

from src import config

LAUNCH_AGENT_LABEL = "com.gavinwhitaker.gestureassistant"
LAUNCH_AGENT_PATH = Path.home() / "Library" / "LaunchAgents" / f"{LAUNCH_AGENT_LABEL}.plist"

SETTINGS_URLS = {
    "accessibility": "x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility",
    "camera": "x-apple.systempreferences:com.apple.preference.security?Privacy_Camera",
    "automation": "x-apple.systempreferences:com.apple.preference.security?Privacy_Automation",
}


def is_frozen() -> bool:
    return bool(getattr(sys, "frozen", False))


def app_bundle_path() -> Path | None:
    """Path of the running .app bundle, if packaged."""
    if not is_frozen():
        return None
    exe = Path(sys.executable).resolve()  # .../X.app/Contents/MacOS/X
    return exe.parents[2] if exe.parents[2].suffix == ".app" else None


def accessibility_trusted() -> bool:
    """Whether this process may send key events / control other apps."""
    try:
        lib = ctypes.cdll.LoadLibrary(
            "/System/Library/Frameworks/ApplicationServices.framework/ApplicationServices")
        lib.AXIsProcessTrusted.restype = ctypes.c_bool
        return bool(lib.AXIsProcessTrusted())
    except OSError:
        return False


def open_settings_pane(name: str) -> None:
    subprocess.Popen(["open", SETTINGS_URLS[name]])


def reveal_in_finder(path: Path) -> None:
    if path.is_file():
        subprocess.Popen(["open", "-R", str(path)])
    else:
        path.mkdir(parents=True, exist_ok=True)
        subprocess.Popen(["open", str(path)])


def launch_at_login_enabled() -> bool:
    return LAUNCH_AGENT_PATH.exists()


def set_launch_at_login(enabled: bool) -> None:
    """Install or remove a LaunchAgent that starts the app in the background."""
    if not enabled:
        LAUNCH_AGENT_PATH.unlink(missing_ok=True)
        return
    bundle = app_bundle_path()
    if bundle is not None:
        args = ["/usr/bin/open", "-a", str(bundle), "--args", "--background"]
        workdir = str(Path.home())
    else:
        args = [sys.executable, "-m", "app", "--background"]
        workdir = str(config.PROJECT_ROOT)
    LAUNCH_AGENT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(LAUNCH_AGENT_PATH, "wb") as f:
        plistlib.dump({"Label": LAUNCH_AGENT_LABEL, "ProgramArguments": args,
                       "WorkingDirectory": workdir, "RunAtLoad": True}, f)


def list_applications() -> list[str]:
    """Names of installed apps for the app picker."""
    names = set()
    for root in (Path("/Applications"), Path("/System/Applications"),
                 Path("/System/Applications/Utilities"), Path.home() / "Applications"):
        if root.exists():
            names.update(p.stem for p in root.glob("*.app"))
    return sorted(names, key=str.lower)
