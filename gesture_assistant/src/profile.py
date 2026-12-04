"""User profile: settings, macros and gesture bindings, stored as JSON.

The profile lives at ``config.PROFILE_PATH`` and is shared by the CLI
(``jarvis``) and the desktop app. A default profile reproducing the original
gesture mapping is created on first use.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Optional

from src import config

PROFILE_VERSION = 1
HANDS = ("any", "left", "right")
TRIGGERS = ("tap", "hold", "combo")


def new_id() -> str:
    return uuid.uuid4().hex[:8]


@dataclass
class Settings:
    camera: int = config.CAMERA_INDEX
    model: str = "auto"
    min_confidence: float = config.MIN_CONFIDENCE
    window_size: int = config.WINDOW_SIZE
    consistency_threshold: int = config.CONSISTENCY_THRESHOLD
    cooldown_seconds: float = config.COOLDOWN_SECONDS
    dry_run: bool = False
    start_on_launch: bool = True
    launch_at_login: bool = False


@dataclass
class Macro:
    id: str
    name: str
    steps: list[dict] = field(default_factory=list)


@dataclass
class Binding:
    """Maps a gesture trigger to a macro.

    trigger:
        ``tap``   fires once when the gesture is confirmed (``repeat`` re-fires
                  every ``cooldown_seconds`` while held).
        ``hold``  fires after holding the gesture for ``seconds``.
        ``combo`` fires when ``gesture`` is followed by ``then`` within
                  ``within`` seconds.
    """

    id: str
    gesture: str
    macro: str
    hand: str = "any"
    trigger: str = "tap"
    seconds: float = 1.0
    then: Optional[str] = None
    within: float = 1.5
    repeat: bool = False
    enabled: bool = True

    def describe(self, include_hand: bool = True) -> str:
        hand = "" if self.hand == "any" or not include_hand else f"{self.hand} "
        if self.trigger == "hold":
            return f"hold {hand}{self.gesture} {self.seconds:g}s"
        if self.trigger == "combo":
            return f"{hand}{self.gesture} then {self.then} (within {self.within:g}s)"
        return f"{hand}{self.gesture}{' (repeat)' if self.repeat else ''}"


@dataclass
class Profile:
    settings: Settings = field(default_factory=Settings)
    macros: dict[str, Macro] = field(default_factory=dict)
    bindings: list[Binding] = field(default_factory=list)
    version: int = PROFILE_VERSION

    # ------------------------------------------------------------------ io
    def to_dict(self) -> dict:
        return {
            "version": self.version,
            "settings": asdict(self.settings),
            "macros": {mid: asdict(m) for mid, m in self.macros.items()},
            "bindings": [asdict(b) for b in self.bindings],
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Profile":
        settings = _build(Settings, data.get("settings", {}))
        macros = {}
        for mid, m in data.get("macros", {}).items():
            m = dict(m, id=mid)
            macros[mid] = _build(Macro, m)
        bindings = [_build(Binding, dict(b, id=b.get("id") or new_id()))
                    for b in data.get("bindings", [])]
        return cls(settings=settings, macros=macros, bindings=bindings,
                   version=int(data.get("version", PROFILE_VERSION)))

    # ------------------------------------------------------------- helpers
    def add_macro(self, name: str, steps: list[dict], macro_id: Optional[str] = None) -> Macro:
        macro = Macro(macro_id or new_id(), name, steps)
        self.macros[macro.id] = macro
        return macro

    def add_binding(self, **kwargs) -> Binding:
        binding = Binding(id=kwargs.pop("id", None) or new_id(), **kwargs)
        self.bindings.append(binding)
        return binding

    def active_bindings(self) -> list[Binding]:
        return [b for b in self.bindings if b.enabled and b.macro in self.macros]

    def validate(self, known_gestures: Optional[list[str]] = None) -> list[str]:
        """Human-readable warnings about the bindings."""
        warnings = []
        seen: dict[tuple, str] = {}
        for b in self.bindings:
            if not b.enabled:
                continue
            label = b.describe()
            if b.macro not in self.macros:
                warnings.append(f"'{label}' points to a deleted macro.")
            if b.hand not in HANDS:
                warnings.append(f"'{label}' has an invalid hand '{b.hand}'.")
            if b.trigger not in TRIGGERS:
                warnings.append(f"'{label}' has an invalid trigger '{b.trigger}'.")
            if b.trigger == "combo" and not b.then:
                warnings.append(f"'{label}' is a combo without a second gesture.")
            if known_gestures is not None:
                for g in filter(None, (b.gesture, b.then if b.trigger == "combo" else None)):
                    if g not in known_gestures:
                        warnings.append(f"'{label}' uses '{g}', which the current model "
                                        "doesn't recognize.")
            key = (b.gesture, b.hand, b.trigger,
                   b.seconds if b.trigger == "hold" else None,
                   b.then if b.trigger == "combo" else None)
            if key in seen:
                warnings.append(f"'{label}' duplicates '{seen[key]}'.")
            seen[key] = label
            if b.hand == "any":
                for other in self.bindings:
                    if (other is not b and other.enabled and other.hand != "any"
                            and (other.gesture, other.trigger) == (b.gesture, b.trigger)
                            and other.trigger == "tap"):
                        warnings.append(f"'{label}' and '{other.describe()}' both fire "
                                        f"for the {other.hand} hand.")
        return list(dict.fromkeys(warnings))


def _build(cls, data: dict):
    """Instantiate a dataclass ignoring unknown keys."""
    names = {f.name for f in fields(cls)}
    return cls(**{k: v for k, v in data.items() if k in names})


def default_profile() -> Profile:
    """Profile reproducing the original mapping plus example macros."""
    p = Profile()
    m = {
        "play_pause": p.add_macro("Play / pause", [{"type": "media_key", "key": "playpause"}], "play_pause"),
        "mute": p.add_macro("Mute", [{"type": "media_key", "key": "volumemute"}], "mute"),
        "vol_up": p.add_macro("Volume up", [{"type": "media_key", "key": "volumeup"}], "vol_up"),
        "vol_down": p.add_macro("Volume down", [{"type": "media_key", "key": "volumedown"}], "vol_down"),
        "app_switch": p.add_macro("App switch (Cmd+Tab)", [{"type": "hotkey", "keys": ["command", "tab"]}], "app_switch"),
        "quit": p.add_macro("Close the camera", [{"type": "quit_assistant"}], "quit"),
    }
    p.add_macro("Next track", [{"type": "media_key", "key": "nexttrack"}], "next_track")
    p.add_macro("Previous track", [{"type": "media_key", "key": "prevtrack"}], "prev_track")
    p.add_macro("Open Cursor", [{"type": "open_app", "app": "Cursor"}], "open_cursor")
    p.add_macro("Open iTerm", [{"type": "open_app", "app": "iTerm"}], "open_iterm")
    p.add_macro("Tile window left", [{"type": "window", "position": "left_half"}], "tile_left")
    p.add_macro("Tile window right", [{"type": "window", "position": "right_half"}], "tile_right")
    p.add_macro("Maximize window", [{"type": "window", "position": "maximize"}], "maximize")
    p.add_macro("Mission Control", [{"type": "hotkey", "keys": ["ctrl", "up"]}], "mission_control")

    p.add_binding(gesture="palm", macro=m["play_pause"].id)
    p.add_binding(gesture="fist", macro=m["mute"].id)
    p.add_binding(gesture="like", macro=m["vol_up"].id, repeat=True)
    p.add_binding(gesture="dislike", macro=m["vol_down"].id, repeat=True)
    p.add_binding(gesture="peace", macro=m["app_switch"].id)
    p.add_binding(gesture="ok", macro=m["quit"].id, trigger="hold", seconds=1.0)
    return p


def load_profile(path: Path = config.PROFILE_PATH) -> Profile:
    """Load the profile, creating the default one if none exists."""
    if not path.exists():
        profile = default_profile()
        save_profile(profile, path)
        return profile
    with open(path) as f:
        return Profile.from_dict(json.load(f))


def save_profile(profile: Profile, path: Path = config.PROFILE_PATH) -> None:
    """Atomically write the profile as pretty JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w") as f:
        json.dump(profile.to_dict(), f, indent=2)
    tmp.replace(path)
