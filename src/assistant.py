"""Frame-by-frame assistant core shared by the CLI and the desktop app.

Pipeline per frame: recognizer -> temporal debouncer (+ handedness vote) ->
trigger engine -> macro runner.
"""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np

from src.debouncer import TemporalDebouncer
from src.macros import MacroRunner
from src.pipeline import FrameResult, GestureRecognizer
from src.profile import Binding, Profile
from src.triggers import TriggerEngine, TriggerEvent


@dataclass
class FrameState:
    result: FrameResult
    stable: Optional[str] = None
    hand: Optional[str] = None
    events: list[TriggerEvent] = field(default_factory=list)
    hold_progress: float = 0.0
    hold_binding: Optional[Binding] = None


class AssistantCore:
    """Owns the recognizer, debouncer, triggers and macro runner."""

    def __init__(self, profile: Profile, logger: Callable[[str], None] = print,
                 on_quit: Optional[Callable[[], None]] = None):
        self.log = logger
        self.on_quit = on_quit
        self.recognizer: Optional[GestureRecognizer] = None
        self.runner: Optional[MacroRunner] = None
        self.triggers_enabled = True
        self.profile = profile
        self.apply_profile(profile)

    @property
    def classes(self) -> list[str]:
        return self.recognizer.classes if self.recognizer else []

    def apply_profile(self, profile: Profile, reload_model: bool = False) -> None:
        """(Re)configure from a profile; reloads the model only if needed."""
        s = profile.settings
        self.profile = profile
        if (reload_model or self.recognizer is None
                or self.recognizer.model_name != self._resolved(s.model)):
            if self.recognizer:
                self.recognizer.close()
            self.recognizer = GestureRecognizer(s.model, s.min_confidence)
        self.recognizer.min_confidence = s.min_confidence
        self.debouncer = TemporalDebouncer(s.window_size, s.consistency_threshold,
                                           s.cooldown_seconds)
        self.hands: deque[Optional[str]] = deque(maxlen=s.window_size)
        self.triggers = TriggerEngine(profile.active_bindings(), s.cooldown_seconds)
        if self.runner is None:
            self.runner = MacroRunner(dry_run=s.dry_run, logger=self.log, on_quit=self.on_quit)
        self.runner.dry_run = s.dry_run

    @staticmethod
    def _resolved(model: str) -> str:
        from src.models import resolve_model_name

        return resolve_model_name(model)

    def process(self, frame_bgr: np.ndarray, now: Optional[float] = None) -> FrameState:
        result = self.recognizer.process(frame_bgr)
        self.debouncer.update(result.label, now=now)
        self.hands.append(result.handedness)
        stable = self.debouncer.stable_label
        votes = Counter(h for h in self.hands if h)
        hand = votes.most_common(1)[0][0] if votes else None

        state = FrameState(result, stable, hand)
        if not self.triggers_enabled:
            return state
        state.events = self.triggers.update(stable, hand, now)
        state.hold_progress, state.hold_binding = self.triggers.hold_progress(now)
        for event in state.events:
            macro = self.profile.macros.get(event.binding.macro)
            if macro is not None:
                self.runner.run(f"{event.binding.describe()} -> {macro.name}", macro.steps)
        return state

    def set_triggers_enabled(self, enabled: bool) -> None:
        self.triggers_enabled = enabled
        self.triggers.reset()

    def close(self) -> None:
        if self.recognizer:
            self.recognizer.close()
        if self.runner:
            self.runner.shutdown()
