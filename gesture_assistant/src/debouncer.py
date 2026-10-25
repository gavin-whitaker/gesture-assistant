"""Temporal filtering / debouncing of per-frame gesture predictions.

A gesture is *confirmed* when at least ``consistency_threshold`` of the last
``window_size`` frames agree on it. A confirmed gesture *fires* (triggers an
action) only if:

* the cooldown since the previous trigger has elapsed, and
* the debouncer is armed for it: after firing, the same gesture will not fire
  again until it stops being confirmed (gesture changed or hand removed).
  Gestures listed in ``repeat_labels`` (e.g. volume up/down) instead re-fire
  every cooldown period while held.
"""

from __future__ import annotations

import time
from collections import Counter, deque
from typing import Iterable, Optional

from src import config


class TemporalDebouncer:
    """Sliding-window majority filter with cooldown and re-arm logic."""

    def __init__(
        self,
        window_size: int = config.WINDOW_SIZE,
        consistency_threshold: int = config.CONSISTENCY_THRESHOLD,
        cooldown_seconds: float = config.COOLDOWN_SECONDS,
        repeat_labels: Optional[Iterable[str]] = None,
    ):
        if not 1 <= consistency_threshold <= window_size:
            raise ValueError("Need 1 <= consistency_threshold <= window_size")
        self.window_size = window_size
        self.consistency_threshold = consistency_threshold
        self.cooldown_seconds = cooldown_seconds
        self.repeat_labels = set(repeat_labels or [])
        self.buffer: deque[Optional[str]] = deque(maxlen=window_size)
        self.last_fired: Optional[str] = None
        self.last_fire_time: float = float("-inf")

    def reset(self) -> None:
        """Clear history and re-arm all gestures."""
        self.buffer.clear()
        self.last_fired = None
        self.last_fire_time = float("-inf")

    @property
    def stable_label(self) -> Optional[str]:
        """The currently confirmed gesture, or None if no consensus."""
        counts = Counter(label for label in self.buffer if label is not None)
        if not counts:
            return None
        label, count = counts.most_common(1)[0]
        return label if count >= self.consistency_threshold else None

    def cooldown_remaining(self, now: Optional[float] = None) -> float:
        now = time.monotonic() if now is None else now
        return max(0.0, self.cooldown_seconds - (now - self.last_fire_time))

    def update(self, label: Optional[str], now: Optional[float] = None) -> Optional[str]:
        """Add one frame's prediction; return a gesture if it should fire.

        Args:
            label: Predicted gesture for this frame, or None for no hand /
                low-confidence frames.
            now: Optional timestamp in seconds (defaults to monotonic clock),
                injectable for testing.
        """
        now = time.monotonic() if now is None else now
        self.buffer.append(label)
        stable = self.stable_label

        if stable != self.last_fired:
            self.last_fired = None  # re-arm once the fired gesture is released
        if stable is None:
            return None
        if self.cooldown_remaining(now) > 0:
            return None
        if self.last_fired == stable and stable not in self.repeat_labels:
            return None

        self.last_fired = stable
        self.last_fire_time = now
        return stable


class HoldDetector:
    """Tracks how long a target gesture has been continuously confirmed."""

    def __init__(self, target: str = config.EXIT_GESTURE,
                 hold_seconds: float = config.EXIT_HOLD_SECONDS):
        self.target = target
        self.hold_seconds = hold_seconds
        self.start: Optional[float] = None

    def update(self, stable_label: Optional[str], now: Optional[float] = None) -> float:
        """Feed the debounced label; return hold progress in [0, 1]."""
        now = time.monotonic() if now is None else now
        if stable_label != self.target:
            self.start = None
            return 0.0
        if self.start is None:
            self.start = now
        if self.hold_seconds <= 0:
            return 1.0
        return min(1.0, (now - self.start) / self.hold_seconds)
