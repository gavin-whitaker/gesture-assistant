"""Turn a stream of debounced gestures into binding activations.

The engine consumes, once per frame, the debounced ("stable") gesture and the
hand showing it. A continuous run of the same stable gesture is an
*episode*. Bindings fire as follows:

* ``tap``: when an episode starts. If the same gesture (for that hand) also
  has a ``hold`` binding or starts a ``combo``, the tap is deferred: it fires
  when the gesture is released, only if no hold fired, and (for combo
  starters) only once the combo window has passed without the second gesture.
  ``repeat`` taps re-fire every ``cooldown_seconds`` while held.
* ``hold``: once the episode has lasted ``seconds``.
* ``combo``: when an episode of ``then`` starts within ``within`` seconds
  after an episode of ``gesture`` ended (and that first episode was not
  consumed by a hold).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Iterable, Optional

from src.profile import Binding


@dataclass
class TriggerEvent:
    binding: Binding
    kind: str  # "tap", "repeat", "hold" or "combo"


@dataclass
class _Episode:
    gesture: str
    hand: Optional[str]
    start: float
    consumed: bool = False
    deferred: list[Binding] = field(default_factory=list)
    repeating: list[Binding] = field(default_factory=list)
    holds_fired: set[str] = field(default_factory=set)


@dataclass
class _Ended:
    gesture: str
    hand: Optional[str]
    end: float
    consumed: bool


def _hand_matches(binding: Binding, hand: Optional[str]) -> bool:
    return binding.hand == "any" or binding.hand == hand


class TriggerEngine:
    """Stateful matcher of gesture episodes against bindings."""

    def __init__(self, bindings: Iterable[Binding] = (), cooldown_seconds: float = 1.0):
        self.cooldown_seconds = cooldown_seconds
        self.bindings: list[Binding] = []
        self.set_bindings(bindings)
        self.reset()

    def set_bindings(self, bindings: Iterable[Binding]) -> None:
        self.bindings = [b for b in bindings if b.enabled]

    def reset(self) -> None:
        self.current: Optional[_Episode] = None
        self.last_ended: Optional[_Ended] = None
        self.pending: list[Binding] = []
        self.pending_deadline = 0.0
        self.last_fire: dict[str, float] = {}

    # ----------------------------------------------------------- matching
    def _select(self, trigger: str, gesture: str, hand: Optional[str]) -> list[Binding]:
        return [b for b in self.bindings
                if b.trigger == trigger and b.gesture == gesture and _hand_matches(b, hand)]

    def _fire(self, binding: Binding, kind: str, now: float) -> TriggerEvent:
        self.last_fire[binding.id] = now
        return TriggerEvent(binding, kind)

    def _cooled_down(self, binding: Binding, now: float) -> bool:
        return now - self.last_fire.get(binding.id, float("-inf")) >= self.cooldown_seconds

    # -------------------------------------------------------------- update
    def update(self, gesture: Optional[str], hand: Optional[str],
               now: Optional[float] = None) -> list[TriggerEvent]:
        """Advance one frame; return the bindings that fire now."""
        now = time.monotonic() if now is None else now
        events: list[TriggerEvent] = []
        if self.current is not None and gesture != self.current.gesture:
            events += self._end_episode(now)
        if self.pending and now >= self.pending_deadline:
            events += self._flush_pending(now)
        if gesture is not None and self.current is None:
            events += self._start_episode(gesture, hand, now)
        elif self.current is not None:
            events += self._continue_episode(now)
        return events

    def _flush_pending(self, now: float) -> list[TriggerEvent]:
        events = [self._fire(b, "tap", now) for b in self.pending]
        self.pending = []
        return events

    def _start_episode(self, gesture: str, hand: Optional[str], now: float) -> list[TriggerEvent]:
        ep = _Episode(gesture, hand, now)
        self.current = ep
        events: list[TriggerEvent] = []

        prev = self.last_ended
        if prev is not None and not prev.consumed:
            combos = [b for b in self._select("combo", prev.gesture, prev.hand)
                      if b.then == gesture and now - prev.end <= b.within]
            if combos:
                self.pending = []
                ep.consumed = True
                self.last_ended = None
                return [self._fire(b, "combo", now) for b in combos]

        if self.pending:  # moved on to a different gesture: the earlier tap stands
            events += self._flush_pending(now)

        taps = [b for b in self._select("tap", gesture, hand) if self._cooled_down(b, now)]
        deferrable = (self._select("hold", gesture, hand)
                      or self._select("combo", gesture, hand))
        if deferrable:
            ep.deferred = taps
        else:
            events += [self._fire(b, "tap", now) for b in taps]
            ep.repeating = [b for b in taps if b.repeat]
        return events

    def _continue_episode(self, now: float) -> list[TriggerEvent]:
        ep = self.current
        events: list[TriggerEvent] = []
        for b in self._select("hold", ep.gesture, ep.hand):
            if b.id not in ep.holds_fired and now - ep.start >= b.seconds:
                ep.holds_fired.add(b.id)
                ep.consumed = True
                ep.deferred = []
                events.append(self._fire(b, "hold", now))
        for b in ep.repeating:
            if self._cooled_down(b, now):
                events.append(self._fire(b, "repeat", now))
        return events

    def _end_episode(self, now: float) -> list[TriggerEvent]:
        ep = self.current
        self.current = None
        events: list[TriggerEvent] = []
        if not ep.consumed and ep.deferred:
            combos = self._select("combo", ep.gesture, ep.hand)
            if combos:
                self.pending = ep.deferred
                self.pending_deadline = now + max(b.within for b in combos)
            else:
                events += [self._fire(b, "tap", now) for b in ep.deferred]
        self.last_ended = _Ended(ep.gesture, ep.hand, now, ep.consumed)
        return events

    # ----------------------------------------------------------------- UI
    def hold_progress(self, now: Optional[float] = None) -> tuple[float, Optional[Binding]]:
        """Progress toward the next unfired hold binding of the current episode."""
        now = time.monotonic() if now is None else now
        ep = self.current
        if ep is None:
            return 0.0, None
        best, best_b = 0.0, None
        for b in self._select("hold", ep.gesture, ep.hand):
            if b.id in ep.holds_fired:
                continue
            prog = min(1.0, (now - ep.start) / b.seconds) if b.seconds > 0 else 1.0
            if best_b is None or b.seconds < best_b.seconds:
                best, best_b = prog, b
        return best, best_b
