"""Unit tests for the TemporalDebouncer."""

import pytest

from src.debouncer import HoldDetector, TemporalDebouncer


def feed(deb, labels, start=0.0, dt=0.033):
    """Feed labels at a fixed frame interval; return list of fired gestures."""
    fired = []
    t = start
    for label in labels:
        out = deb.update(label, now=t)
        if out:
            fired.append((out, round(t, 3)))
        t += dt
    return fired, t


def test_requires_consistency_threshold():
    deb = TemporalDebouncer(window_size=7, consistency_threshold=5, cooldown_seconds=1.0)
    fired, _ = feed(deb, ["palm"] * 4)
    assert fired == []
    fired, _ = feed(deb, ["palm"], start=1.0)
    assert [g for g, _ in fired] == ["palm"]


def test_noisy_frames_still_confirm_majority():
    deb = TemporalDebouncer(window_size=7, consistency_threshold=5, cooldown_seconds=0.0)
    fired, _ = feed(deb, ["fist", "palm", "fist", "fist", None, "fist", "fist"])
    assert [g for g, _ in fired] == ["fist"]


def test_flicker_never_fires():
    deb = TemporalDebouncer(window_size=7, consistency_threshold=5, cooldown_seconds=0.0)
    fired, _ = feed(deb, ["palm", "fist"] * 20)
    assert fired == []


def test_held_gesture_fires_once_until_released():
    deb = TemporalDebouncer(window_size=7, consistency_threshold=5, cooldown_seconds=0.5)
    fired, t = feed(deb, ["palm"] * 200)  # ~6.6 s of holding
    assert len(fired) == 1
    fired, t = feed(deb, [None] * 10, start=t)
    assert fired == []
    fired, _ = feed(deb, ["palm"] * 10, start=t)
    assert len(fired) == 1


def test_cooldown_blocks_fast_switches():
    deb = TemporalDebouncer(window_size=7, consistency_threshold=5, cooldown_seconds=1.0)
    fired, t = feed(deb, ["palm"] * 5)
    assert len(fired) == 1
    fired, t = feed(deb, ["fist"] * 7, start=t)  # within 1 s of the first trigger
    assert fired == []
    fired, _ = feed(deb, ["fist"] * 30, start=t)  # cooldown elapses while held
    assert [g for g, _ in fired] == ["fist"]


def test_repeat_labels_refire_every_cooldown():
    deb = TemporalDebouncer(window_size=7, consistency_threshold=5,
                            cooldown_seconds=1.0, repeat_labels={"like"})
    fired, _ = feed(deb, ["like"] * 100, dt=0.05)  # 5 seconds
    times = [t for _, t in fired]
    assert 4 <= len(fired) <= 5
    assert all(b - a >= 1.0 - 1e-9 for a, b in zip(times, times[1:]))


def test_reset_clears_state():
    deb = TemporalDebouncer(window_size=3, consistency_threshold=2, cooldown_seconds=10.0)
    feed(deb, ["ok"] * 3)
    deb.reset()
    assert deb.stable_label is None
    fired, _ = feed(deb, ["ok"] * 2, start=0.5)
    assert len(fired) == 1


def test_hold_detector_progress_and_reset():
    hold = HoldDetector(target="ok", hold_seconds=1.0)
    assert hold.update("ok", now=0.0) == 0.0
    assert hold.update("ok", now=0.5) == pytest.approx(0.5)
    assert hold.update(None, now=0.6) == 0.0  # released: timer resets
    hold.update("ok", now=1.0)
    assert hold.update("ok", now=1.9) < 1.0
    assert hold.update("ok", now=2.0) == 1.0


def test_hold_detector_ignores_other_gestures():
    hold = HoldDetector(target="ok", hold_seconds=1.0)
    for t in range(5):
        assert hold.update("palm", now=float(t)) == 0.0


def test_invalid_params():
    with pytest.raises(ValueError):
        TemporalDebouncer(window_size=3, consistency_threshold=5)
