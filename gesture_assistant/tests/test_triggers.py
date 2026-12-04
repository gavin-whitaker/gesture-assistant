"""Tests for the TriggerEngine (tap / hold / combo / hand filter / deferral)."""

from src.profile import Binding
from src.triggers import TriggerEngine

DT = 0.05


def b(id, gesture, trigger="tap", **kw):
    return Binding(id=id, gesture=gesture, macro=f"m_{id}", trigger=trigger, **kw)


def run(engine, timeline, start=0.0):
    """timeline: list of (gesture, hand, seconds). Returns [(binding_id, kind, t)]."""
    fired, t = [], start
    for gesture, hand, secs in timeline:
        for _ in range(round(secs / DT)):
            for ev in engine.update(gesture, hand, now=t):
                fired.append((ev.binding.id, ev.kind, round(t, 2)))
            t += DT
    return fired


def ids(fired):
    return [f[0] for f in fired]


def test_tap_fires_immediately_once_per_episode():
    eng = TriggerEngine([b("p", "palm")])
    fired = run(eng, [("palm", "right", 3.0), (None, None, 0.5), ("palm", "right", 1.0)])
    assert ids(fired) == ["p", "p"]
    assert fired[0][2] == 0.0


def test_repeat_tap_refires_each_cooldown():
    eng = TriggerEngine([b("up", "like", repeat=True)], cooldown_seconds=1.0)
    fired = run(eng, [("like", "left", 3.5)])
    assert [k for _, k, _ in fired] == ["tap", "repeat", "repeat", "repeat"]


def test_hand_filter():
    eng = TriggerEngine([b("L", "peace", hand="left"), b("R", "peace", hand="right"),
                         b("A", "fist", hand="any")])
    fired = run(eng, [("peace", "left", 0.5), (None, None, 0.2), ("peace", "right", 0.5),
                      (None, None, 0.2), ("fist", "left", 0.5)])
    assert ids(fired) == ["L", "R", "A"]


def test_hold_fires_after_duration_and_suppresses_tap():
    eng = TriggerEngine([b("tap", "ok"), b("hold", "ok", trigger="hold", seconds=1.0)])
    fired = run(eng, [("ok", "right", 1.5), (None, None, 0.5)])
    assert ids(fired) == ["hold"]
    assert 1.0 <= fired[0][2] <= 1.05


def test_deferred_tap_fires_on_release_when_hold_not_reached():
    eng = TriggerEngine([b("tap", "ok"), b("hold", "ok", trigger="hold", seconds=1.0)])
    fired = run(eng, [("ok", "right", 0.5), (None, None, 0.3)])
    assert ids(fired) == ["tap"]
    assert fired[0][2] == 0.5  # at release, not at onset


def test_combo_fires_and_cancels_first_tap():
    eng = TriggerEngine([b("fist_tap", "fist"), b("palm_tap", "palm"),
                         b("combo", "fist", trigger="combo", then="palm", within=1.0)])
    fired = run(eng, [("fist", "right", 0.5), (None, None, 0.3), ("palm", "right", 0.5),
                      (None, None, 2.0)])
    assert ids(fired) == ["combo"]


def test_combo_window_expiry_releases_deferred_tap():
    eng = TriggerEngine([b("fist_tap", "fist"),
                         b("combo", "fist", trigger="combo", then="palm", within=1.0)])
    fired = run(eng, [("fist", "right", 0.5), (None, None, 1.5)])
    assert ids(fired) == ["fist_tap"]
    assert 1.45 <= fired[0][2] <= 1.55  # release at 0.5 + 1.0 s window


def test_switching_to_other_gesture_flushes_pending_tap():
    eng = TriggerEngine([b("fist_tap", "fist"), b("peace_tap", "peace"),
                         b("combo", "fist", trigger="combo", then="palm", within=1.0)])
    fired = run(eng, [("fist", "right", 0.5), ("peace", "right", 0.5)])
    assert ids(fired) == ["fist_tap", "peace_tap"]


def test_combo_respects_hand_and_window():
    eng = TriggerEngine([b("combo", "fist", trigger="combo", then="palm", within=0.5, hand="left")])
    assert run(eng, [("fist", "right", 0.3), ("palm", "right", 0.3)]) == []
    eng.reset()
    assert run(eng, [("fist", "left", 0.3), (None, None, 1.0), ("palm", "left", 0.3)]) == []
    eng.reset()
    assert ids(run(eng, [("fist", "left", 0.3), ("palm", "left", 0.3)])) == ["combo"]


def test_multiple_holds_and_progress():
    eng = TriggerEngine([b("h1", "ok", trigger="hold", seconds=1.0),
                         b("h3", "ok", trigger="hold", seconds=3.0)])
    run(eng, [("ok", "right", 0.5)])
    prog, nxt = eng.hold_progress(now=0.5)
    assert nxt.id == "h1" and 0.4 < prog <= 0.5
    fired = run(eng, [("ok", "right", 3.0)], start=0.5)
    assert ids(fired) == ["h1", "h3"]


def test_disabled_bindings_ignored():
    eng = TriggerEngine([b("p", "palm", enabled=False)])
    assert run(eng, [("palm", "right", 1.0)]) == []
