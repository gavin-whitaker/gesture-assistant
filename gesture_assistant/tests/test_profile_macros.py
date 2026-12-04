"""Tests for profile persistence/validation and macro steps."""

import pytest

from src import config
from src.macros import (
    STEP_TYPES,
    MacroRunner,
    default_step,
    describe_step,
    validate_step,
    window_rect,
)
from src.profile import Profile, default_profile, load_profile, save_profile


def test_default_profile_reproduces_original_mapping():
    p = default_profile()
    taps = {b.gesture: p.macros[b.macro].name for b in p.bindings if b.trigger == "tap"}
    assert set(taps) == {"palm", "fist", "like", "dislike", "peace"}
    exit_binding = next(b for b in p.bindings if b.gesture == "ok")
    assert exit_binding.trigger == "hold"
    assert p.macros[exit_binding.macro].steps == [{"type": "quit_assistant"}]
    assert p.validate(config.CLASSES) == []


def test_profile_roundtrip(tmp_path):
    p = default_profile()
    p.settings.cooldown_seconds = 2.5
    m = p.add_macro("Combo test", [{"type": "delay", "ms": 10}])
    p.add_binding(gesture="fist", trigger="combo", then="palm", macro=m.id, hand="left")
    path = tmp_path / "profile.json"
    save_profile(p, path)
    q = load_profile(path)
    assert q.to_dict() == p.to_dict()


def test_load_creates_default(tmp_path):
    path = tmp_path / "new" / "profile.json"
    p = load_profile(path)
    assert path.exists() and p.bindings


def test_from_dict_ignores_unknown_keys():
    p = Profile.from_dict({"settings": {"camera": 0, "bogus": 1},
                           "macros": {"x": {"name": "X", "steps": [], "extra": True}},
                           "bindings": [{"gesture": "palm", "macro": "x", "weird": 3}]})
    assert p.settings.camera == 0
    assert p.bindings[0].id and p.bindings[0].macro == "x"


def test_validate_flags_problems():
    p = Profile()
    m = p.add_macro("M", [])
    p.add_binding(gesture="palm", macro=m.id)
    p.add_binding(gesture="palm", macro=m.id)                  # duplicate
    p.add_binding(gesture="wave", macro=m.id)                  # unknown gesture
    p.add_binding(gesture="fist", macro="missing")             # deleted macro
    p.add_binding(gesture="fist", macro=m.id, trigger="combo")  # combo without 'then'
    warnings = " ".join(p.validate(config.CLASSES))
    for needle in ("duplicates", "wave", "deleted macro", "without a second"):
        assert needle in warnings


@pytest.mark.parametrize("stype", list(STEP_TYPES))
def test_default_steps_describe(stype):
    step = default_step(stype)
    assert describe_step(step)
    if stype not in ("type_text", "open_app", "applescript", "shell"):
        assert validate_step(step) == []


def test_validate_step_errors():
    assert validate_step({"type": "nope"})
    assert validate_step({"type": "hotkey", "keys": []})
    assert validate_step({"type": "window", "position": "sideways"})
    assert validate_step({"type": "delay", "ms": "abc"})
    assert validate_step({"type": "open_app", "app": " "})
    assert validate_step({"type": "open_app", "app": "Cursor"}) == []


def test_window_rect_math():
    visible = (0, 25, 1440, 875)
    assert window_rect("left_half", visible) == (0, 25, 720, 875)
    assert window_rect("bottom_right", visible) == (720, 462, 720, 438)
    assert window_rect("maximize", visible) == (0, 25, 1440, 875)


def test_runner_dry_run_logs_and_skips_invalid():
    logs = []
    runner = MacroRunner(dry_run=True, logger=logs.append)
    ok = runner.run("Test", [{"type": "media_key", "key": "playpause"},
                             {"type": "hotkey", "keys": []}], wait=True)
    runner.shutdown()
    assert ok
    assert any("Play / pause" in line for line in logs)
    assert any("skipped" in line for line in logs)


def test_runner_quit_step_calls_back_immediately():
    called = []
    runner = MacroRunner(dry_run=False, logger=lambda s: None, on_quit=lambda: called.append(1))
    runner.run("Quit", [{"type": "quit_assistant"}])
    runner.shutdown()
    assert called == [1]


def test_runner_executes_delay_step():
    runner = MacroRunner(dry_run=False, logger=lambda s: None)
    assert runner.run("Wait", [{"type": "delay", "ms": 5}], wait=True) is True
    runner.shutdown()
