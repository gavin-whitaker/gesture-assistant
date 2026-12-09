"""Single owner of the in-memory profile; every edit goes through here."""

from __future__ import annotations

from PySide6.QtCore import QObject, Signal

from src import config
from src.custom_gestures import SampleStore
from src.models import TorchMLPClassifier, resolve_model_name
from src.profile import Profile, default_profile, load_profile, save_profile


class ProfileController(QObject):
    """Loads/saves the profile and notifies views and the engine of changes."""

    changed = Signal(bool)  # argument: whether the model must be reloaded

    def __init__(self):
        super().__init__()
        self.profile: Profile = load_profile()
        self.samples = SampleStore()
        self._custom_cache: tuple[float, list[str]] = (-1.0, [])

    def save(self, reload_model: bool = False) -> None:
        save_profile(self.profile)
        self.changed.emit(reload_model)

    def reset_to_defaults(self) -> None:
        self.profile = default_profile()
        self.save(reload_model=True)

    def model_gestures(self) -> list[str]:
        """Gestures the currently selected model can output."""
        name = resolve_model_name(self.profile.settings.model)
        if name == "custom" and config.USER_MLP_PATH.exists():
            mtime = config.USER_MLP_PATH.stat().st_mtime
            if self._custom_cache[0] != mtime:
                names = TorchMLPClassifier.load(config.USER_MLP_PATH).class_names
                self._custom_cache = (mtime, names)
            return list(self._custom_cache[1])
        return list(config.CLASSES)

    def all_gestures(self) -> list[str]:
        """Model gestures plus recorded-but-untrained custom gestures."""
        gestures = self.model_gestures()
        return gestures + [g for g in self.samples.custom_gestures() if g not in gestures]

    def warnings(self) -> list[str]:
        return self.profile.validate(self.model_gestures())
