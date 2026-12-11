"""Persistent user settings (INI file in the per-user data directory, so tests can isolate it)."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QByteArray, QSettings

from brainmri.core.device import DEVICE_PREFERENCES
from brainmri.core.model_specs import MODEL_KEYS, PRIMARY_KEY


class AppSettings:
    def __init__(self, data_dir: Path):
        self.path = data_dir / "settings.ini"
        self._s = QSettings(str(self.path), QSettings.Format.IniFormat)

    @property
    def device_preference(self) -> str:
        value = str(self._s.value("inference/device", "auto"))
        return value if value in DEVICE_PREFERENCES else "auto"

    @device_preference.setter
    def device_preference(self, value: str) -> None:
        if value not in DEVICE_PREFERENCES:
            raise ValueError(f"unknown device preference {value!r}")
        self._s.setValue("inference/device", value)
        self._s.sync()

    @property
    def main_model(self) -> str:
        """Model whose prediction is the result; the other one is the second opinion."""
        value = str(self._s.value("analysis/main_model", PRIMARY_KEY))
        return value if value in MODEL_KEYS else PRIMARY_KEY

    @main_model.setter
    def main_model(self, value: str) -> None:
        if value not in MODEL_KEYS:
            raise ValueError(f"unknown model {value!r}")
        self._s.setValue("analysis/main_model", value)
        self._s.sync()

    @property
    def window_geometry(self) -> QByteArray | None:
        value = self._s.value("window/geometry")
        return value if isinstance(value, QByteArray) and not value.isEmpty() else None

    @window_geometry.setter
    def window_geometry(self, value: QByteArray) -> None:
        self._s.setValue("window/geometry", value)
        self._s.sync()

    @property
    def last_directory(self) -> str:
        return str(self._s.value("paths/last_directory", ""))

    @last_directory.setter
    def last_directory(self, value: str) -> None:
        self._s.setValue("paths/last_directory", value)
