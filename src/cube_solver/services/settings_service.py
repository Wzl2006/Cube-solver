from __future__ import annotations

from PySide6.QtCore import QSettings

from ..settings import AppSettingsState


def load_app_settings(settings: QSettings) -> AppSettingsState:
    return AppSettingsState(
        window_width=int(settings.value("window/width", AppSettingsState.window_width)),
        window_height=int(settings.value("window/height", AppSettingsState.window_height)),
        speed_percent=int(settings.value("playback/speed_percent", AppSettingsState.speed_percent)),
        solver_mode=str(settings.value("solver/mode", AppSettingsState.solver_mode)),
        continuous=str(settings.value("playback/continuous", "true")).lower() != "false",
    )


def save_app_settings(settings: QSettings, state: AppSettingsState) -> None:
    settings.setValue("window/width", state.window_width)
    settings.setValue("window/height", state.window_height)
    settings.setValue("playback/speed_percent", state.speed_percent)
    settings.setValue("solver/mode", state.solver_mode)
    settings.setValue("playback/continuous", state.continuous)
