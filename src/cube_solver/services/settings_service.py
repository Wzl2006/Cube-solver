from __future__ import annotations

from PySide6.QtCore import QSettings

from ..settings import AppSettingsState


def load_app_settings(settings: QSettings) -> AppSettingsState:
    legacy_continuous = str(settings.value("playback/continuous", "true")).lower() != "false"
    return AppSettingsState(
        window_width=int(settings.value("window/width", AppSettingsState.window_width)),
        window_height=int(settings.value("window/height", AppSettingsState.window_height)),
        speed_percent=int(settings.value("playback/speed_percent", AppSettingsState.speed_percent)),
        solver_mode=str(settings.value("solver/mode", AppSettingsState.solver_mode)),
        playback_mode=str(
            settings.value(
                "playback/mode",
                "continuous" if legacy_continuous else "step",
            )
        ),
        recent_state_file=str(settings.value("recent/state_file", AppSettingsState.recent_state_file)),
        recent_scramble_text=str(settings.value("recent/scramble_text", AppSettingsState.recent_scramble_text)),
        recent_export_state_file=str(
            settings.value("recent/export_state_file", AppSettingsState.recent_export_state_file)
        ),
        recent_export_solution_file=str(
            settings.value("recent/export_solution_file", AppSettingsState.recent_export_solution_file)
        ),
    )


def save_app_settings(settings: QSettings, state: AppSettingsState) -> None:
    settings.setValue("window/width", state.window_width)
    settings.setValue("window/height", state.window_height)
    settings.setValue("playback/speed_percent", state.speed_percent)
    settings.setValue("solver/mode", state.solver_mode)
    settings.setValue("playback/mode", state.playback_mode)
    settings.setValue("recent/state_file", state.recent_state_file)
    settings.setValue("recent/scramble_text", state.recent_scramble_text)
    settings.setValue("recent/export_state_file", state.recent_export_state_file)
    settings.setValue("recent/export_solution_file", state.recent_export_solution_file)
