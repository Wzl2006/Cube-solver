from __future__ import annotations

from dataclasses import dataclass


SETTINGS_ORG = "cube-solver"
SETTINGS_APP = "cube-solver"


@dataclass(frozen=True)
class AppSettingsState:
    window_width: int = 1460
    window_height: int = 860
    speed_percent: int = 100
    solver_mode: str = "machine"
    playback_mode: str = "continuous"
    recent_state_file: str = ""
    recent_scramble_text: str = ""
    recent_export_state_file: str = ""
    recent_export_solution_file: str = ""
