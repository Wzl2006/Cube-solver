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
    continuous: bool = True
