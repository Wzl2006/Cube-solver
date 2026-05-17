from __future__ import annotations

from dataclasses import dataclass

from ..human_ir import HumanSolveStage


@dataclass(frozen=True)
class HumanSolverDisplayItem:
    title: str
    detail: str
    description_zh: str
    goal_zh: str
    case_text: str
    recognition_hint: str
    unsupported_text: str


@dataclass(frozen=True)
class HumanStagePlaybackRange:
    stage_index: int
    title: str
    header_row: int
    start_step: int
    end_step: int
    line_index: int = -1
    is_stage_header: bool = True


def build_human_display_items(stages: tuple[HumanSolveStage, ...]) -> list[HumanSolverDisplayItem]:
    return [
        HumanSolverDisplayItem(
            title=stage.title,
            detail=stage.display_detail,
            description_zh=stage.description_zh,
            goal_zh=stage.display_goal,
            case_text=stage.display_case_text,
            recognition_hint=stage.recognition_hint,
            unsupported_text=stage.display_unsupported_text,
        )
        for stage in stages
    ]
