from __future__ import annotations

from dataclasses import dataclass

from PySide6.QtWidgets import QListWidget, QListWidgetItem

from ..human.ir import HumanSolveResult
from ..human.ir import HumanSolveStage


@dataclass(frozen=True)
class HumanSolverDisplayItem:
    title: str
    summary_text: str
    description_zh: str
    goal_zh: str
    case_text: str
    recognition_hint: str
    recognition_basis: str
    terminology_hint: str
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
            summary_text=stage.display_detail,
            description_zh=stage.description_zh,
            goal_zh=stage.display_goal,
            case_text=stage.display_case_text,
            recognition_hint=stage.recognition_hint,
            recognition_basis=stage.display_recognition_basis,
            terminology_hint=stage.display_terminology_hint,
            unsupported_text=stage.display_unsupported_text,
        )
        for stage in stages
    ]


@dataclass(frozen=True)
class HumanStageBuildResult:
    items: list[HumanSolverDisplayItem]
    stage_ranges: list[HumanStagePlaybackRange]
    playback_ranges: list[HumanStagePlaybackRange]
    row_to_range_index: dict[int, int]


def populate_human_solution_list(step_list: QListWidget, result: HumanSolveResult) -> HumanStageBuildResult:
    items = build_human_display_items(result.stages)
    stage_ranges: list[HumanStagePlaybackRange] = []
    playback_ranges: list[HumanStagePlaybackRange] = []
    row_to_range_index: dict[int, int] = {}

    for stage_index, stage in enumerate(result.stages):
        header_row = step_list.count()
        item = QListWidgetItem(stage.display_title)
        item.setToolTip(stage.display_tooltip)
        step_list.addItem(item)
        stage_range = HumanStagePlaybackRange(
            stage_index=stage_index,
            title=stage.title,
            header_row=header_row,
            start_step=stage.start_step,
            end_step=stage.end_step,
            line_index=-1,
            is_stage_header=True,
        )
        stage_ranges.append(stage_range)
        playback_ranges.append(stage_range)
        row_to_range_index[header_row] = len(playback_ranges) - 1

        expand_line_ranges = stage.stage_key == "F2L" or len(stage.lines) > 1
        for line_index, line in enumerate(stage.display_lines):
            row = step_list.count()
            line_item = QListWidgetItem(f"  {line}")
            if line_index < len(stage.lines):
                line_item.setToolTip(stage.lines[line_index].source_text or stage.lines[line_index].display_text)
                if expand_line_ranges:
                    line_data = stage.lines[line_index]
                    playback_ranges.append(
                        HumanStagePlaybackRange(
                            stage_index=stage_index,
                            title=f"{stage.title} / {line_data.display_text}",
                            header_row=row,
                            start_step=line_data.start_step,
                            end_step=line_data.end_step,
                            line_index=line_index,
                            is_stage_header=False,
                        )
                    )
                    row_to_range_index[row] = len(playback_ranges) - 1
            step_list.addItem(line_item)

    if result.unsupported_tokens:
        blocked_item = QListWidgetItem(f"[动画未接入] {', '.join(result.unsupported_tokens)}")
        blocked_item.setToolTip("当前人类解法包含未接入的宽体或切片动作，动画将只播放可支持部分。")
        step_list.addItem(blocked_item)

    return HumanStageBuildResult(
        items=items,
        stage_ranges=stage_ranges,
        playback_ranges=playback_ranges,
        row_to_range_index=row_to_range_index,
    )
