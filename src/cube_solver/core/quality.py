from __future__ import annotations

from dataclasses import dataclass

from .domain import SolutionStep
from ..human.ir import HumanSolveStage


@dataclass(frozen=True)
class SolveQualityMetrics:
    total_steps: int
    htm: int
    qtm: int
    summary_zh: str
    stage_breakdown_zh: str


def _qtm_for_notation(notation: str) -> int:
    return 2 if notation.endswith("2") else 1


def evaluate_machine_solution(steps: list[SolutionStep]) -> SolveQualityMetrics:
    total_steps = len(steps)
    qtm = sum(_qtm_for_notation(step.notation) for step in steps)
    summary = "机器求解完成。" if steps else "当前已解，无机器求解动作。"
    breakdown = "两阶段机器求解"
    return SolveQualityMetrics(
        total_steps=total_steps,
        htm=total_steps,
        qtm=qtm,
        summary_zh=summary,
        stage_breakdown_zh=breakdown,
    )


def evaluate_human_solution(stages: tuple[HumanSolveStage, ...]) -> SolveQualityMetrics:
    total_steps = sum(stage.move_count for stage in stages)
    qtm = sum(_qtm_for_notation(notation) for stage in stages for notation in stage.playback_notations)
    breakdown_parts = [f"{stage.stage_key or stage.title} {stage.move_count}" for stage in stages]
    summary = "人类 CFOP 分阶段解法。" if stages else "当前已解，无人类求解动作。"
    return SolveQualityMetrics(
        total_steps=total_steps,
        htm=total_steps,
        qtm=qtm,
        summary_zh=summary,
        stage_breakdown_zh=" / ".join(breakdown_parts) if breakdown_parts else "-",
    )
