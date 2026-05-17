from __future__ import annotations

from ..domain import CubeState, FaceletState, ValidationResult
from ..quality import SolveQualityMetrics


def build_validation_display(validation: ValidationResult) -> tuple[str, str]:
    return validation.message, f"纠错建议: {validation.suggested_fix or '-'}"


def build_quality_display(quality: SolveQualityMetrics | None) -> tuple[str, str]:
    if quality is None:
        return "解法质量: -", "分解统计: -"
    return (
        f"解法质量: HTM {quality.htm} / QTM {quality.qtm} / 总步数 {quality.total_steps}",
        f"分解统计: {quality.stage_breakdown_zh}",
    )


def build_idle_status() -> tuple[str, str]:
    return "尚未求解", "耗时: -"
