from __future__ import annotations

from ..core.domain import ValidationResult
from ..core.quality import SolveQualityMetrics


def _facelet_label(index: int) -> str:
    face = index // 9
    slot = (index % 9) + 1
    return f"{'URFDLB'[face]}{slot}"


def _highlight_summary(validation: ValidationResult) -> str:
    if not validation.highlight_indices:
        return "高亮位置: -"
    joined = " / ".join(_facelet_label(index) for index in validation.highlight_indices[:6])
    if len(validation.highlight_indices) > 6:
        joined += " / ..."
    return f"高亮位置: {joined}"


def _diagnosis_tendency(validation: ValidationResult) -> str:
    if validation.error_code in {"corner-twist", "edge-flip"}:
        return "判断倾向: 更像颜色顺序录反"
    if validation.error_code in {"piece-combination", "parity"}:
        return "判断倾向: 更像块位置录错或录入时拼错了整块"
    if validation.error_code == "center-changed":
        return "判断倾向: 中心块被手动改动"
    if validation.error_code == "color-count":
        return "判断倾向: 某种颜色录入数量不对"
    return "判断倾向: -"


def _next_check_steps(validation: ValidationResult) -> tuple[str, ...]:
    if validation.error_code == "color-count":
        return (
            "先把高亮颜色逐面数一遍，确认该颜色总数是否为 9。",
            "优先检查刚刚修改过的那一面，通常是多填或少填了一块。",
        )
    if validation.error_code == "center-changed":
        return (
            "先恢复六个中心块为标准配色，不要调整中心位置。",
            "中心块确定后，再继续核对周围 8 个面片。",
        )
    if validation.error_code == "corner-twist":
        return (
            "先不要移动整块位置，只检查高亮角块三种颜色的落面顺序。",
            "重点确认 U/D 颜色是否真的落在顶面或底面。",
        )
    if validation.error_code == "edge-flip":
        return (
            "先不要交换整条棱块，只检查这两个颜色是否放反。",
            "重点确认该棱块是否对应正确的两个相邻面。",
        )
    if validation.error_code == "piece-combination":
        return (
            "先确认高亮面片是否真的属于同一块，不要把不同块拼在一起。",
            "如果你是按展开图录入，优先回看这一块周围相邻面的对应位置。",
        )
    if validation.error_code == "parity":
        return (
            "优先复核最近录入的两个角块和两个棱块位置。",
            "这种情况通常不是单个颜色顺序问题，而是整块放错了槽位。",
        )
    return ("先按高亮位置逐块复核颜色和位置。",)


def build_validation_display(validation: ValidationResult) -> tuple[str, str]:
    if validation.ok:
        return validation.message, "纠错建议:\n- 当前状态没有检测到录入错误。"

    lines = ["纠错建议:"]
    lines.append(_diagnosis_tendency(validation))
    lines.append(_highlight_summary(validation))
    if validation.suggested_fix:
        lines.append(f"优先处理: {validation.suggested_fix}")
    for step_index, step in enumerate(_next_check_steps(validation), start=1):
        lines.append(f"{step_index}. {step}")
    return validation.message, "\n".join(lines)


def build_quality_display(quality: SolveQualityMetrics | None) -> tuple[str, str]:
    if quality is None:
        return "解法质量: -", "分解统计: -"
    return (
        f"解法质量: HTM {quality.htm} / QTM {quality.qtm} / 总步数 {quality.total_steps}",
        f"分解统计: {quality.stage_breakdown_zh}",
    )


def build_idle_status() -> tuple[str, str]:
    return "尚未求解", "耗时: -"
