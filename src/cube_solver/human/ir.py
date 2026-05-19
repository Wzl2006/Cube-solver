from __future__ import annotations

from dataclasses import dataclass

from ..core.domain import CubeState
from ..core.playback import PlaybackStep, build_playback_steps


@dataclass(frozen=True)
class HumanMoveToken:
    notation: str
    is_animatable: bool


@dataclass(frozen=True)
class HumanAlgorithmLine:
    text: str
    tokens: tuple[HumanMoveToken, ...]
    playback_notations: tuple[str, ...]
    unsupported_tokens: tuple[str, ...]
    start_step: int = 0
    end_step: int = 0
    line_kind: str = "algorithm"
    line_tags: tuple[str, ...] = ()
    source_text: str = ""

    @property
    def animatable_tokens(self) -> tuple[str, ...]:
        return self.playback_notations

    @property
    def is_fully_animatable(self) -> bool:
        return not self.unsupported_tokens

    @property
    def display_text(self) -> str:
        return self.text or self.source_text

    @property
    def move_count(self) -> int:
        return self.end_step - self.start_step

    @property
    def action_summary(self) -> str:
        if not self.playback_notations:
            return "无可播放动作"
        return " ".join(self.playback_notations)

    @property
    def display_label(self) -> str:
        if self.move_count == 0:
            return self.display_text
        return f"{self.display_text}  [{self.move_count} 步]"

    @property
    def playback_steps(self) -> tuple[PlaybackStep, ...]:
        return tuple(build_playback_steps(self.playback_notations))


@dataclass(frozen=True)
class HumanSolveStage:
    title: str
    description_zh: str
    lines: tuple[HumanAlgorithmLine, ...]
    stage_key: str = ""
    goal_zh: str = ""
    case_id: str | None = None
    recognition_hint: str = ""
    recognition_basis_zh: str = ""
    terminology_hint_zh: str = ""
    teaching_tags: tuple[str, ...] = ()
    case_tags: tuple[str, ...] = ()
    start_step: int = 0
    end_step: int = 0
    pre_state: CubeState | None = None
    post_state: CubeState | None = None
    completion_step: int | None = None
    completion_state: CubeState | None = None
    reference_case_id: str | None = None
    local_case_id: str | None = None
    local_algorithm_text: str = ""
    local_strategy_text: str = ""
    local_playback_notations: tuple[str, ...] = ()
    local_algorithm_solves: bool = False
    local_matches_reference: bool | None = None

    @property
    def algorithm_lines(self) -> tuple[str, ...]:
        return tuple(line.text for line in self.lines)

    @property
    def algorithm_text(self) -> str:
        return "\n".join(self.algorithm_lines).strip()

    @property
    def unsupported_tokens(self) -> tuple[str, ...]:
        seen: set[str] = set()
        ordered: list[str] = []
        for line in self.lines:
            for notation in line.unsupported_tokens:
                if notation not in seen:
                    seen.add(notation)
                    ordered.append(notation)
        return tuple(ordered)

    @property
    def is_fully_animatable(self) -> bool:
        return not self.unsupported_tokens

    @property
    def playback_notations(self) -> tuple[str, ...]:
        moves: list[str] = []
        for line in self.lines:
            moves.extend(line.playback_notations)
        return tuple(moves)

    @property
    def move_count(self) -> int:
        return self.end_step - self.start_step

    @property
    def playback_steps(self) -> tuple[PlaybackStep, ...]:
        return tuple(build_playback_steps(self.playback_notations))

    @property
    def display_title(self) -> str:
        return f"{self.title} · {self.description_zh}"

    @property
    def display_goal(self) -> str:
        return self.goal_zh or self.description_zh

    @property
    def display_detail(self) -> str:
        return self.algorithm_text or "此阶段已完成，无需额外公式。"

    @property
    def display_lines(self) -> tuple[str, ...]:
        return tuple(line.display_label for line in self.lines)

    @property
    def display_unsupported_text(self) -> str:
        if self.unsupported_tokens:
            return f"当前含未接入动画动作: {', '.join(self.unsupported_tokens)}"
        return "当前阶段动作已全部纳入现有基础动画记号范围。"

    @property
    def display_tooltip(self) -> str:
        local_detail = ""
        if self.local_algorithm_text or self.local_case_id or self.local_playback_notations:
            local_case = self.local_case_id or self.case_id or "-"
            reference_case = self.reference_case_id or "-"
            local_algorithm = self.local_algorithm_text or "本地算法未生成。"
            local_strategy = self.local_strategy_text or "本地策略未生成。"
            local_status = "本地算法可闭环验证。" if self.local_algorithm_solves else "本地算法暂未完成闭环验证。"
            if self.local_matches_reference is None:
                comparison = "尚未与参考动作对拍。"
            elif self.local_matches_reference:
                comparison = "本地动作序列与参考输出一致。"
            else:
                comparison = "本地动作序列与参考输出不同，但可并列用于对拍。"
            reference_count = len(self.playback_notations)
            local_count = len(self.local_playback_notations)
            detail_lines = [
                f"\n\n本地方案: {local_case}",
                f"\n本地算法: {local_algorithm}",
                f"\n本地策略: {local_strategy}",
                f"\n动作数: 本地 {local_count} / 参考 {reference_count}",
                f"\n对拍结果: {comparison}",
                f"\n闭环校验: {local_status}",
            ]
            if self.reference_case_id is not None or self.stage_key in {"OLL", "PLL"}:
                detail_lines.insert(1, f"\n参考标注: {reference_case}")
            local_detail = "".join(detail_lines)
        case_text = f"\n\n阶段标签: {', '.join(self.case_tags)}" if self.case_tags else ""
        return (
            f"{self.display_detail}\n\n识别提示: {self.recognition_hint}"
            f"{case_text}{local_detail}\n\n{self.display_unsupported_text}"
        )

    @property
    def display_case_text(self) -> str:
        if self.local_case_id:
            return self.local_case_id
        if self.case_id:
            return self.case_id
        return "通用阶段"

    @property
    def display_recognition_basis(self) -> str:
        return self.recognition_basis_zh or self.recognition_hint or "先观察当前局面最明显的结构特征。"

    @property
    def display_terminology_hint(self) -> str:
        return self.terminology_hint_zh or ""


@dataclass(frozen=True)
class HumanSolveResult:
    stages: tuple[HumanSolveStage, ...]
    elapsed: float
    raw_output: str
    initial_state: CubeState
    solved_state: CubeState

    @property
    def unsupported_tokens(self) -> tuple[str, ...]:
        seen: set[str] = set()
        ordered: list[str] = []
        for stage in self.stages:
            for notation in stage.unsupported_tokens:
                if notation not in seen:
                    seen.add(notation)
                    ordered.append(notation)
        return tuple(ordered)

    @property
    def is_fully_animatable(self) -> bool:
        return not self.unsupported_tokens

    @property
    def playback_notations(self) -> tuple[str, ...]:
        moves: list[str] = []
        for stage in self.stages:
            for line in stage.lines:
                moves.extend(line.playback_notations)
        return tuple(moves)

    @property
    def playback_steps(self) -> tuple[PlaybackStep, ...]:
        return tuple(build_playback_steps(self.playback_notations))
