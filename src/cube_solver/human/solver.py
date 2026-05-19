from __future__ import annotations

from threading import Event
from time import perf_counter

from ..core.domain import CubeState
from ..solvers.cross import solve_cross
from ..solvers.f2l import solve_f2l
from ..solvers.top_layer_id import build_oll_algorithm, build_pll_algorithm
from .actions import convert_tokens_to_playback_moves
from .ir import HumanAlgorithmLine, HumanMoveToken, HumanSolveResult, HumanSolveStage
from .stage_splitter import build_playback_states, is_f2l_solved, is_oll_solved, is_pll_solved


STAGE_GOALS_ZH = {
    "Cross": "完成底层十字，并让四条底棱和侧面中心对齐。",
    "F2L": "完成前两层，让四组角棱对全部归位。",
    "OLL": "统一顶层朝向，让顶面颜色全部翻正。",
    "PLL": "调整顶层块位置，恢复整颗魔方。",
}

STAGE_RECOGNITION_HINTS_ZH = {
    "Cross": "观察底层四条棱是否都已经落到底层，并且侧面颜色能和中心块对齐。",
    "F2L": "观察前两层是否已经完整，顶层是否只剩最后一层待处理。",
    "OLL": "观察顶面颜色是否已经统一，不要求块位置已经正确。",
    "PLL": "观察顶面颜色已统一后，是否只剩最后一层块位互换。",
}

STAGE_RECOGNITION_BASIS_ZH = {
    "Cross": "主要看底层四条棱的颜色是否同时对齐到底面与对应侧面中心。",
    "F2L": "主要看每一对角棱是否被配成 pair，并且是否落进正确槽位。",
    "OLL": "主要看顶面朝向图案是否已经统一，而不是块位是否已经归位。",
    "PLL": "主要看顶层块位是否完成置换，通常顶面颜色此时已经统一。",
}

STAGE_TERMINOLOGY_HINT_ZH = {
    "Cross": "底棱就是底层边块，十字完成时四条底棱颜色都要和侧面中心对齐。",
    "F2L": "pair 指一对角棱，槽位指四个前两层插入位置。",
    "OLL": "OLL 关注顶层朝向，不要求块位已经正确。",
    "PLL": "PLL 关注最后一层块位置换，AUF 通常指顶层补对齐。",
}

STAGE_TAGS = {
    "Cross": ("bottom-cross", "edges", "foundation"),
    "F2L": ("pairing", "first-two-layers", "pairs"),
    "OLL": ("last-layer", "orientation", "top-color"),
    "PLL": ("last-layer", "permutation", "finish"),
}


def _build_line(
    text: str,
    playback_notations: tuple[str, ...],
    start_step: int,
    end_step: int,
    *,
    source_text: str = "",
    line_kind: str = "algorithm",
    line_tags: tuple[str, ...] = (),
) -> HumanAlgorithmLine:
    tokens = tuple(HumanMoveToken(notation=notation, is_animatable=True) for notation in playback_notations)
    playback_moves, unsupported_tokens = convert_tokens_to_playback_moves(tokens)
    return HumanAlgorithmLine(
        text=text,
        tokens=tokens,
        playback_notations=playback_moves,
        unsupported_tokens=unsupported_tokens,
        start_step=start_step,
        end_step=end_step,
        source_text=source_text or text,
        line_kind=line_kind,
        line_tags=line_tags,
    )


def _build_local_human_stages(cube_state: CubeState) -> tuple[HumanSolveStage, ...] | None:
    cross = solve_cross(cube_state)
    if not cross.solves:
        return None
    after_cross = build_playback_states(cube_state, cross.playback_notations)[-1]

    f2l = solve_f2l(after_cross)
    if not f2l.solves:
        return None
    after_f2l = build_playback_states(after_cross, f2l.playback_notations)[-1]
    if not is_f2l_solved(after_f2l):
        return None

    oll = build_oll_algorithm(after_f2l)
    if oll is None or not oll.solves:
        return None
    after_oll = build_playback_states(after_f2l, oll.playback_notations)[-1]
    if not is_oll_solved(after_oll):
        return None

    pll = build_pll_algorithm(after_oll)
    if pll is None or not pll.solves:
        return None
    after_pll = build_playback_states(after_oll, pll.playback_notations)[-1]
    if not is_pll_solved(after_pll):
        return None

    step_cursor = 0

    cross_line = _build_line(
        "Cross",
        cross.playback_notations,
        step_cursor,
        step_cursor + len(cross.playback_notations),
        source_text=cross.algorithm_text or "Cross",
        line_tags=("cross",),
    )
    cross_stage = HumanSolveStage(
        title="Cross",
        description_zh="底层十字：先建立并对齐四条底棱。",
        lines=(cross_line,),
        stage_key="Cross",
        goal_zh=STAGE_GOALS_ZH["Cross"],
        recognition_hint=STAGE_RECOGNITION_HINTS_ZH["Cross"],
        recognition_basis_zh=STAGE_RECOGNITION_BASIS_ZH["Cross"],
        terminology_hint_zh=STAGE_TERMINOLOGY_HINT_ZH["Cross"],
        teaching_tags=STAGE_TAGS["Cross"],
        case_tags=("cross", cross.case_id.lower().replace(" ", "-")),
        start_step=cross_line.start_step,
        end_step=cross_line.end_step,
        pre_state=cube_state,
        post_state=after_cross,
        completion_step=cross_line.end_step,
        completion_state=after_cross,
        local_case_id="Skip" if not cross.playback_notations else "Optimal Cross",
        local_algorithm_text=cross.algorithm_text,
        local_strategy_text="优先用本地 cross 搜索，尽量保持已完成棱的进度。",
        local_playback_notations=cross.playback_notations,
        local_algorithm_solves=cross.solves,
        local_matches_reference=None,
    )
    step_cursor = cross_line.end_step

    f2l_lines: list[HumanAlgorithmLine] = []
    for index, pair_step in enumerate(f2l.pair_steps, start=1):
        title = f"Pair {index} · {pair_step.slot_key}"
        detail = f"{title} · {pair_step.case_id}"
        f2l_lines.append(
            _build_line(
                title,
                pair_step.playback_notations,
                step_cursor,
                step_cursor + len(pair_step.playback_notations),
                source_text=detail,
                line_tags=("f2l", pair_step.slot_key.lower(), pair_step.case_id),
            )
        )
        step_cursor += len(pair_step.playback_notations)
    f2l_stage = HumanSolveStage(
        title="F2L",
        description_zh="前两层：逐对插入角块与棱块。",
        lines=tuple(f2l_lines),
        stage_key="F2L",
        goal_zh=STAGE_GOALS_ZH["F2L"],
        recognition_hint=STAGE_RECOGNITION_HINTS_ZH["F2L"],
        recognition_basis_zh=STAGE_RECOGNITION_BASIS_ZH["F2L"],
        terminology_hint_zh=STAGE_TERMINOLOGY_HINT_ZH["F2L"],
        teaching_tags=STAGE_TAGS["F2L"],
        case_tags=("f2l", "f2l-4-step-local"),
        start_step=cross_stage.end_step,
        end_step=step_cursor,
        pre_state=after_cross,
        post_state=after_f2l,
        completion_step=step_cursor,
        completion_state=after_f2l,
        local_case_id="F2L 4-step local",
        local_algorithm_text=f2l.algorithm_text,
        local_strategy_text=f2l.strategy_zh,
        local_playback_notations=f2l.playback_notations,
        local_algorithm_solves=f2l.solves,
        local_matches_reference=None,
    )

    oll_line = _build_line(
        oll.case_id,
        oll.playback_notations,
        step_cursor,
        step_cursor + len(oll.playback_notations),
        source_text=oll.algorithm_text,
        line_tags=("oll", oll.case_id.lower()),
    )
    oll_stage = HumanSolveStage(
        title=f"OLL: {oll.case_id}",
        description_zh="顶层定向：统一顶层颜色朝向。",
        lines=(oll_line,),
        stage_key="OLL",
        goal_zh=STAGE_GOALS_ZH["OLL"],
        recognition_hint=STAGE_RECOGNITION_HINTS_ZH["OLL"],
        recognition_basis_zh=STAGE_RECOGNITION_BASIS_ZH["OLL"],
        terminology_hint_zh=STAGE_TERMINOLOGY_HINT_ZH["OLL"],
        teaching_tags=STAGE_TAGS["OLL"],
        case_tags=("oll", oll.case_id.lower().replace(" ", "-")),
        start_step=oll_line.start_step,
        end_step=oll_line.end_step,
        pre_state=after_f2l,
        post_state=after_oll,
        completion_step=oll_line.end_step,
        completion_state=after_oll,
        case_id=oll.case_id,
        reference_case_id=oll.case_id,
        local_case_id=oll.case_id,
        local_algorithm_text=oll.algorithm_text,
        local_strategy_text="本地 OLL 识别命中后直接套用标准算法。",
        local_playback_notations=oll.playback_notations,
        local_algorithm_solves=oll.solves,
        local_matches_reference=None,
    )
    step_cursor = oll_line.end_step

    pll_line = _build_line(
        pll.case_id,
        pll.playback_notations,
        step_cursor,
        step_cursor + len(pll.playback_notations),
        source_text=pll.algorithm_text,
        line_tags=("pll", pll.case_id.lower()),
    )
    pll_stage = HumanSolveStage(
        title=f"PLL: {pll.case_id}",
        description_zh="顶层置换：交换顶层块位置完成复原。",
        lines=(pll_line,),
        stage_key="PLL",
        goal_zh=STAGE_GOALS_ZH["PLL"],
        recognition_hint=STAGE_RECOGNITION_HINTS_ZH["PLL"],
        recognition_basis_zh=STAGE_RECOGNITION_BASIS_ZH["PLL"],
        terminology_hint_zh=STAGE_TERMINOLOGY_HINT_ZH["PLL"],
        teaching_tags=STAGE_TAGS["PLL"],
        case_tags=("pll", pll.case_id.lower().replace(" ", "-")),
        start_step=pll_line.start_step,
        end_step=pll_line.end_step,
        pre_state=after_oll,
        post_state=after_pll,
        completion_step=pll_line.end_step,
        completion_state=after_pll,
        case_id=pll.case_id,
        reference_case_id=pll.case_id,
        local_case_id=pll.case_id,
        local_algorithm_text=pll.algorithm_text,
        local_strategy_text="本地 PLL 识别命中后直接套用标准算法，并自动补 AUF。",
        local_playback_notations=pll.playback_notations,
        local_algorithm_solves=pll.solves,
        local_matches_reference=None,
    )
    return (cross_stage, f2l_stage, oll_stage, pll_stage)


def _convert_tokens_to_playback_moves(tokens: tuple[HumanMoveToken, ...]) -> tuple[tuple[str, ...], tuple[str, ...]]:
    return convert_tokens_to_playback_moves(tokens)


def solve_with_human_method(
    cube_state: CubeState,
    cancel_token: Event | None = None,
) -> HumanSolveResult:
    del cancel_token
    started = perf_counter()
    local_stages = _build_local_human_stages(cube_state)
    if local_stages is not None:
        elapsed = perf_counter() - started
        return HumanSolveResult(
            stages=local_stages,
            elapsed=elapsed,
            raw_output="LOCAL_HUMAN_SOLVER",
            initial_state=cube_state,
            solved_state=CubeState.solved(),
        )

    elapsed = perf_counter() - started
    return HumanSolveResult(
        stages=(),
        elapsed=elapsed,
        raw_output="LOCAL_HUMAN_SOLVER_UNAVAILABLE",
        initial_state=cube_state,
        solved_state=cube_state,
    )
