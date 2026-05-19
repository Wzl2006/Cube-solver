from __future__ import annotations

from dataclasses import replace
from functools import lru_cache
from typing import Callable

from ..core.domain import CubeState
from ..core.playback import apply_playback_step, build_playback_steps
from ..solvers.cross import solve_cross
from ..solvers.top_layer_id import build_oll_algorithm, build_pll_algorithm, identify_oll_case, identify_pll_case


BOTTOM_EDGE_POSITIONS = (4, 5, 6, 7)
BOTTOM_CORNER_POSITIONS = (4, 5, 6, 7)
MIDDLE_EDGE_POSITIONS = (8, 9, 10, 11)
CANONICAL_STAGE_ORDER = ("Cross", "F2L", "OLL", "PLL")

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

STAGE_TAGS = {
    "Cross": ("bottom-cross", "edges", "foundation"),
    "F2L": ("pairing", "first-two-layers", "pairs"),
    "OLL": ("last-layer", "orientation", "top-color"),
    "PLL": ("last-layer", "permutation", "finish"),
}


def build_case_tags(stage_key: str, case_id: str | None) -> tuple[str, ...]:
    tags = [stage_key.lower()]
    if case_id:
        normalized = case_id.strip().lower().replace(" ", "-")
        tags.append(normalized)
        if normalized == "skip":
            tags.append("skip")
    return tuple(tags)


def stage_key_from_title(title: str) -> str:
    return title.split(":", 1)[0].strip()


def stage_case_from_title(title: str) -> str | None:
    if ":" not in title:
        return None
    case_id = title.split(":", 1)[1].strip()
    return case_id or None


def is_cross_solved(state: CubeState) -> bool:
    return all(state.edge_perm[position] == position and state.edge_ori[position] == 0 for position in BOTTOM_EDGE_POSITIONS)


def is_f2l_solved(state: CubeState) -> bool:
    corners_solved = all(
        state.corner_perm[position] == position and state.corner_ori[position] == 0
        for position in BOTTOM_CORNER_POSITIONS
    )
    edges_solved = all(
        state.edge_perm[position] == position and state.edge_ori[position] == 0
        for position in (*BOTTOM_EDGE_POSITIONS, *MIDDLE_EDGE_POSITIONS)
    )
    return corners_solved and edges_solved


def is_oll_solved(state: CubeState) -> bool:
    return all(value == 0 for value in state.corner_ori) and all(value == 0 for value in state.edge_ori)


def is_pll_solved(state: CubeState) -> bool:
    return state.is_solved()


STAGE_PREDICATES: dict[str, Callable[[CubeState], bool]] = {
    "Cross": is_cross_solved,
    "F2L": is_f2l_solved,
    "OLL": is_oll_solved,
    "PLL": is_pll_solved,
}


@lru_cache(maxsize=1)
def _whole_cube_rotation_steps() -> tuple[tuple, ...]:
    sequences = (
        (),
        ("y",),
        ("y2",),
        ("y'",),
        ("x",),
        ("x", "y"),
        ("x", "y2"),
        ("x", "y'"),
        ("x2",),
        ("x2", "y"),
        ("x2", "y2"),
        ("x2", "y'"),
        ("x'",),
        ("x'", "y"),
        ("x'", "y2"),
        ("x'", "y'"),
        ("z",),
        ("z", "y"),
        ("z", "y2"),
        ("z", "y'"),
        ("z'",),
        ("z'", "y"),
        ("z'", "y2"),
        ("z'", "y'"),
    )
    return tuple(tuple(build_playback_steps(sequence)) for sequence in sequences)


def rotate_state_sequence(state: CubeState) -> tuple[CubeState, ...]:
    rotated_states: list[CubeState] = []
    for steps in _whole_cube_rotation_steps():
        rotated = state
        for step in steps:
            rotated = apply_playback_step(rotated, step)
        rotated_states.append(rotated)
    return tuple(rotated_states)


def state_matches_under_rotation(state: CubeState, predicate: Callable[[CubeState], bool]) -> bool:
    return any(predicate(rotated_state) for rotated_state in rotate_state_sequence(state))


def build_playback_states(initial_state: CubeState, playback_notations: tuple[str, ...]) -> tuple[CubeState, ...]:
    states = [initial_state]
    state = initial_state
    for step in build_playback_steps(playback_notations):
        state = apply_playback_step(state, step)
        states.append(state)
    return tuple(states)


def _find_stable_completion_step(
    states: tuple[CubeState, ...],
    predicate: Callable[[CubeState], bool],
    start_step: int,
) -> int | None:
    for step_index in range(start_step, len(states)):
        if state_matches_under_rotation(states[step_index], predicate) and all(
            state_matches_under_rotation(state, predicate) for state in states[step_index:]
        ):
            return step_index
    return None


def enrich_stage_metadata(
    stage_type: type,
    parsed_stages: tuple,
    initial_state: CubeState,
) -> tuple:
    playback_notations = tuple(
        notation
        for stage in parsed_stages
        for notation in stage.playback_notations
    )
    playback_states = build_playback_states(initial_state, playback_notations)

    stable_boundaries: dict[str, int] = {}
    search_start = 0
    for stage_key in CANONICAL_STAGE_ORDER:
        predicate = STAGE_PREDICATES[stage_key]
        completion_step = _find_stable_completion_step(playback_states, predicate, search_start)
        if completion_step is not None:
            stable_boundaries[stage_key] = completion_step
            search_start = completion_step

    enriched_stages = []
    for stage in parsed_stages:
        stage_key = stage_key_from_title(stage.title)
        reference_case_id = stage_case_from_title(stage.title)
        pre_state = playback_states[stage.start_step]
        post_state = playback_states[stage.end_step]
        completion_step = stable_boundaries.get(stage_key)
        completion_state = playback_states[completion_step] if completion_step is not None else None
        top_case = None
        local_algorithm = None
        if stage_key == "Cross":
            local_algorithm = solve_cross(pre_state)
        elif stage_key == "F2L":
            from ..solvers.f2l import analyze_f2l

            local_algorithm = analyze_f2l(pre_state)
        elif stage_key == "OLL":
            top_case = identify_oll_case(pre_state)
            local_algorithm = build_oll_algorithm(pre_state)
        elif stage_key == "PLL":
            top_case = identify_pll_case(pre_state)
            local_algorithm = build_pll_algorithm(pre_state)
        case_id = top_case.case_id if top_case is not None else reference_case_id
        if stage_key == "Cross" and local_algorithm is not None:
            local_case_id = "Skip" if not local_algorithm.playback_notations else "Optimal Cross"
            local_strategy_text = "优先用本地 cross 搜索，尽量保持已完成棱的进度。"
        elif local_algorithm is not None:
            local_case_id = local_algorithm.case_id
            local_strategy_text = getattr(local_algorithm, "strategy_zh", "") or ""
        else:
            local_case_id = None
            local_strategy_text = ""
        enriched_stages.append(
            replace(
                stage,
                stage_key=stage_key,
                goal_zh=STAGE_GOALS_ZH.get(stage_key, "完成当前人类求解阶段。"),
                case_id=case_id,
                recognition_hint=STAGE_RECOGNITION_HINTS_ZH.get(stage_key, "观察当前局面，并确认这个阶段的目标是否已经达成。"),
                teaching_tags=STAGE_TAGS.get(stage_key, ("human-stage",)),
                case_tags=build_case_tags(stage_key, case_id),
                pre_state=pre_state,
                post_state=post_state,
                completion_step=completion_step,
                completion_state=completion_state,
                reference_case_id=reference_case_id,
                local_case_id=local_case_id,
                local_algorithm_text=local_algorithm.algorithm_text if local_algorithm is not None else "",
                local_strategy_text=local_strategy_text,
                local_playback_notations=local_algorithm.playback_notations if local_algorithm is not None else (),
                local_algorithm_solves=local_algorithm.solves if local_algorithm is not None else False,
                local_matches_reference=(
                    local_algorithm.playback_notations == stage.playback_notations if local_algorithm is not None else None
                ),
            )
        )

    return tuple(enriched_stages)
