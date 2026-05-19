from __future__ import annotations

import csv
from dataclasses import dataclass
from functools import lru_cache

from ..resources import resource_path
from ..core.domain import CubeState
from ..core.playback import apply_playback_step, build_playback_steps
from ..human.actions import extract_move_notations, normalize_algorithm_text


SIDE_FACE_ORDER = ("F", "R", "B", "L")
SIDE_COLOR_INDEX = {"F": 0, "R": 1, "B": 2, "L": 3}
REFERENCE_DATA_DIR = resource_path("assets", "human")


@dataclass(frozen=True)
class TopLayerCase:
    stage_key: str
    case_id: str
    signature: str
    confidence: float = 0.0
    orientation: tuple[str, ...] = ()
    pattern: str = ""


@dataclass(frozen=True)
class _CaseEntry:
    name: str
    pattern: str
    algorithm: str


@dataclass(frozen=True)
class TopLayerAlgorithm:
    stage_key: str
    case_id: str
    signature: str
    orientation: tuple[str, ...]
    algorithm_text: str
    algorithm_notations: tuple[str, ...]
    post_alignment: tuple[str, ...] = ()
    playback_notations: tuple[str, ...] = ()
    solves: bool = False


def _is_f2l_solved(state: CubeState) -> bool:
    faces = _face_stickers(state)
    if any(sticker != "D" for sticker in faces["D"]):
        return False
    for face in SIDE_FACE_ORDER:
        stickers = faces[face]
        if any(sticker != face for sticker in stickers[3:9]):
            return False
    return True


def _is_oll_solved(state: CubeState) -> bool:
    faces = _face_stickers(state)
    return _is_f2l_solved(state) and all(sticker == "U" for sticker in faces["U"])


def _is_pll_solved(state: CubeState) -> bool:
    return state.is_solved()


@lru_cache(maxsize=1)
def _rotation_sequences() -> tuple[tuple[str, ...], ...]:
    return (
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


@lru_cache(maxsize=1)
def _top_layer_rotation_sequences() -> tuple[tuple[str, ...], ...]:
    return (
        (),
        ("y",),
        ("y2",),
        ("y'",),
    )


@lru_cache(maxsize=1)
def _rotation_steps() -> tuple[tuple[tuple[str, ...], tuple], ...]:
    return tuple((sequence, tuple(build_playback_steps(sequence))) for sequence in _rotation_sequences())


@lru_cache(maxsize=1)
def _top_layer_rotation_steps() -> tuple[tuple[tuple[str, ...], tuple], ...]:
    return tuple((sequence, tuple(build_playback_steps(sequence))) for sequence in _top_layer_rotation_sequences())


def _iter_rotated_states(
    state: CubeState,
    *,
    top_layer_only: bool = False,
) -> tuple[tuple[tuple[str, ...], CubeState], ...]:
    rotated_states: list[tuple[tuple[str, ...], CubeState]] = []
    rotations = _top_layer_rotation_steps() if top_layer_only else _rotation_steps()
    for sequence, steps in rotations:
        rotated = state
        for step in steps:
            rotated = apply_playback_step(rotated, step)
        rotated_states.append((sequence, rotated))
    return tuple(rotated_states)


def _normalize_case_id(case_id: str) -> str:
    return case_id.strip().lower().replace(" ", "-")


def _orientation_label(sequence: tuple[str, ...]) -> str:
    return ".".join(sequence) if sequence else "id"


def _face_stickers(state: CubeState) -> dict[str, tuple[str, ...]]:
    from ..core.facelets import cube_state_to_facelets

    stickers = cube_state_to_facelets(state).stickers
    return {
        "U": stickers[0:9],
        "R": stickers[9:18],
        "F": stickers[18:27],
        "D": stickers[27:36],
        "L": stickers[36:45],
        "B": stickers[45:54],
    }


def _extract_side_ring(state: CubeState) -> tuple[str, ...]:
    faces = _face_stickers(state)
    return tuple(sticker for face in SIDE_FACE_ORDER for sticker in faces[face][0:3])


def _extract_oll_pattern(state: CubeState) -> str:
    return "".join("1" if sticker == "U" else "0" for sticker in _extract_side_ring(state))


def _extract_pll_pattern(state: CubeState) -> str | None:
    side_ring = _extract_side_ring(state)
    if any(sticker not in SIDE_COLOR_INDEX for sticker in side_ring):
        return None
    base = SIDE_COLOR_INDEX[side_ring[0]]
    return "".join(str((SIDE_COLOR_INDEX[sticker] - base) % 4) for sticker in side_ring)


def _load_case_table(filename: str) -> tuple[_CaseEntry, ...]:
    path = REFERENCE_DATA_DIR / filename
    entries: list[_CaseEntry] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(line for line in handle if line.strip() and not line.lstrip().startswith("#"))
        header_skipped = False
        for row in reader:
            if not header_skipped:
                header_skipped = True
                continue
            if len(row) < 3:
                continue
            name, pattern, algorithm = (column.strip() for column in row[:3])
            entries.append(_CaseEntry(name=name, pattern=pattern, algorithm=algorithm))
    return tuple(entries)


@lru_cache(maxsize=1)
def _oll_cases_by_pattern() -> dict[str, _CaseEntry]:
    return {entry.pattern: entry for entry in _load_case_table("olls.csv")}


@lru_cache(maxsize=1)
def _pll_cases_by_pattern() -> dict[str, _CaseEntry]:
    return {entry.pattern: entry for entry in _load_case_table("plls.csv")}


def _unknown_case(stage_key: str, pattern: str = "") -> TopLayerCase:
    signature = f"{stage_key.lower()}:unknown"
    if pattern:
        signature = f"{signature}:{pattern}"
    return TopLayerCase(stage_key, "Unknown", signature, 0.1, (), pattern)


def _apply_notations(state: CubeState, notations: tuple[str, ...]) -> CubeState:
    current = state
    for step in build_playback_steps(notations):
        current = apply_playback_step(current, step)
    return current


def _find_rotation_alignment(
    state: CubeState,
    predicate,
    *,
    top_layer_only: bool = False,
) -> tuple[str, ...] | None:
    for sequence, rotated in _iter_rotated_states(state, top_layer_only=top_layer_only):
        if predicate(rotated):
            return sequence
    return None


def _find_pll_completion_alignment(state: CubeState) -> tuple[str, ...] | None:
    for rotation in _rotation_sequences():
        rotated = _apply_notations(state, rotation)
        if _is_pll_solved(rotated):
            return rotation
        for auf in (("U",), ("U2",), ("U'",)):
            aligned = _apply_notations(rotated, auf)
            if _is_pll_solved(aligned):
                return (*rotation, *auf)
    return None


def _normalize_case_algorithm(entry: _CaseEntry) -> tuple[str, tuple[str, ...]]:
    return normalize_algorithm_text(entry.algorithm), extract_move_notations(entry.algorithm)


def identify_oll_case(state: CubeState) -> TopLayerCase:
    fallback_pattern = ""
    for sequence, rotated in _iter_rotated_states(state, top_layer_only=True):
        pattern = _extract_oll_pattern(rotated)
        if not fallback_pattern:
            fallback_pattern = pattern
        case = _oll_cases_by_pattern().get(pattern)
        if case is None:
            continue
        signature = f"oll:{_normalize_case_id(case.name)}:{_orientation_label(sequence)}:{pattern}"
        if case.name == "Skip":
            signature = "oll:skip"
        return TopLayerCase("OLL", case.name, signature, 1.0, sequence, pattern)
    return _unknown_case("OLL", fallback_pattern)


def identify_pll_case(state: CubeState) -> TopLayerCase:
    fallback_pattern = ""
    for sequence, rotated in _iter_rotated_states(state, top_layer_only=True):
        pattern = _extract_pll_pattern(rotated)
        if pattern is None:
            continue
        if not fallback_pattern:
            fallback_pattern = pattern
        case = _pll_cases_by_pattern().get(pattern)
        if case is None:
            continue
        signature = f"pll:{_normalize_case_id(case.name)}:{_orientation_label(sequence)}:{pattern}"
        if case.name == "Skip":
            signature = "pll:skip"
        return TopLayerCase("PLL", case.name, signature, 1.0, sequence, pattern)
    return _unknown_case("PLL", fallback_pattern)


def build_oll_algorithm(state: CubeState) -> TopLayerAlgorithm | None:
    case = identify_oll_case(state)
    if case.case_id == "Unknown":
        return None
    entry = _oll_cases_by_pattern().get(case.pattern)
    if entry is None:
        return None
    algorithm_text, algorithm_notations = _normalize_case_algorithm(entry)
    playback_notations = (*case.orientation, *algorithm_notations)
    solved_state = _apply_notations(state, playback_notations)
    post_alignment = ()
    if not _is_oll_solved(solved_state):
        alignment = _find_rotation_alignment(solved_state, _is_oll_solved)
        if alignment is not None:
            post_alignment = alignment
            playback_notations = (*playback_notations, *alignment)
            solved_state = _apply_notations(solved_state, alignment)
    return TopLayerAlgorithm(
        stage_key="OLL",
        case_id=entry.name,
        signature=case.signature,
        orientation=case.orientation,
        algorithm_text=algorithm_text,
        algorithm_notations=algorithm_notations,
        post_alignment=post_alignment,
        playback_notations=playback_notations,
        solves=_is_oll_solved(solved_state),
    )


def build_pll_algorithm(state: CubeState) -> TopLayerAlgorithm | None:
    case = identify_pll_case(state)
    if case.case_id == "Unknown":
        return None
    entry = _pll_cases_by_pattern().get(case.pattern)
    if entry is None:
        return None
    algorithm_text, algorithm_notations = _normalize_case_algorithm(entry)
    prefix_notations = (*case.orientation, *algorithm_notations)
    after_algorithm = _apply_notations(state, prefix_notations)
    post_alignment = ()
    solved = _is_pll_solved(after_algorithm)
    if not solved:
        alignment = _find_pll_completion_alignment(after_algorithm)
        if alignment is not None:
            post_alignment = alignment
            solved = True
    playback_notations = (*prefix_notations, *post_alignment)
    return TopLayerAlgorithm(
        stage_key="PLL",
        case_id=entry.name,
        signature=case.signature,
        orientation=case.orientation,
        algorithm_text=" ".join(part for part in (algorithm_text, " ".join(post_alignment)) if part).strip(),
        algorithm_notations=algorithm_notations,
        post_alignment=post_alignment,
        playback_notations=playback_notations,
        solves=solved,
    )
