from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from functools import lru_cache

from ..core.cube import DB, DF, DL, DR, move_state
from ..core.domain import CubeState, Move, FACE_ORDER
from ..core.facelets import EDGE_FACELETS
from ..core.playback import apply_playback_step, build_playback_steps


TARGET_EDGES = (DR, DF, DL, DB)
SOLVED_CROSS_KEY = (DR, 0, DF, 0, DL, 0, DB, 0)
FACE_PRIORITY = ("D", "R", "L", "F", "B", "U")
TARGET_EDGE_TO_FACE = {
    DR: "R",
    DF: "F",
    DL: "L",
    DB: "B",
}
TOP_EDGE_POSITIONS = (0, 1, 2, 3)
BOTTOM_EDGE_POSITIONS = (4, 5, 6, 7)
MIDDLE_EDGE_POSITIONS = (8, 9, 10, 11)
ALL_D_TURNS: tuple[tuple[str, ...], ...] = (
    (),
    ("D",),
    ("D2",),
    ("D'",),
)


@dataclass(frozen=True)
class CrossAlgorithm:
    playback_notations: tuple[str, ...]
    algorithm_text: str
    solves: bool
    move_count: int
    optimal: bool = True
    solved_edge_progress: tuple[int, ...] = ()
    case_id: str = ""
    case_trace: tuple[str, ...] = ()
    used_fallback: bool = False


@dataclass(frozen=True)
class CrossCaseCandidate:
    case_id: str
    target_edge: int
    classification: str
    playback_notations: tuple[str, ...]
    resulting_key: tuple[int, ...]
    resulting_solved_edges: int
    resulting_depth: int
    move_count: int


def _build_edge_transition(move: Move) -> tuple[tuple[int, int], ...]:
    state = move_state(move)
    old_to_new = [(-1, 0)] * 12
    for new_pos, old_pos in enumerate(state.edge_perm):
        old_to_new[old_pos] = (new_pos, state.edge_ori[new_pos])
    return tuple(old_to_new)


@lru_cache(maxsize=1)
def _edge_transitions() -> dict[Move, tuple[tuple[int, int], ...]]:
    return {move: _build_edge_transition(move) for move in Move}


def cross_key(state: CubeState) -> tuple[int, ...]:
    edge_positions = {piece: position for position, piece in enumerate(state.edge_perm)}
    values: list[int] = []
    for piece in TARGET_EDGES:
        position = edge_positions[piece]
        values.extend((position, state.edge_ori[position]))
    return tuple(values)


def is_cross_solved_state(state: CubeState) -> bool:
    return cross_key(state) == SOLVED_CROSS_KEY


def _face_for_facelet(facelet_index: int) -> str:
    return FACE_ORDER[facelet_index // 9]


def _target_edge_position(state: CubeState, target_edge: int) -> int:
    return state.edge_perm.index(target_edge)


def _target_edge_d_face(state: CubeState, target_edge: int) -> str:
    position = _target_edge_position(state, target_edge)
    orientation = state.edge_ori[position]
    facelet_indices = EDGE_FACELETS[position]
    d_facelet = facelet_indices[0] if orientation == 0 else facelet_indices[1]
    return _face_for_facelet(d_facelet)


def _classify_cross_case(state: CubeState, target_edge: int) -> str:
    position = _target_edge_position(state, target_edge)
    orientation = state.edge_ori[position]
    if position == target_edge and orientation == 0:
        return "solved"
    d_face = _target_edge_d_face(state, target_edge)
    if position in TOP_EDGE_POSITIONS:
        return "top-up" if d_face == "U" else "top-side"
    if position in BOTTOM_EDGE_POSITIONS:
        return "bottom-down" if d_face == "D" else "bottom-side"
    return "middle-side"


def solved_cross_edges(key: tuple[int, ...]) -> int:
    solved = 0
    for piece_index, target_edge in enumerate(TARGET_EDGES):
        offset = piece_index * 2
        if key[offset] == target_edge and key[offset + 1] == 0:
            solved += 1
    return solved


def apply_move_to_cross_key(key: tuple[int, ...], move: Move) -> tuple[int, ...]:
    transition = _edge_transitions()[move]
    values: list[int] = []
    for offset in range(0, len(key), 2):
        old_pos = key[offset]
        old_ori = key[offset + 1]
        new_pos, delta = transition[old_pos]
        values.extend((new_pos, (old_ori + delta) % 2))
    return tuple(values)


@lru_cache(maxsize=1)
def _cross_pruning_table() -> dict[tuple[int, ...], int]:
    depths: dict[tuple[int, ...], int] = {SOLVED_CROSS_KEY: 0}
    queue: deque[tuple[int, ...]] = deque([SOLVED_CROSS_KEY])

    while queue:
        key = queue.popleft()
        depth = depths[key]
        for move in Move:
            next_key = apply_move_to_cross_key(key, move)
            if next_key in depths:
                continue
            depths[next_key] = depth + 1
            queue.append(next_key)
    return depths


def _move_sort_key(move: Move) -> tuple[int, int]:
    return (FACE_PRIORITY.index(move.face.value), move.turns)


def _apply_notations(state: CubeState, notations: tuple[str, ...]) -> CubeState:
    current = state
    for step in build_playback_steps(notations):
        current = apply_playback_step(current, step)
    return current


def _candidate_sequences_for_target(state: CubeState, target_edge: int, depth: int = 0) -> list[tuple[str, ...]]:
    if depth > 2:
        return ()
    classification = _classify_cross_case(state, target_edge)
    if classification == "solved":
        return [()]

    face = TARGET_EDGE_TO_FACE[target_edge]
    candidate_sequences: list[tuple[str, ...]] = []

    if classification == "top-up":
        for d_turn in ALL_D_TURNS:
            candidate_sequences.append((*d_turn, f"{face}2"))
    elif classification == "top-side":
        for d_turn in ALL_D_TURNS:
            candidate_sequences.append((*d_turn, face))
            candidate_sequences.append((*d_turn, f"{face}'"))
            candidate_sequences.append((*d_turn, f"{face}2"))
    elif classification == "bottom-down":
        for d_turn in ALL_D_TURNS:
            candidate_sequences.append((face, *d_turn, f"{face}'"))
            candidate_sequences.append((f"{face}'", *d_turn, face))
            candidate_sequences.append((*d_turn, f"{face}2"))
    elif classification == "bottom-side":
        for d_turn in ALL_D_TURNS:
            candidate_sequences.append((*d_turn, face))
            candidate_sequences.append((*d_turn, f"{face}'"))
            candidate_sequences.append((*d_turn, f"{face}2"))
            candidate_sequences.append((face, *d_turn, f"{face}'"))
            candidate_sequences.append((f"{face}'", *d_turn, face))
    else:
        for lift in (face, f"{face}'", f"{face}2"):
            lifted_state = _apply_notations(state, (lift,))
            for suffix in _candidate_sequences_for_target(lifted_state, target_edge, depth + 1):
                candidate_sequences.append((lift, *suffix))

    unique_sequences: list[tuple[str, ...]] = []
    seen: set[tuple[str, ...]] = set()
    for sequence in candidate_sequences:
        normalized = tuple(step for step in sequence if step)
        if normalized in seen:
            continue
        seen.add(normalized)
        unique_sequences.append(normalized)
    return unique_sequences


def _evaluate_cross_candidate(state: CubeState, target_edge: int, sequence: tuple[str, ...]) -> CrossCaseCandidate | None:
    if not sequence:
        return None
    resulting_state = _apply_notations(state, sequence)
    resulting_key = cross_key(resulting_state)
    classification = _classify_cross_case(state, target_edge)
    return CrossCaseCandidate(
        case_id=f"{TARGET_EDGE_TO_FACE[target_edge]}:{classification}",
        target_edge=target_edge,
        classification=classification,
        playback_notations=sequence,
        resulting_key=resulting_key,
        resulting_solved_edges=solved_cross_edges(resulting_key),
        resulting_depth=_cross_pruning_table().get(resulting_key, 999),
        move_count=len(sequence),
    )


def _choose_case_candidate(state: CubeState) -> CrossCaseCandidate | None:
    current_key = cross_key(state)
    current_solved = solved_cross_edges(current_key)
    best: CrossCaseCandidate | None = None
    best_score: tuple[int, int, int, int] | None = None
    for target_edge in TARGET_EDGES:
        if state.edge_perm.index(target_edge) == target_edge and state.edge_ori[target_edge] == 0:
            continue
        for sequence in _candidate_sequences_for_target(state, target_edge):
            candidate = _evaluate_cross_candidate(state, target_edge, sequence)
            if candidate is None:
                continue
            if candidate.resulting_solved_edges < current_solved and candidate.resulting_key != SOLVED_CROSS_KEY:
                continue
            score = (
                candidate.resulting_solved_edges,
                1 if candidate.resulting_key == SOLVED_CROSS_KEY else 0,
                -candidate.resulting_depth,
                -candidate.move_count,
            )
            if best is None or best_score is None:
                best = candidate
                best_score = score
                continue
            if score > best_score:
                best = candidate
                best_score = score
    if best is not None and (
        best.resulting_solved_edges > current_solved
        or best.resulting_key == SOLVED_CROSS_KEY
        or best.resulting_depth < _cross_pruning_table()[current_key]
    ):
        return best
    return None


@lru_cache(maxsize=None)
def _best_suffix_for_key(key: tuple[int, ...]) -> tuple[tuple[str, ...], tuple[int, ...]]:
    if key == SOLVED_CROSS_KEY:
        return (), ()

    current_depth = _cross_pruning_table()[key]
    best_path: tuple[str, ...] | None = None
    best_progress: tuple[int, ...] | None = None

    for move in sorted(Move, key=_move_sort_key):
        next_key = apply_move_to_cross_key(key, move)
        next_depth = _cross_pruning_table().get(next_key)
        if next_depth != current_depth - 1:
            continue
        suffix_path, suffix_progress = _best_suffix_for_key(next_key)
        progress = (solved_cross_edges(next_key), *suffix_progress)
        path = (move.notation, *suffix_path)
        if best_progress is None or progress > best_progress:
            best_progress = progress
            best_path = path
            continue
        if progress == best_progress and best_path is not None and path < best_path:
            best_path = path

    if best_path is None or best_progress is None:
        return (), ()
    return best_path, best_progress


def _best_progress_path_for_key(key: tuple[int, ...]) -> tuple[str, ...]:
    if key == SOLVED_CROSS_KEY:
        return ()

    current_depth = _cross_pruning_table()[key]
    best_path: tuple[str, ...] | None = None
    best_score: tuple[int, int, tuple[str, ...]] | None = None

    for move in sorted(Move, key=_move_sort_key):
        next_key = apply_move_to_cross_key(key, move)
        next_depth = _cross_pruning_table().get(next_key)
        if next_depth != current_depth - 1:
            continue
        suffix = _best_progress_path_for_key(next_key)
        path = (move.notation, *suffix)
        score = (
            solved_cross_edges(next_key),
            -len(path),
            path,
        )
        if best_score is None or score > best_score:
            best_score = score
            best_path = path

    return best_path or ()


def solve_cross(state: CubeState) -> CrossAlgorithm:
    key = cross_key(state)
    depths = _cross_pruning_table()
    if key not in depths:
        return CrossAlgorithm((), "", False, 0, optimal=False, case_id="unknown", used_fallback=True)

    path: list[str] = []
    case_trace: list[str] = []
    solved_edge_progress: list[int] = []
    current_state = state
    current_key = key
    current_progress = solved_cross_edges(current_key)

    for _ in range(8):
        if current_key == SOLVED_CROSS_KEY:
            break
        candidate = _choose_case_candidate(current_state)
        if candidate is None:
            fallback_path, fallback_progress = _best_suffix_for_key(current_key)
            path.extend(fallback_path)
            if fallback_path:
                case_trace.append("fallback")
            current_state = _apply_notations(current_state, fallback_path)
            current_key = cross_key(current_state)
            solved_edge_progress.extend(fallback_progress)
            break
        path.extend(candidate.playback_notations)
        case_trace.append(candidate.case_id)
        current_state = _apply_notations(current_state, candidate.playback_notations)
        current_key = cross_key(current_state)
        next_progress = solved_cross_edges(current_key)
        if next_progress > current_progress:
            solved_edge_progress.extend(range(current_progress + 1, next_progress + 1))
            current_progress = next_progress

    if current_key != SOLVED_CROSS_KEY:
        fallback_path, fallback_progress = _best_suffix_for_key(current_key)
        if fallback_path:
            path.extend(fallback_path)
            case_trace.append("fallback")
            current_state = _apply_notations(current_state, fallback_path)
            current_key = cross_key(current_state)
            solved_edge_progress.extend(fallback_progress)

    playback_notations = tuple(path)
    if current_key == SOLVED_CROSS_KEY:
        progress_path = _best_progress_path_for_key(key)
        if progress_path and len(progress_path) < len(playback_notations):
            playback_notations = progress_path
            current_state = _apply_notations(state, progress_path)
            current_key = cross_key(current_state)
            path = list(progress_path)
            case_trace = ["progress"]
            solved_edge_progress = list(range(1, 5))

    playback_notations = tuple(path)
    solved = current_key == SOLVED_CROSS_KEY
    return CrossAlgorithm(
        playback_notations=playback_notations,
        algorithm_text=" ".join(playback_notations),
        solves=solved,
        move_count=len(playback_notations),
        optimal=len(playback_notations) == depths[key] if solved else False,
        solved_edge_progress=tuple(solved_edge_progress),
        case_id=" -> ".join(case_trace) if case_trace else ("Skip" if solved else "unknown"),
        case_trace=tuple(case_trace),
        used_fallback=any(tag == "fallback" for tag in case_trace),
    )
