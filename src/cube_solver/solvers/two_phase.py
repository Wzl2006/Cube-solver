from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path
from threading import Event
from time import perf_counter
from typing import Callable

import numpy as np

from ..resources import resource_path
from ..core.cube import (
    BL,
    BR,
    DB,
    DF,
    DL,
    DR,
    FL,
    FR,
    UB,
    UF,
    UL,
    UR,
    apply_move,
    get_d_edges,
    get_corner_perm,
    get_flip,
    get_slice_sorted,
    get_twist,
    get_u_edges,
    get_ud_edge_perm,
    get_ud_slice,
    inverse_move,
    normalize_moves,
    set_corner_perm,
    set_d_edges,
    set_flip,
    set_slice_sorted,
    set_twist,
    set_u_edges,
    set_ud_edge_perm,
    set_ud_slice,
)
from ..core.domain import CubeState, Move, SolutionStep, build_solution_steps


TWIST_SIZE = 3**7
FLIP_SIZE = 2**11
SLICE_SIZE = 495
SLICE_SORTED_SIZE = 24
CORNER_PERM_SIZE = 40320
UD_EDGE_PERM_SIZE = 40320

PHASE2_MOVES = (
    Move.U,
    Move.U2,
    Move.U_PRIME,
    Move.D,
    Move.D2,
    Move.D_PRIME,
    Move.R2,
    Move.F2,
    Move.L2,
    Move.B2,
)

ASSET_DIR = resource_path("assets", "pruning")
TABLE_FILE = ASSET_DIR / "two_phase_tables.npz"

SOLVED_STATE = CubeState.solved()
SOLVED_TWIST = get_twist(SOLVED_STATE)
SOLVED_FLIP = get_flip(SOLVED_STATE)
SOLVED_SLICE = get_ud_slice(SOLVED_STATE)
SOLVED_SLICE_SORTED = get_slice_sorted(SOLVED_STATE)
SOLVED_CORNER = get_corner_perm(SOLVED_STATE)
SOLVED_UD_EDGE = get_ud_edge_perm(SOLVED_STATE)
FACE_TO_INDEX = {"U": 0, "R": 1, "F": 2, "D": 3, "L": 4, "B": 5}


@dataclass(frozen=True)
class SolverTables:
    twist_move: np.ndarray
    flip_move: np.ndarray
    slice_move: np.ndarray
    corner_move: np.ndarray
    u_edge_move: np.ndarray
    d_edge_move: np.ndarray
    ud_edge_move: np.ndarray
    slice_sorted_move: np.ndarray
    phase2_edge_merge: np.ndarray
    prune_twist_slice: np.ndarray
    prune_flip_slice: np.ndarray
    prune_corner_slice: np.ndarray
    prune_ud_edge_slice: np.ndarray
    prune_cornslice: np.ndarray


PHASE2_SLICE_SORTED_SIZE = 24


@dataclass
class SolverDebugStats:
    phase1_nodes: int = 0
    phase2_nodes: int = 0
    phase1_pruned: int = 0
    phase2_pruned: int = 0
    phase1_subgroup_hits: int = 0
    phase2_calls: int = 0
    phase2_failures: int = 0
    phase1_depth_attempts: dict[int, int] | None = None
    phase2_depth_attempts: dict[int, int] | None = None

    def __post_init__(self) -> None:
        if self.phase1_depth_attempts is None:
            self.phase1_depth_attempts = {}
        if self.phase2_depth_attempts is None:
            self.phase2_depth_attempts = {}


def _build_move_table(
    size: int,
    getter: Callable[[CubeState], int],
    setter: Callable[[int], CubeState],
    allowed_moves: tuple[Move, ...] = tuple(Move),
) -> np.ndarray:
    table = np.full((size, len(Move)), -1, dtype=np.int32)
    for index in range(size):
        state = setter(index)
        for move in allowed_moves:
            table[index, int(move)] = getter(apply_move(state, move))
    return table


def _build_pruning_table(
    primary_size: int,
    secondary_size: int,
    primary_move: np.ndarray,
    secondary_move: np.ndarray,
    allowed_moves: tuple[Move, ...],
    start_primary: int,
    start_secondary: int,
) -> np.ndarray:
    total = primary_size * secondary_size
    depth = np.full(total, 255, dtype=np.uint8)
    start = start_primary * secondary_size + start_secondary
    depth[start] = 0
    queue = deque([start])

    while queue:
        current = queue.popleft()
        current_depth = int(depth[current])
        primary = current // secondary_size
        secondary = current % secondary_size
        for move in allowed_moves:
            next_primary = int(primary_move[primary, int(move)])
            next_secondary = int(secondary_move[secondary, int(move)])
            next_index = next_primary * secondary_size + next_secondary
            if depth[next_index] != 255:
                continue
            depth[next_index] = current_depth + 1
            queue.append(next_index)
    return depth.reshape(primary_size, secondary_size)


def _generate_tables() -> SolverTables:
    twist_move = _build_move_table(TWIST_SIZE, get_twist, set_twist)
    flip_move = _build_move_table(FLIP_SIZE, get_flip, set_flip)
    slice_move = _build_move_table(SLICE_SIZE, get_ud_slice, set_ud_slice)
    corner_move = _build_move_table(CORNER_PERM_SIZE, get_corner_perm, set_corner_perm, PHASE2_MOVES)
    u_edge_move = _build_move_table(11880, get_u_edges, set_u_edges)
    d_edge_move = _build_move_table(11880, get_d_edges, set_d_edges)
    ud_edge_move = _build_move_table(UD_EDGE_PERM_SIZE, get_ud_edge_perm, set_ud_edge_perm, PHASE2_MOVES)
    slice_sorted_move = _build_move_table(11880, get_slice_sorted, set_slice_sorted)

    prune_twist_slice = _build_pruning_table(
        TWIST_SIZE,
        SLICE_SIZE,
        twist_move,
        slice_move,
        tuple(Move),
        SOLVED_TWIST,
        SOLVED_SLICE,
    )
    prune_flip_slice = _build_pruning_table(
        FLIP_SIZE,
        SLICE_SIZE,
        flip_move,
        slice_move,
        tuple(Move),
        SOLVED_FLIP,
        SOLVED_SLICE,
    )
    prune_corner_slice = _build_pruning_table(
        CORNER_PERM_SIZE,
        PHASE2_SLICE_SORTED_SIZE,
        corner_move,
        slice_sorted_move,
        PHASE2_MOVES,
        SOLVED_CORNER,
        SOLVED_SLICE_SORTED,
    )
    prune_ud_edge_slice = _build_pruning_table(
        UD_EDGE_PERM_SIZE,
        PHASE2_SLICE_SORTED_SIZE,
        ud_edge_move,
        slice_sorted_move,
        PHASE2_MOVES,
        SOLVED_UD_EDGE,
        SOLVED_SLICE_SORTED,
    )
    prune_cornslice = _build_pruning_table(
        CORNER_PERM_SIZE,
        PHASE2_SLICE_SORTED_SIZE,
        corner_move,
        slice_sorted_move,
        PHASE2_MOVES,
        SOLVED_CORNER,
        SOLVED_SLICE_SORTED,
    )

    phase2_edge_merge = np.full((11880, 24), -1, dtype=np.int32)
    for u_edges in range(11880):
        u_state = set_u_edges(u_edges)
        for d_perm in range(24):
            d_state = set_d_edges((u_edges // 24) * 24 + d_perm)
            merged = [-1] * 12
            valid = True
            for position in range(8):
                if UR <= u_state.edge_perm[position] <= UB:
                    merged[position] = u_state.edge_perm[position]
                if DR <= d_state.edge_perm[position] <= DB:
                    if merged[position] != -1:
                        valid = False
                        break
                    merged[position] = d_state.edge_perm[position]
            if not valid:
                continue
            for position in range(8):
                if merged[position] == -1:
                    valid = False
                    break
            if not valid:
                continue
            merged[8:] = [FR, FL, BL, BR]
            phase2_edge_merge[u_edges, d_perm] = get_ud_edge_perm(
                CubeState(
                    corner_perm=tuple(range(8)),
                    corner_ori=(0,) * 8,
                    edge_perm=tuple(merged),
                    edge_ori=(0,) * 12,
                )
            )

    return SolverTables(
        twist_move=twist_move,
        flip_move=flip_move,
        slice_move=slice_move,
        corner_move=corner_move,
        u_edge_move=u_edge_move,
        d_edge_move=d_edge_move,
        ud_edge_move=ud_edge_move,
        slice_sorted_move=slice_sorted_move,
        phase2_edge_merge=phase2_edge_merge,
        prune_twist_slice=prune_twist_slice,
        prune_flip_slice=prune_flip_slice,
        prune_corner_slice=prune_corner_slice,
        prune_ud_edge_slice=prune_ud_edge_slice,
        prune_cornslice=prune_cornslice,
    )


def _save_tables(tables: SolverTables) -> None:
    ASSET_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        TABLE_FILE,
        twist_move=tables.twist_move,
        flip_move=tables.flip_move,
        slice_move=tables.slice_move,
        corner_move=tables.corner_move,
        u_edge_move=tables.u_edge_move,
        d_edge_move=tables.d_edge_move,
        ud_edge_move=tables.ud_edge_move,
        slice_sorted_move=tables.slice_sorted_move,
        phase2_edge_merge=tables.phase2_edge_merge,
        prune_twist_slice=tables.prune_twist_slice,
        prune_flip_slice=tables.prune_flip_slice,
        prune_corner_slice=tables.prune_corner_slice,
        prune_ud_edge_slice=tables.prune_ud_edge_slice,
        prune_cornslice=tables.prune_cornslice,
    )


def _load_tables() -> SolverTables:
    data = np.load(TABLE_FILE)
    required = {
        "twist_move",
        "flip_move",
        "slice_move",
        "corner_move",
        "u_edge_move",
        "d_edge_move",
        "ud_edge_move",
        "slice_sorted_move",
        "phase2_edge_merge",
        "prune_twist_slice",
        "prune_flip_slice",
        "prune_corner_slice",
        "prune_ud_edge_slice",
        "prune_cornslice",
    }
    if not required.issubset(set(data.files)):
        raise KeyError("cached table archive is missing required fields")
    return SolverTables(
        twist_move=data["twist_move"],
        flip_move=data["flip_move"],
        slice_move=data["slice_move"],
        corner_move=data["corner_move"],
        u_edge_move=data["u_edge_move"],
        d_edge_move=data["d_edge_move"],
        ud_edge_move=data["ud_edge_move"],
        slice_sorted_move=data["slice_sorted_move"],
        phase2_edge_merge=data["phase2_edge_merge"],
        prune_twist_slice=data["prune_twist_slice"],
        prune_flip_slice=data["prune_flip_slice"],
        prune_corner_slice=data["prune_corner_slice"],
        prune_ud_edge_slice=data["prune_ud_edge_slice"],
        prune_cornslice=data["prune_cornslice"],
    )


_TABLE_CACHE: SolverTables | None = None


def load_or_generate_tables(force_regenerate: bool = False) -> SolverTables:
    global _TABLE_CACHE
    if _TABLE_CACHE is not None and not force_regenerate:
        return _TABLE_CACHE
    if force_regenerate or not TABLE_FILE.exists():
        tables = _generate_tables()
        _save_tables(tables)
        _TABLE_CACHE = tables
        return tables
    try:
        _TABLE_CACHE = _load_tables()
    except KeyError:
        tables = _generate_tables()
        _save_tables(tables)
        _TABLE_CACHE = tables
    return _TABLE_CACHE


def generate_default_pruning_tables() -> None:
    started = perf_counter()
    load_or_generate_tables(force_regenerate=True)
    elapsed = perf_counter() - started
    print(f"Generated pruning tables in {elapsed:.2f}s: {TABLE_FILE}")


class TwoPhaseSolver:
    def __init__(self) -> None:
        self.tables = load_or_generate_tables()
        self.debug_stats: SolverDebugStats | None = None
        self._phase1_fail_cache: set[tuple[int, int, int, int, int]] = set()
        self._phase2_fail_cache: set[tuple[int, int, int, int, int]] = set()

    def solve(
        self,
        state: CubeState,
        cancel_token: Event | None = None,
        max_depth: int = 30,
        collect_debug: bool = False,
    ) -> list[SolutionStep]:
        if state.is_solved():
            return []
        self.debug_stats = SolverDebugStats() if collect_debug else None
        self._phase1_fail_cache.clear()
        self._phase2_fail_cache.clear()
        twist = get_twist(state)
        flip = get_flip(state)
        slice_coord = get_ud_slice(state)
        u_edges = get_u_edges(state)
        d_edges = get_d_edges(state)

        for phase1_depth in range(max(int(self.tables.prune_twist_slice[twist, slice_coord]), int(self.tables.prune_flip_slice[flip, slice_coord])), min(max_depth, 12) + 1):
            if self.debug_stats is not None:
                self.debug_stats.phase1_depth_attempts[phase1_depth] = (
                    self.debug_stats.phase1_depth_attempts.get(phase1_depth, 0) + 1
                )
            path: list[Move] = []
            result = self._search_phase1(
                state,
                twist,
                flip,
                slice_coord,
                u_edges,
                d_edges,
                path,
                phase1_depth,
                -1,
                cancel_token,
                max_depth,
            )
            if result is not None:
                return build_solution_steps(normalize_moves(result))
        raise ValueError("\u5728\u641c\u7d22\u6df1\u5ea6\u9650\u5236\u5185\u672a\u627e\u5230\u89e3\u6cd5\u3002")

    def _phase1_lower_bound(self, state: CubeState) -> int:
        twist = get_twist(state)
        flip = get_flip(state)
        slice_coord = get_ud_slice(state)
        return max(
            int(self.tables.prune_twist_slice[twist, slice_coord]),
            int(self.tables.prune_flip_slice[flip, slice_coord]),
        )

    def _phase2_lower_bound(self, state: CubeState) -> int:
        corner = get_corner_perm(state)
        slice_perm = get_slice_sorted(state)
        ud_edge = get_ud_edge_perm(state)
        return max(
            int(self.tables.prune_corner_slice[corner, slice_perm]),
            int(self.tables.prune_ud_edge_slice[ud_edge, slice_perm]),
        )

    def _search_phase1(
        self,
        state: CubeState,
        twist: int,
        flip: int,
        slice_coord: int,
        u_edges: int,
        d_edges: int,
        path: list[Move],
        depth_remaining: int,
        last_face_index: int,
        cancel_token: Event | None,
        max_depth: int,
    ) -> list[Move] | None:
        if cancel_token is not None and cancel_token.is_set():
            raise InterruptedError("\u6c42\u89e3\u5df2\u53d6\u6d88\u3002")
        if self.debug_stats is not None:
            self.debug_stats.phase1_nodes += 1

        lower_bound = max(
            int(self.tables.prune_twist_slice[twist, slice_coord]),
            int(self.tables.prune_flip_slice[flip, slice_coord]),
        )
        if lower_bound > depth_remaining:
            if self.debug_stats is not None:
                self.debug_stats.phase1_pruned += 1
            return None
        if depth_remaining == 0:
            if twist == SOLVED_TWIST and flip == SOLVED_FLIP and slice_coord == SOLVED_SLICE:
                if self.debug_stats is not None:
                    self.debug_stats.phase1_subgroup_hits += 1
                corner = get_corner_perm(state)
                slice_sorted = get_slice_sorted(state)
                slice_perm = slice_sorted % PHASE2_SLICE_SORTED_SIZE
                ud_edge = get_ud_edge_perm(state)
                phase2_limit = max_depth - len(path)
                phase2_lower = max(
                    int(self.tables.prune_corner_slice[corner, slice_perm]),
                    int(self.tables.prune_ud_edge_slice[ud_edge, slice_perm]),
                    int(self.tables.prune_cornslice[corner, slice_perm]),
                )
                for phase2_depth in range(phase2_lower, phase2_limit + 1):
                    if self.debug_stats is not None:
                        self.debug_stats.phase2_calls += 1
                        self.debug_stats.phase2_depth_attempts[phase2_depth] = (
                            self.debug_stats.phase2_depth_attempts.get(phase2_depth, 0) + 1
                        )
                    phase2 = self._search_phase2(corner, slice_perm, ud_edge, phase2_depth, -1, cancel_token)
                    if phase2 is not None:
                        return [*path, *phase2]
                if self.debug_stats is not None:
                    self.debug_stats.phase2_failures += 1
            return None

        subgroup_reached = twist == SOLVED_TWIST and flip == SOLVED_FLIP and slice_coord == SOLVED_SLICE
        for move in Move:
            face_index = FACE_TO_INDEX[move.face.value]
            if face_index == last_face_index or face_index == last_face_index - 3:
                continue
            if subgroup_reached and depth_remaining < 5 and move in PHASE2_MOVES:
                continue
            next_state = apply_move(state, move)
            next_twist = int(self.tables.twist_move[twist, int(move)])
            next_flip = int(self.tables.flip_move[flip, int(move)])
            next_slice = int(self.tables.slice_move[slice_coord, int(move)])
            next_u_edges = int(self.tables.u_edge_move[u_edges, int(move)])
            next_d_edges = int(self.tables.d_edge_move[d_edges, int(move)])
            path.append(move)
            result = self._search_phase1(
                next_state,
                next_twist,
                next_flip,
                next_slice,
                next_u_edges,
                next_d_edges,
                path,
                depth_remaining - 1,
                face_index,
                cancel_token,
                max_depth,
            )
            if result is not None:
                return result
            path.pop()
        return None

    def _search_phase2(
        self,
        corner: int,
        slice_perm: int,
        ud_edge: int,
        depth_remaining: int,
        last_face_index: int,
        cancel_token: Event | None,
    ) -> list[Move] | None:
        if cancel_token is not None and cancel_token.is_set():
            raise InterruptedError("\u6c42\u89e3\u5df2\u53d6\u6d88\u3002")
        if self.debug_stats is not None:
            self.debug_stats.phase2_nodes += 1

        lower_bound = max(
            int(self.tables.prune_corner_slice[corner, slice_perm]),
            int(self.tables.prune_ud_edge_slice[ud_edge, slice_perm]),
            int(self.tables.prune_cornslice[corner, slice_perm]),
        )
        if lower_bound > depth_remaining:
            if self.debug_stats is not None:
                self.debug_stats.phase2_pruned += 1
            return None
        cache_key = (corner, slice_perm, ud_edge, depth_remaining, last_face_index)
        if cache_key in self._phase2_fail_cache:
            return None
        if depth_remaining == 0:
            return [] if (
                corner == SOLVED_CORNER and slice_perm == SOLVED_SLICE_SORTED and ud_edge == SOLVED_UD_EDGE
            ) else None

        for move in PHASE2_MOVES:
            face_index = FACE_TO_INDEX[move.face.value]
            if face_index == last_face_index or face_index == last_face_index - 3:
                continue
            next_corner = int(self.tables.corner_move[corner, int(move)])
            next_slice = int(self.tables.slice_sorted_move[slice_perm, int(move)])
            next_ud_edge = int(self.tables.ud_edge_move[ud_edge, int(move)])
            result = self._search_phase2(
                next_corner,
                next_slice,
                next_ud_edge,
                depth_remaining - 1,
                face_index,
                cancel_token,
            )
            if result is not None:
                return [move, *result]
        self._phase2_fail_cache.add(cache_key)
        return None


def invert_solution(steps: list[SolutionStep]) -> list[Move]:
    return [inverse_move(step.move) for step in reversed(steps)]
