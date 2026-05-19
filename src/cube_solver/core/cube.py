from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from math import comb
import random

from .domain import CubeState, Move


URF, UFL, ULB, UBR, DFR, DLF, DBL, DRB = range(8)
UR, UF, UL, UB, DR, DF, DL, DB, FR, FL, BL, BR = range(12)

UD_SLICE_EDGES = (FR, FL, BL, BR)
UD_EDGES = (UR, UF, UL, UB, DR, DF, DL, DB)


def rotate_left(values: list[int], left: int, right: int) -> None:
    first = values[left]
    for index in range(left, right):
        values[index] = values[index + 1]
    values[right] = first


def rotate_right(values: list[int], left: int, right: int) -> None:
    last = values[right]
    for index in range(right, left, -1):
        values[index] = values[index - 1]
    values[left] = last


@dataclass(frozen=True)
class CubieMove:
    corner_perm: tuple[int, ...]
    corner_ori: tuple[int, ...]
    edge_perm: tuple[int, ...]
    edge_ori: tuple[int, ...]


MOVE_CUBES: dict[str, CubieMove] = {
    "U": CubieMove(
        corner_perm=(UBR, URF, UFL, ULB, DFR, DLF, DBL, DRB),
        corner_ori=(0, 0, 0, 0, 0, 0, 0, 0),
        edge_perm=(UB, UR, UF, UL, DR, DF, DL, DB, FR, FL, BL, BR),
        edge_ori=(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
    ),
    "R": CubieMove(
        corner_perm=(DFR, UFL, ULB, URF, DRB, DLF, DBL, UBR),
        corner_ori=(2, 0, 0, 1, 1, 0, 0, 2),
        edge_perm=(FR, UF, UL, UB, BR, DF, DL, DB, DR, FL, BL, UR),
        edge_ori=(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
    ),
    "F": CubieMove(
        corner_perm=(UFL, DLF, ULB, UBR, URF, DFR, DBL, DRB),
        corner_ori=(1, 2, 0, 0, 2, 1, 0, 0),
        edge_perm=(UR, FL, UL, UB, DR, FR, DL, DB, UF, DF, BL, BR),
        edge_ori=(0, 1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0),
    ),
    "D": CubieMove(
        corner_perm=(URF, UFL, ULB, UBR, DLF, DBL, DRB, DFR),
        corner_ori=(0, 0, 0, 0, 0, 0, 0, 0),
        edge_perm=(UR, UF, UL, UB, DF, DL, DB, DR, FR, FL, BL, BR),
        edge_ori=(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
    ),
    "L": CubieMove(
        corner_perm=(URF, ULB, DBL, UBR, DFR, UFL, DLF, DRB),
        corner_ori=(0, 1, 2, 0, 0, 2, 1, 0),
        edge_perm=(UR, UF, BL, UB, DR, DF, FL, DB, FR, UL, DL, BR),
        edge_ori=(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
    ),
    "B": CubieMove(
        corner_perm=(URF, UFL, UBR, DRB, DFR, DLF, ULB, DBL),
        corner_ori=(0, 0, 1, 2, 0, 0, 2, 1),
        edge_perm=(UR, UF, UL, BR, DR, DF, DL, BL, FR, FL, UB, DB),
        edge_ori=(0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1),
    ),
}


def multiply(state: CubeState, move_cube: CubieMove) -> CubeState:
    corner_perm = [0] * 8
    corner_ori = [0] * 8
    edge_perm = [0] * 12
    edge_ori = [0] * 12

    for index in range(8):
        source = move_cube.corner_perm[index]
        corner_perm[index] = state.corner_perm[source]
        corner_ori[index] = (state.corner_ori[source] + move_cube.corner_ori[index]) % 3

    for index in range(12):
        source = move_cube.edge_perm[index]
        edge_perm[index] = state.edge_perm[source]
        edge_ori[index] = (state.edge_ori[source] + move_cube.edge_ori[index]) % 2

    return CubeState(tuple(corner_perm), tuple(corner_ori), tuple(edge_perm), tuple(edge_ori))


@lru_cache(maxsize=None)
def move_state(move: Move) -> CubeState:
    face = move.face.value
    state = CubeState.solved()
    for _ in range(move.turns):
        state = multiply(state, MOVE_CUBES[face])
    return state


def apply_move(state: CubeState, move: Move) -> CubeState:
    move_cube_state = move_state(move)
    return multiply(
        state,
        CubieMove(
            corner_perm=move_cube_state.corner_perm,
            corner_ori=move_cube_state.corner_ori,
            edge_perm=move_cube_state.edge_perm,
            edge_ori=move_cube_state.edge_ori,
        ),
    )


def apply_moves(state: CubeState, moves: list[Move]) -> CubeState:
    current = state
    for move in moves:
        current = apply_move(current, move)
    return current


def inverse_move(move: Move) -> Move:
    base = (int(move) // 3) * 3
    offset = int(move) % 3
    if offset == 0:
        return Move(base + 2)
    if offset == 1:
        return move
    return Move(base)


def quarter_turns(move: Move) -> int:
    offset = int(move) % 3
    if offset == 0:
        return 1
    if offset == 1:
        return 2
    return 3


def move_from_quarter_turns(face: str, turns: int) -> Move | None:
    normalized = turns % 4
    if normalized == 0:
        return None
    face_index = ("U", "R", "F", "D", "L", "B").index(face)
    base = face_index * 3
    if normalized == 1:
        return Move(base)
    if normalized == 2:
        return Move(base + 1)
    return Move(base + 2)


def normalize_moves(moves: list[Move]) -> list[Move]:
    stack: list[Move] = []
    for move in moves:
        if stack and stack[-1].face == move.face:
            previous = stack.pop()
            merged = move_from_quarter_turns(move.face.value, quarter_turns(previous) + quarter_turns(move))
            if merged is not None:
                stack.append(merged)
            continue
        stack.append(move)
    return stack


def parse_scramble(text: str) -> list[Move]:
    tokens = text.replace("\n", " ").replace("\t", " ").split()
    moves: list[Move] = []
    move_lookup = {move.notation: move for move in Move}
    for token in tokens:
        normalized = token.strip().upper()
        if normalized not in move_lookup:
            raise ValueError(f"非法打乱记号: {token}")
        moves.append(move_lookup[normalized])
    return normalize_moves(moves)


def random_scramble(length: int = 25, seed: int | None = None) -> list[Move]:
    rng = random.Random(seed)
    moves: list[Move] = []
    last_face = -1
    for _ in range(length):
        candidates = [move for move in Move if move.face.value != last_face]
        move = rng.choice(candidates)
        moves.append(move)
        last_face = move.face.value
    return moves


def permutation_parity(values: tuple[int, ...] | list[int]) -> int:
    parity = 0
    seq = list(values)
    for left in range(len(seq)):
        for right in range(left + 1, len(seq)):
            if seq[left] > seq[right]:
                parity ^= 1
    return parity


def get_twist(state: CubeState) -> int:
    value = 0
    for index in range(7):
        value = 3 * value + state.corner_ori[index]
    return value


def set_twist(index: int) -> CubeState:
    corner_ori = [0] * 8
    total = 0
    for position in range(6, -1, -1):
        corner_ori[position] = index % 3
        total += corner_ori[position]
        index //= 3
    corner_ori[7] = (-total) % 3
    return CubeState(
        corner_perm=tuple(range(8)),
        corner_ori=tuple(corner_ori),
        edge_perm=tuple(range(12)),
        edge_ori=(0,) * 12,
    )


def get_flip(state: CubeState) -> int:
    value = 0
    for index in range(11):
        value = 2 * value + state.edge_ori[index]
    return value


def set_flip(index: int) -> CubeState:
    edge_ori = [0] * 12
    total = 0
    for position in range(10, -1, -1):
        edge_ori[position] = index % 2
        total += edge_ori[position]
        index //= 2
    edge_ori[11] = (-total) % 2
    return CubeState(
        corner_perm=tuple(range(8)),
        corner_ori=(0,) * 8,
        edge_perm=tuple(range(12)),
        edge_ori=tuple(edge_ori),
    )


def get_ud_slice(state: CubeState) -> int:
    location = 0
    count = 0
    for position in range(BR, UR - 1, -1):
        if FR <= state.edge_perm[position] <= BR:
            location += comb(11 - position, count + 1)
            count += 1
    return location


def set_ud_slice(index: int) -> CubeState:
    edge_perm = [-1] * 12
    slice_edges = list(UD_SLICE_EDGES)
    other_edges = list(UD_EDGES)

    remaining = 4
    for position in range(12):
        if index - comb(11 - position, remaining) >= 0:
            edge_perm[position] = slice_edges[4 - remaining]
            index -= comb(11 - position, remaining)
            remaining -= 1
        if edge_perm[position] == -1:
            edge_perm[position] = other_edges.pop(0)

    return CubeState(
        corner_perm=tuple(range(8)),
        corner_ori=(0,) * 8,
        edge_perm=tuple(edge_perm),
        edge_ori=(0,) * 12,
    )


def get_slice_sorted(state: CubeState) -> int:
    location = 0
    count = 0
    edge4 = [0] * 4
    for position in range(BR, UR - 1, -1):
        if FR <= state.edge_perm[position] <= BR:
            location += comb(11 - position, count + 1)
            edge4[3 - count] = state.edge_perm[position]
            count += 1

    permutation = 0
    for right in range(3, 0, -1):
        rotations = 0
        while edge4[right] != right + 8:
            rotate_left(edge4, 0, right)
            rotations += 1
        permutation = (right + 1) * permutation + rotations
    return 24 * location + permutation


def set_slice_sorted(index: int) -> CubeState:
    slice_edges = [FR, FL, BL, BR]
    other_edges = list(UD_EDGES)
    permutation = index % 24
    location = index // 24
    edge_perm = [-1] * 12

    right = 1
    while right < 4:
        rotations = permutation % (right + 1)
        permutation //= right + 1
        while rotations > 0:
            rotate_right(slice_edges, 0, right)
            rotations -= 1
        right += 1

    remaining = 4
    for position in range(12):
        if location - comb(11 - position, remaining) >= 0:
            edge_perm[position] = slice_edges[4 - remaining]
            location -= comb(11 - position, remaining)
            remaining -= 1
        if edge_perm[position] == -1:
            edge_perm[position] = other_edges.pop(0)

    return CubeState(
        corner_perm=tuple(range(8)),
        corner_ori=(0,) * 8,
        edge_perm=tuple(edge_perm),
        edge_ori=(0,) * 12,
    )


def get_u_edges(state: CubeState) -> int:
    location = 0
    count = 0
    edge4 = [0] * 4
    edge_perm = list(state.edge_perm)
    for _ in range(4):
        rotate_right(edge_perm, 0, 11)
    for position in range(BR, UR - 1, -1):
        if UR <= edge_perm[position] <= UB:
            location += comb(11 - position, count + 1)
            edge4[3 - count] = edge_perm[position]
            count += 1

    permutation = 0
    for right in range(3, 0, -1):
        rotations = 0
        while edge4[right] != right:
            rotate_left(edge4, 0, right)
            rotations += 1
        permutation = (right + 1) * permutation + rotations
    return 24 * location + permutation


def set_u_edges(index: int) -> CubeState:
    slice_edges = [UR, UF, UL, UB]
    other_edges = [DR, DF, DL, DB, FR, FL, BL, BR]
    permutation = index % 24
    location = index // 24
    edge_perm = [-1] * 12

    right = 1
    while right < 4:
        rotations = permutation % (right + 1)
        permutation //= right + 1
        while rotations > 0:
            rotate_right(slice_edges, 0, right)
            rotations -= 1
        right += 1

    remaining = 4
    for position in range(12):
        if location - comb(11 - position, remaining) >= 0:
            edge_perm[position] = slice_edges[4 - remaining]
            location -= comb(11 - position, remaining)
            remaining -= 1
        if edge_perm[position] == -1:
            edge_perm[position] = other_edges.pop(0)
    for _ in range(4):
        rotate_left(edge_perm, 0, 11)

    return CubeState(
        corner_perm=tuple(range(8)),
        corner_ori=(0,) * 8,
        edge_perm=tuple(edge_perm),
        edge_ori=(0,) * 12,
    )


def get_d_edges(state: CubeState) -> int:
    location = 0
    count = 0
    edge4 = [0] * 4
    edge_perm = list(state.edge_perm)
    for _ in range(4):
        rotate_right(edge_perm, 0, 11)
    for position in range(BR, UR - 1, -1):
        if DR <= edge_perm[position] <= DB:
            location += comb(11 - position, count + 1)
            edge4[3 - count] = edge_perm[position]
            count += 1

    permutation = 0
    for right in range(3, 0, -1):
        rotations = 0
        while edge4[right] != right + 4:
            rotate_left(edge4, 0, right)
            rotations += 1
        permutation = (right + 1) * permutation + rotations
    return 24 * location + permutation


def set_d_edges(index: int) -> CubeState:
    slice_edges = [DR, DF, DL, DB]
    other_edges = [FR, FL, BL, BR, UR, UF, UL, UB]
    permutation = index % 24
    location = index // 24
    edge_perm = [-1] * 12

    right = 1
    while right < 4:
        rotations = permutation % (right + 1)
        permutation //= right + 1
        while rotations > 0:
            rotate_right(slice_edges, 0, right)
            rotations -= 1
        right += 1

    remaining = 4
    for position in range(12):
        if location - comb(11 - position, remaining) >= 0:
            edge_perm[position] = slice_edges[4 - remaining]
            location -= comb(11 - position, remaining)
            remaining -= 1
        if edge_perm[position] == -1:
            edge_perm[position] = other_edges.pop(0)
    for _ in range(4):
        rotate_left(edge_perm, 0, 11)

    return CubeState(
        corner_perm=tuple(range(8)),
        corner_ori=(0,) * 8,
        edge_perm=tuple(edge_perm),
        edge_ori=(0,) * 12,
    )


def get_corner_perm(state: CubeState) -> int:
    return perm_to_index(list(state.corner_perm))


def set_corner_perm(index: int) -> CubeState:
    return CubeState(
        corner_perm=tuple(index_to_perm(index, 8)),
        corner_ori=(0,) * 8,
        edge_perm=tuple(range(12)),
        edge_ori=(0,) * 12,
    )


def get_ud_edge_perm(state: CubeState) -> int:
    return perm_to_index(list(state.edge_perm[:8]))


def set_ud_edge_perm(index: int) -> CubeState:
    edge_perm = list(range(12))
    perm = index_to_perm(index, 8)
    edge_perm[:8] = perm
    return CubeState(
        corner_perm=tuple(range(8)),
        corner_ori=(0,) * 8,
        edge_perm=tuple(edge_perm),
        edge_ori=(0,) * 12,
    )


def perm_to_index(values: list[int]) -> int:
    result = 0
    pool = list(range(len(values)))
    for index, value in enumerate(values):
        digit = pool.index(value)
        result = result * (len(values) - index) + digit
        pool.pop(digit)
    return result


def index_to_perm(index: int, size: int) -> list[int]:
    digits = [0] * size
    for offset in range(1, size + 1):
        digits[size - offset] = index % offset
        index //= offset
    pool = list(range(size))
    perm = []
    for digit in digits:
        perm.append(pool.pop(digit))
    return perm
