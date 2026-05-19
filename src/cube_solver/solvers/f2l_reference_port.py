from __future__ import annotations

from dataclasses import dataclass

from ..core.domain import CubeState
from ..human.actions import extract_move_notations
from ..human.stage_splitter import is_f2l_solved
from .reference_cube import B, D, F, L, R, U, ReferenceCube, normalize_reference_cube_orientation


SIDE_MOVE_NAMES = ("F", "R", "B", "L")
FACE_MOVE_NAMES = {
    U: "U",
    D: "D",
}

CASE7_TOP_EDGE_RULES = {
    0: (
        ((F, 2), (L, 1), (U, 8), (U, 3), 3, True),
        ((F, 2), (B, 1), (U, 8), (U, 1), 2, True),
        ((F, 2), (R, 1), (U, 8), (U, 5), 1, True),
        ((F, 2), (U, 3), (U, 8), (L, 1), 3, False),
        ((F, 2), (U, 1), (U, 8), (B, 1), 2, False),
        ((F, 2), (U, 5), (U, 8), (R, 1), 1, False),
    ),
    1: (
        ((R, 2), (F, 1), (U, 2), (U, 7), 3, True),
        ((R, 2), (L, 1), (U, 2), (U, 3), 2, True),
        ((R, 2), (B, 1), (U, 2), (U, 1), 1, True),
        ((R, 2), (U, 7), (U, 2), (F, 1), 3, False),
        ((R, 2), (U, 3), (U, 2), (L, 1), 2, False),
        ((R, 2), (U, 1), (U, 2), (B, 1), 1, False),
    ),
    2: (
        ((B, 2), (R, 1), (U, 0), (U, 5), 3, True),
        ((B, 2), (F, 1), (U, 0), (U, 7), 2, True),
        ((B, 2), (L, 1), (U, 0), (U, 3), 1, True),
        ((B, 2), (U, 5), (U, 0), (R, 1), 3, False),
        ((B, 2), (U, 7), (U, 0), (F, 1), 2, False),
        ((B, 2), (U, 3), (U, 0), (L, 1), 1, False),
    ),
    3: (
        ((L, 2), (B, 1), (U, 6), (U, 1), 3, True),
        ((L, 2), (R, 1), (U, 6), (U, 5), 2, True),
        ((L, 2), (F, 1), (U, 6), (U, 7), 1, True),
        ((L, 2), (U, 1), (U, 6), (B, 1), 3, False),
        ((L, 2), (U, 5), (U, 6), (R, 1), 2, False),
        ((L, 2), (U, 7), (U, 6), (F, 1), 1, False),
    ),
}

CASE8_TOP_EDGE_RULES = {
    0: (
        ((F, 0), (L, 1), (U, 6), (U, 3), 3, True),
        ((F, 0), (B, 1), (U, 6), (U, 1), 2, True),
        ((F, 0), (R, 1), (U, 6), (U, 5), 1, True),
        ((F, 0), (U, 3), (U, 6), (L, 1), 3, False),
        ((F, 0), (U, 1), (U, 6), (B, 1), 2, False),
        ((F, 0), (U, 5), (U, 6), (R, 1), 1, False),
    ),
    1: (
        ((R, 0), (F, 1), (U, 8), (U, 7), 3, True),
        ((R, 0), (L, 1), (U, 8), (U, 3), 2, True),
        ((R, 0), (B, 1), (U, 8), (U, 1), 1, True),
        ((R, 0), (U, 7), (U, 8), (F, 1), 3, False),
        ((R, 0), (U, 3), (U, 8), (L, 1), 2, False),
        ((R, 0), (U, 1), (U, 8), (B, 1), 1, False),
    ),
    2: (
        ((B, 0), (R, 1), (U, 2), (U, 5), 3, True),
        ((B, 0), (F, 1), (U, 2), (U, 7), 2, True),
        ((B, 0), (L, 1), (U, 2), (U, 3), 1, True),
        ((B, 0), (U, 5), (U, 2), (R, 1), 3, False),
        ((B, 0), (U, 7), (U, 2), (F, 1), 2, False),
        ((B, 0), (U, 3), (U, 2), (L, 1), 1, False),
    ),
    3: (
        ((L, 0), (B, 1), (U, 0), (U, 1), 3, True),
        ((L, 0), (R, 1), (U, 0), (U, 5), 2, True),
        ((L, 0), (F, 1), (U, 0), (U, 7), 1, True),
        ((L, 0), (U, 1), (U, 0), (B, 1), 3, False),
        ((L, 0), (U, 5), (U, 0), (R, 1), 2, False),
        ((L, 0), (U, 7), (U, 0), (F, 1), 1, False),
    ),
}

CASE7_SIDE_SCAN_TARGETS = {
    0: ((F, 2), (U, 8)),
    1: ((R, 2), (U, 2)),
    2: ((B, 2), (U, 0)),
    3: ((L, 2), (U, 6)),
}

CASE8_SIDE_SCAN_TARGETS = {
    0: ((F, 0), (U, 6)),
    1: ((R, 0), (U, 8)),
    2: ((B, 0), (U, 2)),
    3: ((L, 0), (U, 0)),
}


@dataclass(frozen=True)
class ReferenceF2LResult:
    playback_notations: tuple[str, ...]
    algorithm_text: str
    solves: bool
    case_trace: tuple[str, ...]
    case_steps: tuple[tuple[str, ...], ...] = ()
    orientation_fix: tuple[str, ...] = ()


def _mod(a: int, b: int) -> int:
    return (a % b + b) % b


def _append(parts: list[str], text: str | None) -> bool:
    if text is None:
        return False
    if text:
        parts.append(text)
    return True


def _normalized_notations(text: str) -> tuple[str, ...]:
    return extract_move_notations(text)


def _move_side(cube: ReferenceCube, side: int, times: int, parts: list[str]) -> None:
    cube.move_index(side, times)
    normalized = times % 4
    if normalized == 0:
        return
    suffix = ""
    if normalized == 2:
        suffix = "2"
    elif normalized == 3:
        suffix = "'"
    parts.append(f"{SIDE_MOVE_NAMES[side]}{suffix}")


def _move_face(cube: ReferenceCube, face: int, times: int, parts: list[str]) -> None:
    cube.move_index(face, times)
    normalized = times % 4
    if normalized == 0:
        return
    suffix = ""
    if normalized == 2:
        suffix = "2"
    elif normalized == 3:
        suffix = "'"
    parts.append(f"{FACE_MOVE_NAMES[face]}{suffix}")


def _run_algorithm(cube: ReferenceCube, algorithm: str, parts: list[str] | None = None) -> None:
    cube.run_algorithm(algorithm)
    if parts is not None:
        parts.extend(_normalized_notations(algorithm))


def _apply_goal_d_turn(cube: ReferenceCube, goal: int, parts: list[str]) -> None:
    if goal == 1:
        _run_algorithm(cube, "d", parts)
    elif goal == 2:
        _run_algorithm(cube, "d2", parts)
    elif goal == 3:
        _run_algorithm(cube, "d'", parts)


def _apply_u_turn(cube: ReferenceCube, turns: int, parts: list[str]) -> None:
    if turns % 4:
        _move_face(cube, U, turns, parts)


def _apply_y_turn(cube: ReferenceCube, turns: int, parts: list[str]) -> None:
    turns %= 4
    if turns == 1:
        _run_algorithm(cube, "y", parts)
    elif turns == 2:
        _run_algorithm(cube, "y2", parts)
    elif turns == 3:
        _run_algorithm(cube, "y'", parts)


def _extend_case(parts: list[str], algorithm_text: str | None) -> bool:
    if algorithm_text is None:
        return False
    parts.extend(_normalized_notations(algorithm_text))
    return True


def _try_d_opening(cube: ReferenceCube, trigger_index: int, options: tuple[tuple[int, str], ...], parts: list[str]) -> None:
    if cube[D][trigger_index] != 5:
        return
    for index, notation in options:
        if cube[D][index] != 5:
            _run_algorithm(cube, notation, parts)
            return


def _match_top_edge_rule(
    cube: ReferenceCube,
    rules: dict[int, tuple[tuple[tuple[int, int], tuple[int, int], tuple[int, int], tuple[int, int], int, bool], ...]],
    location: int,
) -> tuple[int, bool]:
    for left, right, upper_left, upper_right, edge, oriented in rules[location]:
        if cube[left[0]][left[1]] == cube[right[0]][right[1]] and cube[upper_left[0]][upper_left[1]] == cube[upper_right[0]][upper_right[1]]:
            return edge, oriented
    return -1, False


def _scan_side_ring_edge(
    cube: ReferenceCube,
    targets: dict[int, tuple[tuple[int, int], tuple[int, int]]],
    location: int,
) -> tuple[int, bool]:
    target_a, target_b = targets[location]
    target_a_value = cube[target_a[0]][target_a[1]]
    target_b_value = cube[target_b[0]][target_b[1]]
    for candidate in range(4):
        if cube[candidate][5] == target_a_value and cube[_mod(candidate + 1, 4)][3] == target_b_value:
            return candidate, True
        if cube[candidate][5] == target_b_value and cube[_mod(candidate + 1, 4)][3] == target_a_value:
            return candidate, False
    return -1, False


def _case1(cube: ReferenceCube) -> str | None:
    parts: list[str] = []
    location = -1
    goal = -1

    if cube[L][2] == 5 and cube[F][0] == cube[F][1] and cube[U][6] == cube[U][7]:
        location = 0
        goal = _mod(cube[U][6] - cube[F][4], 4)
    elif cube[F][2] == 5 and cube[R][0] == cube[R][1] and cube[U][8] == cube[U][5]:
        location = 1
        goal = _mod(cube[U][8] - cube[R][4], 4)
    elif cube[R][2] == 5 and cube[B][0] == cube[B][1] and cube[U][2] == cube[U][1]:
        location = 2
        goal = _mod(cube[U][2] - cube[B][4], 4)
    elif cube[B][2] == 5 and cube[L][0] == cube[L][1] and cube[U][0] == cube[U][3]:
        location = 3
        goal = _mod(cube[U][0] - cube[L][4], 4)

    if location == -1:
        return None

    if goal in (0, 1):
        side = (location + goal + 1) % 4
        _move_side(cube, side, 1, parts)
        if goal == 0:
            cube.move_index(U, 3)
            parts.append("U'")
        else:
            cube.move_index(U, 2)
            parts.append("U2")
        _move_side(cube, side, 3, parts)
    else:
        base = (location + goal) % 4
        if goal == 2:
            cube.move_index(U, 1)
            parts.append("U")
        if base == 0:
            _run_algorithm(cube, "R' F R F'", parts)
        elif base == 1:
            _run_algorithm(cube, "B' R B R'", parts)
        elif base == 2:
            _run_algorithm(cube, "L' B L B'", parts)
        else:
            _run_algorithm(cube, "F' L F L'", parts)
    return " ".join(parts)


def _case2(cube: ReferenceCube) -> str | None:
    parts: list[str] = []
    location = -1
    goal = -1

    if cube[R][0] == 5 and cube[F][2] == cube[F][1] and cube[U][8] == cube[U][7]:
        location = 0
        goal = _mod(cube[F][4] - cube[U][8], 4)
    elif cube[B][0] == 5 and cube[R][2] == cube[R][1] and cube[U][2] == cube[U][5]:
        location = 1
        goal = _mod(cube[R][4] - cube[U][2], 4)
    elif cube[L][0] == 5 and cube[B][2] == cube[B][1] and cube[U][0] == cube[U][1]:
        location = 2
        goal = _mod(cube[B][4] - cube[U][0], 4)
    elif cube[F][0] == 5 and cube[L][2] == cube[L][1] and cube[U][6] == cube[U][3]:
        location = 3
        goal = _mod(cube[L][4] - cube[U][6], 4)

    if location == -1:
        return None

    if goal in (0, 1):
        side = _mod(location - goal - 1, 4)
        _move_side(cube, side, 3, parts)
        if goal == 0:
            cube.move_index(U, 1)
            parts.append("U")
        else:
            cube.move_index(U, 2)
            parts.append("U2")
        _move_side(cube, side, 1, parts)
    else:
        base = _mod(location - goal, 4)
        if goal == 2:
            cube.move_index(U, 3)
            parts.append("U'")
        cube.move_index(_mod(base - 1, 4), 1)
        cube.move_index(base, 3)
        cube.move_index(_mod(base - 1, 4), 3)
        cube.move_index(base, 1)
        if base == 0:
            parts.extend(_normalized_notations("L F' L' F"))
        elif base == 1:
            parts.extend(_normalized_notations("F R' F' R"))
        elif base == 2:
            parts.extend(_normalized_notations("R B' R' B"))
        else:
            parts.extend(_normalized_notations("B L' B' L"))
    return " ".join(parts)


def _case4(cube: ReferenceCube) -> str | None:
    parts: list[str] = []
    location = -1
    if cube[D][2] == 5 and cube[F][5] == cube[F][8] and cube[R][3] == cube[R][6] and cube[F][5] != cube[F][4]:
        location = 0
    elif cube[D][8] == 5 and cube[R][5] == cube[R][8] and cube[B][3] == cube[B][6] and cube[R][5] != cube[R][4]:
        location = 1
    elif cube[D][6] == 5 and cube[B][5] == cube[B][8] and cube[L][3] == cube[L][6] and cube[B][5] != cube[B][4]:
        location = 2
    elif cube[D][0] == 5 and cube[L][5] == cube[L][8] and cube[F][3] == cube[F][6] and cube[L][5] != cube[L][4]:
        location = 3

    if location == -1:
        return None

    if location == 0:
        _run_algorithm(cube, "R U R'", parts)
        if not _extend_case(parts, _case1(cube)):
            return None
        return " ".join(parts)
    if location == 1:
        _run_algorithm(cube, "R' U' R", parts)
        if not _extend_case(parts, _case2(cube)):
            return None
        return " ".join(parts)
    if location == 2:
        _run_algorithm(cube, "L U L'", parts)
        if not _extend_case(parts, _case1(cube)):
            return None
        return " ".join(parts)
    _run_algorithm(cube, "L' U' L", parts)
    if not _extend_case(parts, _case2(cube)):
        return None
    return " ".join(parts)


def _case5(cube: ReferenceCube) -> str | None:
    parts: list[str] = []
    goal = -1
    if cube[L][2] == 5 and cube[F][0] == cube[U][7] and cube[U][6] == cube[F][1]:
        goal = _mod(cube[F][4] - cube[U][7], 4)
    elif cube[F][2] == 5 and cube[R][0] == cube[U][5] and cube[U][8] == cube[R][1]:
        _run_algorithm(cube, "y", parts)
        goal = _mod(cube[F][4] - cube[U][7], 4)
    elif cube[R][2] == 5 and cube[B][0] == cube[U][1] and cube[U][2] == cube[B][1]:
        _run_algorithm(cube, "y2", parts)
        goal = _mod(cube[F][4] - cube[U][7], 4)
    elif cube[B][2] == 5 and cube[L][0] == cube[U][3] and cube[U][0] == cube[L][1]:
        _run_algorithm(cube, "y'", parts)
        goal = _mod(cube[F][4] - cube[U][7], 4)

    if goal == -1:
        return None

    _apply_goal_d_turn(cube, goal, parts)
    _run_algorithm(cube, "L U2 L2 U' L2 U' L'", parts)
    return " ".join(parts)


def _case6(cube: ReferenceCube) -> str | None:
    parts: list[str] = []
    goal = -1
    if cube[R][0] == 5 and cube[F][1] == cube[U][8] and cube[U][7] == cube[F][2]:
        goal = _mod(cube[F][4] - cube[U][7], 4)
    elif cube[B][0] == 5 and cube[R][1] == cube[U][2] and cube[U][5] == cube[R][2]:
        _run_algorithm(cube, "y", parts)
        goal = _mod(cube[F][4] - cube[U][7], 4)
    elif cube[L][0] == 5 and cube[B][1] == cube[U][0] and cube[U][1] == cube[B][2]:
        _run_algorithm(cube, "y2", parts)
        goal = _mod(cube[F][4] - cube[U][7], 4)
    elif cube[F][0] == 5 and cube[L][1] == cube[U][6] and cube[U][3] == cube[L][2]:
        _run_algorithm(cube, "y'", parts)
        goal = _mod(cube[F][4] - cube[U][7], 4)

    if goal == -1:
        return None

    _apply_goal_d_turn(cube, goal, parts)
    _run_algorithm(cube, "R' U2 R2 U R2 U R", parts)
    return " ".join(parts)


def _case3(cube: ReferenceCube) -> str | None:
    parts: list[str] = []
    found = False

    if cube[D][2] == 5 and (cube[F][8] != cube[F][5] or cube[R][6] != cube[R][3]):
        found = True
    elif cube[D][8] == 5 and (cube[R][8] != cube[R][5] or cube[B][6] != cube[B][3]):
        _run_algorithm(cube, "y", parts)
        found = True
    elif cube[D][6] == 5 and (cube[B][8] != cube[B][5] or cube[L][6] != cube[L][3]):
        _run_algorithm(cube, "y2", parts)
        found = True
    elif cube[D][0] == 5 and (cube[L][8] != cube[L][5] or cube[F][6] != cube[F][3]):
        _run_algorithm(cube, "y'", parts)
        found = True

    if not found:
        return None

    edge = -1
    if cube[R][5] == cube[F][8] and cube[B][3] == cube[R][6]:
        edge = 1
    elif cube[B][5] == cube[F][8] and cube[L][3] == cube[R][6]:
        edge = 2
    elif cube[L][5] == cube[F][8] and cube[F][3] == cube[R][6]:
        edge = 3

    if edge != -1:
        _move_face(cube, D, edge, parts)
        _move_side(cube, (edge + 1) % 4, 1, parts)
        _move_face(cube, U, 1, parts)
        _move_side(cube, (edge + 1) % 4, 3, parts)
        _move_face(cube, D, 4 - edge, parts)
        if not _extend_case(parts, _case1(cube)):
            return None
        return " ".join(parts)

    if cube[F][5] == cube[R][6] and cube[R][3] == cube[F][8]:
        edge = 0
    elif cube[R][5] == cube[R][6] and cube[B][3] == cube[F][8]:
        edge = 1
    elif cube[B][5] == cube[R][6] and cube[L][3] == cube[F][8]:
        edge = 2
    elif cube[L][5] == cube[R][6] and cube[F][3] == cube[F][8]:
        edge = 3

    if edge != -1:
        if edge == 0:
            _run_algorithm(cube, "R U R'", parts)
            if not _extend_case(parts, _case5(cube)):
                return None
            return " ".join(parts)
        if edge == 1:
            _run_algorithm(cube, "R2 U2 R2 U2 R2", parts)
            if cube[F][8] == cube[F][4]:
                return " ".join(parts)
            if not _extend_case(parts, _case4(cube)):
                return None
            return " ".join(parts)
        if edge == 2:
            _run_algorithm(cube, "D2 B' U' B D2", parts)
            if not _extend_case(parts, _case6(cube)):
                return None
            return " ".join(parts)
        _run_algorithm(cube, "F2 U2 F2 U2 F2", parts)
        if cube[F][8] == cube[F][4]:
            return " ".join(parts)
        if not _extend_case(parts, _case4(cube)):
            return None
        return " ".join(parts)

    if cube[F][1] == cube[F][8] and cube[U][7] == cube[R][6]:
        _run_algorithm(cube, "U R U' R'", parts)
        if not _extend_case(parts, _case2(cube)):
            return None
        return " ".join(parts)
    if cube[L][1] == cube[F][8] and cube[U][3] == cube[R][6]:
        _run_algorithm(cube, "R U' R'", parts)
        if not _extend_case(parts, _case2(cube)):
            return None
        return " ".join(parts)
    if cube[B][1] == cube[F][8] and cube[U][1] == cube[R][6]:
        _run_algorithm(cube, "U' R U' R'", parts)
        if not _extend_case(parts, _case2(cube)):
            return None
        return " ".join(parts)
    if cube[R][1] == cube[F][8] and cube[U][5] == cube[R][6]:
        _run_algorithm(cube, "U2 R U' R'", parts)
        if not _extend_case(parts, _case2(cube)):
            return None
        return " ".join(parts)

    if cube[F][1] == cube[R][6] and cube[U][7] == cube[F][8]:
        _run_algorithm(cube, "U2 F' U F", parts)
        if not _extend_case(parts, _case1(cube)):
            return None
        return " ".join(parts)
    if cube[L][1] == cube[R][6] and cube[U][3] == cube[F][8]:
        _run_algorithm(cube, "U F' U F", parts)
        if not _extend_case(parts, _case1(cube)):
            return None
        return " ".join(parts)
    if cube[B][1] == cube[R][6] and cube[U][1] == cube[F][8]:
        _run_algorithm(cube, "F' U F", parts)
        if not _extend_case(parts, _case1(cube)):
            return None
        return " ".join(parts)
    if cube[R][1] == cube[R][6] and cube[U][5] == cube[F][8]:
        _run_algorithm(cube, "U' F' U F", parts)
        if not _extend_case(parts, _case1(cube)):
            return None
        return " ".join(parts)

    return None


def _case10(cube: ReferenceCube) -> str | None:
    parts: list[str] = []
    location = next((index for index in range(4) if cube[(index + 1) % 4][6] == 5), -1)
    if location == -1:
        return None

    d_lookup = {0: 2, 1: 8, 2: 6, 3: 0}
    d = d_lookup[location]

    edge = -1
    oriented = False
    if cube[U][7] == cube[location][8] and cube[F][1] == cube[D][d]:
        oriented, edge = True, 0
    elif cube[U][7] == cube[D][d] and cube[F][1] == cube[location][8]:
        oriented, edge = False, 0
    elif cube[U][5] == cube[location][8] and cube[R][1] == cube[D][d]:
        oriented, edge = True, 1
    elif cube[U][5] == cube[D][d] and cube[R][1] == cube[location][8]:
        oriented, edge = False, 1
    elif cube[U][1] == cube[location][8] and cube[B][1] == cube[D][d]:
        oriented, edge = True, 2
    elif cube[U][1] == cube[D][d] and cube[B][1] == cube[location][8]:
        oriented, edge = False, 2
    elif cube[U][3] == cube[location][8] and cube[L][1] == cube[D][d]:
        oriented, edge = True, 3
    elif cube[U][3] == cube[D][d] and cube[L][1] == cube[location][8]:
        oriented, edge = False, 3

    if edge != -1 and oriented:
        turns = _mod(edge - location, 4)
        _move_face(cube, U, turns, parts)
        if location == 0:
            _run_algorithm(cube, "R U R' U'", parts)
        elif location == 1:
            _run_algorithm(cube, "B U B'", parts)
        elif location == 2:
            _run_algorithm(cube, "L U L' U", parts)
        else:
            _run_algorithm(cube, "F U F' U2", parts)
        if not _extend_case(parts, _case2(cube)):
            return None
        return " ".join(parts)

    if edge != -1 and not oriented:
        turns = _mod(edge - location + 2, 4)
        _move_face(cube, U, turns, parts)
        if location == 0:
            _run_algorithm(cube, "R U2 R' U2", parts)
        elif location == 1:
            _run_algorithm(cube, "B U2 B' U'", parts)
        elif location == 2:
            _run_algorithm(cube, "L U2 L'", parts)
        else:
            _run_algorithm(cube, "F U2 F' U", parts)
        if not _extend_case(parts, _case7(cube)):
            return None
        return " ".join(parts)

    for edge in range(4):
        if cube[edge][5] == cube[location][8] and cube[(edge + 1) % 4][3] == cube[D][d]:
            oriented = True
            break
        if cube[edge][5] == cube[D][d] and cube[(edge + 1) % 4][3] == cube[location][8]:
            oriented = False
            break
    else:
        return None

    if edge == location:
        if location == 0:
            _run_algorithm(cube, "F' U F U", parts)
        elif location == 1:
            _run_algorithm(cube, "R' U R U", parts)
        elif location == 2:
            _run_algorithm(cube, "B' U B U", parts)
        else:
            _run_algorithm(cube, "L' U L U", parts)
        if not _extend_case(parts, _case7(cube)):
            return None
        return " ".join(parts)

    if oriented:
        if location == 0:
            _run_algorithm(cube, "F' U' F", parts)
        elif location == 1:
            _run_algorithm(cube, "R' U' R", parts)
        elif location == 2:
            _run_algorithm(cube, "B' U' B", parts)
        else:
            _run_algorithm(cube, "L' U' L", parts)
        if not _extend_case(parts, _case9(cube)):
            return None
        return " ".join(parts)

    if location == 0:
        _run_algorithm(cube, "R U R' U' R U R'", parts)
    elif location == 1:
        _run_algorithm(cube, "B U B' U' B U B'", parts)
    elif location == 2:
        _run_algorithm(cube, "L U L' U' L U L'", parts)
    else:
        _run_algorithm(cube, "F U F' U' F U F'", parts)
    if not _extend_case(parts, _case3(cube)):
        return None
    return " ".join(parts)


def _case11(cube: ReferenceCube) -> str | None:
    parts: list[str] = []
    location = next((index for index in range(4) if cube[_mod(index - 1, 4)][8] == 5), -1)
    if location == -1:
        return None

    d_lookup = {0: 0, 1: 2, 2: 8, 3: 6}
    d = d_lookup[location]

    edge = -1
    oriented = False
    if cube[U][7] == cube[location][6] and cube[F][1] == cube[D][d]:
        oriented, edge = True, 0
    elif cube[U][7] == cube[D][d] and cube[F][1] == cube[location][6]:
        oriented, edge = False, 0
    elif cube[U][5] == cube[location][6] and cube[R][1] == cube[D][d]:
        oriented, edge = True, 1
    elif cube[U][5] == cube[D][d] and cube[R][1] == cube[location][6]:
        oriented, edge = False, 1
    elif cube[U][1] == cube[location][6] and cube[B][1] == cube[D][d]:
        oriented, edge = True, 2
    elif cube[U][1] == cube[D][d] and cube[B][1] == cube[location][6]:
        oriented, edge = False, 2
    elif cube[U][3] == cube[location][6] and cube[L][1] == cube[D][d]:
        oriented, edge = True, 3
    elif cube[U][3] == cube[D][d] and cube[L][1] == cube[location][6]:
        oriented, edge = False, 3

    if edge != -1 and oriented:
        turns = _mod(edge - location, 4)
        _move_face(cube, U, turns, parts)
        if location == 0:
            _run_algorithm(cube, "L' U' L", parts)
        elif location == 1:
            _run_algorithm(cube, "F' U' F", parts)
        elif location == 2:
            _run_algorithm(cube, "R' U' R", parts)
        else:
            _run_algorithm(cube, "B' U' B", parts)
        if not _extend_case(parts, _case1(cube)):
            return None
        return " ".join(parts)

    if edge != -1 and not oriented:
        turns = _mod(edge - location + 2, 4)
        _move_face(cube, U, turns, parts)
        if location == 0:
            _run_algorithm(cube, "L' U2 L", parts)
        elif location == 1:
            _run_algorithm(cube, "F' U2 F", parts)
        elif location == 2:
            _run_algorithm(cube, "R' U2 R", parts)
        else:
            _run_algorithm(cube, "B' U2 B", parts)
        if not _extend_case(parts, _case8(cube)):
            return None
        return " ".join(parts)

    for edge in range(4):
        if cube[edge][3] == cube[location][6] and cube[_mod(edge - 1, 4)][5] == cube[D][d]:
            oriented = True
            break
        if cube[edge][3] == cube[D][d] and cube[_mod(edge - 1, 4)][5] == cube[location][6]:
            oriented = False
            break
    else:
        return None

    if edge == location:
        if location == 0:
            _run_algorithm(cube, "F U' F'", parts)
        elif location == 1:
            _run_algorithm(cube, "R U' R'", parts)
        elif location == 2:
            _run_algorithm(cube, "B U' B'", parts)
        else:
            _run_algorithm(cube, "L U' L'", parts)
        if not _extend_case(parts, _case8(cube)):
            return None
        return " ".join(parts)

    if oriented:
        if location == 0:
            _run_algorithm(cube, "F U F'", parts)
        elif location == 1:
            _run_algorithm(cube, "R U R'", parts)
        elif location == 2:
            _run_algorithm(cube, "B U B'", parts)
        else:
            _run_algorithm(cube, "L U L'", parts)
        if not _extend_case(parts, _case9(cube)):
            return None
        return " ".join(parts)

    if location == 0:
        _run_algorithm(cube, "L' U' L U L' U' L", parts)
    elif location == 1:
        _run_algorithm(cube, "F' U' F U F' U' F", parts)
    elif location == 2:
        _run_algorithm(cube, "R' U' R U R' U' R", parts)
    else:
        _run_algorithm(cube, "B' U' B U B' U' B", parts)
    if not _extend_case(parts, _case3(cube)):
        return None
    return " ".join(parts)


def _case7(cube: ReferenceCube) -> str | None:
    parts: list[str] = []
    location = -1
    if cube[R][0] == 5 and not ((cube[F][1] == cube[U][8] and cube[F][2] == cube[U][7]) or (cube[F][1] == cube[U][7] and cube[F][2] == cube[U][8])):
        location = 0
    elif cube[B][0] == 5 and not ((cube[R][1] == cube[U][2] and cube[R][2] == cube[U][5]) or (cube[R][1] == cube[U][5] and cube[R][2] == cube[U][2])):
        location = 1
    elif cube[L][0] == 5 and not ((cube[B][1] == cube[U][0] and cube[B][2] == cube[U][1]) or (cube[B][1] == cube[U][1] and cube[B][2] == cube[U][0])):
        location = 2
    elif cube[F][0] == 5 and not ((cube[L][1] == cube[U][6] and cube[L][2] == cube[U][3]) or (cube[L][1] == cube[U][3] and cube[L][2] == cube[U][6])):
        location = 3
    if location == -1:
        return None

    edge, oriented = _match_top_edge_rule(cube, CASE7_TOP_EDGE_RULES, location)

    if edge in (2, 3) and oriented:
        if location == 0:
            _try_d_opening(cube, 8, ((2, "d"), (0, "d2"), (6, "d'")), parts)
            _run_algorithm(cube, "R' U' R" if edge == 3 else "R' U2 R", parts)
            if not _extend_case(parts, _case2(cube)):
                return None
            return " ".join(parts)
        if location == 1:
            _try_d_opening(cube, 6, ((8, "d"), (2, "d2"), (0, "d'")), parts)
            _run_algorithm(cube, "B' U' B" if edge == 3 else "B' U2 B", parts)
            if not _extend_case(parts, _case2(cube)):
                return None
            return " ".join(parts)
        if location == 2:
            _try_d_opening(cube, 0, ((6, "d"), (8, "d2"), (2, "d'")), parts)
            _run_algorithm(cube, "L' U' L" if edge == 3 else "L' U2 L", parts)
            if not _extend_case(parts, _case2(cube)):
                return None
            return " ".join(parts)
        _try_d_opening(cube, 2, ((8, "d'"), (6, "d2"), (0, "d")), parts)
        _run_algorithm(cube, "F' U' F" if edge == 3 else "F' U2 F", parts)
        if not _extend_case(parts, _case2(cube)):
            return None
        return " ".join(parts)

    if edge == 1 and oriented:
        if location == 0:
            _try_d_opening(cube, 0, ((6, "d"), (8, "d2"), (2, "d'")), parts)
            _run_algorithm(cube, "F U' F'", parts)
            if cube[D][8] == 5:
                _run_algorithm(cube, "d2", parts)
            _run_algorithm(cube, "R' U2 R", parts)
            if not _extend_case(parts, _case2(cube)):
                return None
            return " ".join(parts)
        if location == 1:
            _try_d_opening(cube, 2, ((0, "d"), (6, "d2"), (8, "d'")), parts)
            _run_algorithm(cube, "R U' R'", parts)
            if cube[D][6] == 5:
                _run_algorithm(cube, "d2", parts)
            _run_algorithm(cube, "B' U2 B", parts)
            if not _extend_case(parts, _case2(cube)):
                return None
            return " ".join(parts)
        if location == 2:
            _try_d_opening(cube, 8, ((2, "d"), (0, "d2"), (6, "d'")), parts)
            _run_algorithm(cube, "B U' B'", parts)
            if cube[D][0] == 5:
                _run_algorithm(cube, "d2", parts)
            _run_algorithm(cube, "L' U2 L", parts)
            if not _extend_case(parts, _case2(cube)):
                return None
            return " ".join(parts)
        _try_d_opening(cube, 6, ((8, "d"), (2, "d2"), (0, "d'")), parts)
        _run_algorithm(cube, "L U' L'", parts)
        if cube[D][2] == 5:
            _run_algorithm(cube, "d2", parts)
        _run_algorithm(cube, "F' U2 F", parts)
        if not _extend_case(parts, _case2(cube)):
            return None
        return " ".join(parts)

    if edge != -1 and not oriented:
        goal = _mod(cube[location][2] - cube[location][4], 4)
        if edge == 1:
            mapping = {2: "d", 3: "", 0: "d'", 1: "d2"}
            if mapping[goal]:
                _run_algorithm(cube, mapping[goal], parts)
            if location == 0:
                _run_algorithm(cube, "F U' F' U F U F'", parts)
            elif location == 1:
                _run_algorithm(cube, "R U' R' U R U R'", parts)
            elif location == 2:
                _run_algorithm(cube, "B U' B' U B U B'", parts)
            else:
                _run_algorithm(cube, "L U' L' U L U L'", parts)
            if cube[location][3] == cube[location][4]:
                return " ".join(parts)
            if not _extend_case(parts, _case4(cube)):
                return None
            return " ".join(parts)
        if edge == 2:
            mapping = {0: "", 3: "d", 2: "d2", 1: "d'"}
            if mapping[goal]:
                _run_algorithm(cube, mapping[goal], parts)
            if location == 0:
                _run_algorithm(cube, "R U R'", parts)
            elif location == 1:
                _run_algorithm(cube, "B U B'", parts)
            elif location == 2:
                _run_algorithm(cube, "L U L'", parts)
            else:
                _run_algorithm(cube, "F U F'", parts)
            return " ".join(parts)
        if edge == 3:
            mapping = {1: "", 0: "d", 3: "d2", 2: "d'"}
            if mapping[goal]:
                _run_algorithm(cube, mapping[goal], parts)
            if location == 0:
                _run_algorithm(cube, "R' U R d' R U R'", parts)
            elif location == 1:
                _run_algorithm(cube, "B' U B d' B U B'", parts)
            elif location == 2:
                _run_algorithm(cube, "L' U L d' L U L'", parts)
            else:
                _run_algorithm(cube, "F' U F d' F U F'", parts)
            return " ".join(parts)

    edge, oriented = _scan_side_ring_edge(cube, CASE7_SIDE_SCAN_TARGETS, location)

    if edge != -1 and oriented:
        if edge == 1:
            _run_algorithm(cube, "y", parts)
            location = _mod(location - 1, 4)
        elif edge == 2:
            _run_algorithm(cube, "y2", parts)
            location = _mod(location - 2, 4)
        elif edge == 3:
            _run_algorithm(cube, "y'", parts)
            location = _mod(location + 1, 4)

        if location == 0:
            _run_algorithm(cube, "U'", parts)
        elif location == 2:
            _run_algorithm(cube, "U", parts)
        elif location == 3:
            _run_algorithm(cube, "U2", parts)

        _run_algorithm(cube, "R U2 R' U", parts)
        if not _extend_case(parts, _case7(cube)):
            return None
        return " ".join(parts)

    if edge != -1 and not oriented:
        if edge == 1:
            _run_algorithm(cube, "y", parts)
            location = _mod(location - 1, 4)
        elif edge == 2:
            _run_algorithm(cube, "y2", parts)
            location = _mod(location - 2, 4)
        elif edge == 3:
            _run_algorithm(cube, "y'", parts)
            location = _mod(location - 3, 4)

        if location == 2:
            _run_algorithm(cube, "U'", parts)
        elif location == 0:
            _run_algorithm(cube, "U", parts)
        elif location == 1:
            _run_algorithm(cube, "U2", parts)

        _run_algorithm(cube, "R U R' U2", parts)
        if not _extend_case(parts, _case7(cube)):
            return None
        return " ".join(parts)

    return None


def _case8(cube: ReferenceCube) -> str | None:
    parts: list[str] = []
    location = -1
    if cube[L][2] == 5 and not ((cube[F][1] == cube[U][7] and cube[F][0] == cube[U][7]) or (cube[F][1] == cube[U][7] and cube[F][0] == cube[U][6])):
        location = 0
    elif cube[F][2] == 5 and not ((cube[R][1] == cube[U][8] and cube[R][0] == cube[U][5]) or (cube[R][1] == cube[U][5] and cube[R][0] == cube[U][8])):
        location = 1
    elif cube[R][2] == 5 and not ((cube[B][1] == cube[U][2] and cube[B][0] == cube[U][1]) or (cube[B][1] == cube[U][1] and cube[B][0] == cube[U][2])):
        location = 2
    elif cube[B][2] == 5 and not ((cube[L][1] == cube[U][0] and cube[L][0] == cube[U][3]) or (cube[L][1] == cube[U][3] and cube[L][0] == cube[U][0])):
        location = 3
    if location == -1:
        return None

    edge, oriented = _match_top_edge_rule(cube, CASE8_TOP_EDGE_RULES, location)

    if edge in (1, 2) and oriented:
        if location == 0:
            _try_d_opening(cube, 6, ((8, "d"), (2, "d2"), (0, "d'")), parts)
            _run_algorithm(cube, "L U L'" if edge == 1 else "L U2 L'", parts)
            if not _extend_case(parts, _case1(cube)):
                return None
            return " ".join(parts)
        if location == 1:
            _try_d_opening(cube, 0, ((6, "d"), (8, "d2"), (2, "d'")), parts)
            _run_algorithm(cube, "F U F'" if edge == 1 else "F U2 F'", parts)
            if not _extend_case(parts, _case1(cube)):
                return None
            return " ".join(parts)
        if location == 2:
            _try_d_opening(cube, 2, ((0, "d"), (6, "d2"), (8, "d'")), parts)
            _run_algorithm(cube, "R U R'" if edge == 1 else "R U2 R'", parts)
            if not _extend_case(parts, _case1(cube)):
                return None
            return " ".join(parts)
        _try_d_opening(cube, 8, ((2, "d"), (0, "d2"), (6, "d'")), parts)
        _run_algorithm(cube, "B U B'" if edge == 1 else "B U2 B'", parts)
        if not _extend_case(parts, _case1(cube)):
            return None
        return " ".join(parts)

    if edge == 3 and oriented:
        if location == 0:
            _try_d_opening(cube, 2, ((0, "d"), (6, "d2"), (8, "d'")), parts)
            _run_algorithm(cube, "F' U F", parts)
            if cube[D][6] == 5:
                _run_algorithm(cube, "d2", parts)
            _run_algorithm(cube, "L U2 L'", parts)
            if not _extend_case(parts, _case1(cube)):
                return None
            return " ".join(parts)
        if location == 1:
            _try_d_opening(cube, 8, ((2, "d"), (0, "d2"), (6, "d'")), parts)
            _run_algorithm(cube, "R' U R", parts)
            if cube[D][0] == 5:
                _run_algorithm(cube, "d2", parts)
            _run_algorithm(cube, "F U2 F'", parts)
            if not _extend_case(parts, _case1(cube)):
                return None
            return " ".join(parts)
        if location == 2:
            _try_d_opening(cube, 6, ((8, "d"), (2, "d2"), (0, "d'")), parts)
            _run_algorithm(cube, "B' U B", parts)
            if cube[D][2] == 5:
                _run_algorithm(cube, "d2", parts)
            _run_algorithm(cube, "R U2 R'", parts)
            if not _extend_case(parts, _case1(cube)):
                return None
            return " ".join(parts)
        _try_d_opening(cube, 0, ((6, "d"), (8, "d2"), (2, "d'")), parts)
        _run_algorithm(cube, "L' U L", parts)
        if cube[D][8] == 5:
            _run_algorithm(cube, "d2", parts)
        _run_algorithm(cube, "B U2 B'", parts)
        if not _extend_case(parts, _case1(cube)):
            return None
        return " ".join(parts)

    if edge != -1 and not oriented:
        goal = _mod(cube[location][0] - cube[location][4], 4)
        if edge == 3:
            mapping = {2: "d'", 1: "", 0: "d", 3: "d2"}
            if mapping[goal]:
                _run_algorithm(cube, mapping[goal], parts)
            if location == 0:
                _run_algorithm(cube, "F' U F U' F' U' F", parts)
            elif location == 1:
                _run_algorithm(cube, "R' U R U' R' U' R", parts)
            elif location == 2:
                _run_algorithm(cube, "B' U B U' B' U' B", parts)
            else:
                _run_algorithm(cube, "L' U L U' L' U' L", parts)
            return " ".join(parts)
        if edge == 2:
            mapping = {0: "", 1: "d'", 2: "d2", 3: "d"}
            if mapping[goal]:
                _run_algorithm(cube, mapping[goal], parts)
            if location == 0:
                _run_algorithm(cube, "L' U' L", parts)
            elif location == 1:
                _run_algorithm(cube, "F' U' F", parts)
            elif location == 2:
                _run_algorithm(cube, "R' U' R", parts)
            else:
                _run_algorithm(cube, "B' U' B", parts)
            return " ".join(parts)
        if edge == 1:
            mapping = {3: "", 0: "d'", 1: "d2", 2: "d"}
            if mapping[goal]:
                _run_algorithm(cube, mapping[goal], parts)
            if location == 0:
                _run_algorithm(cube, "L U' L' d L' U' L", parts)
            elif location == 1:
                _run_algorithm(cube, "F U' F' d F' U' F", parts)
            elif location == 2:
                _run_algorithm(cube, "R U' R' d R' U' R", parts)
            else:
                _run_algorithm(cube, "B U' B' d B' U' B", parts)
            return " ".join(parts)

    edge, oriented = _scan_side_ring_edge(cube, CASE8_SIDE_SCAN_TARGETS, location)

    if edge != -1 and oriented:
        if edge == 0:
            _run_algorithm(cube, "y", parts)
            location = _mod(location - 1, 4)
        elif edge == 1:
            _run_algorithm(cube, "y2", parts)
            location = _mod(location + 2, 4)
        elif edge == 2:
            _run_algorithm(cube, "y'", parts)
            location = _mod(location + 1, 4)

        if location == 2:
            _run_algorithm(cube, "U'", parts)
        elif location == 0:
            _run_algorithm(cube, "U", parts)
        elif location == 1:
            _run_algorithm(cube, "U2", parts)

        if cube[L][5] == cube[L][4]:
            _run_algorithm(cube, "L' U2 L U' L' U' L", parts)
            return " ".join(parts)

        _run_algorithm(cube, "L' U2 L y'", parts)
        if not _extend_case(parts, _case8(cube)):
            return None
        return " ".join(parts)

    if edge != -1 and not oriented:
        if edge == 0:
            _run_algorithm(cube, "y", parts)
            location = _mod(location - 1, 4)
        elif edge == 1:
            _run_algorithm(cube, "y2", parts)
            location = _mod(location - 2, 4)
        elif edge == 2:
            _run_algorithm(cube, "y'", parts)
            location = _mod(location - 3, 4)

        if location == 3:
            _run_algorithm(cube, "U'", parts)
        elif location == 0:
            pass
        elif location == 1:
            _run_algorithm(cube, "U", parts)
        elif location == 2:
            _run_algorithm(cube, "U2", parts)

        _run_algorithm(cube, "L' U' L", parts)
        if not _extend_case(parts, _case3(cube)):
            return None
        return " ".join(parts)

    return None


def _case9(cube: ReferenceCube) -> str | None:
    parts: list[str] = []
    location = -1
    if cube[U][8] == 5:
        location = 0
    elif cube[U][2] == 5:
        location = 1
    elif cube[U][0] == 5:
        location = 2
    elif cube[U][6] == 5:
        location = 3
    if location == -1:
        return None

    edge = -1
    oriented = False
    for edge in range(4):
        if cube[edge][5] == cube[location][2] and cube[_mod(edge + 1, 4)][3] == cube[_mod(location + 1, 4)][0]:
            oriented = True
            break
        if cube[_mod(edge + 1, 4)][3] == cube[location][2] and cube[edge][5] == cube[_mod(location + 1, 4)][0]:
            oriented = False
            break
    else:
        edge = -1

    if edge != -1 and oriented:
        turns = _mod(location - edge, 4)
        _apply_u_turn(cube, turns, parts)
        _move_side(cube, edge, 3, parts)
        _move_face(cube, U, 1, parts)
        _move_side(cube, edge, 1, parts)
        if not _extend_case(parts, _case1(cube)):
            return None
        return " ".join(parts)

    if edge != -1 and not oriented and cube[edge][5] == cube[edge][4]:
        _apply_y_turn(cube, edge, parts)
        _apply_u_turn(cube, _mod(location - edge, 4), parts)
        _run_algorithm(cube, "R U R' U' R U R' U' R U R'", parts)
        return " ".join(parts)

    if edge != -1 and not oriented:
        _apply_y_turn(cube, edge, parts)
        turns = _mod(location - edge, 4)
        if turns == 2:
            _run_algorithm(cube, "U", parts)
        elif turns == 3:
            _run_algorithm(cube, "U2", parts)
        elif turns == 0:
            _run_algorithm(cube, "U'", parts)
        _run_algorithm(cube, "R U R' U R U' R'", parts)
        if not _extend_case(parts, _case7(cube)):
            return None
        return " ".join(parts)

    edge = -1
    oriented_flag = 0
    if cube[U][7] == cube[_mod(location + 1, 4)][0] and cube[F][1] == cube[location][2]:
        edge, oriented_flag = 0, 1
    elif cube[U][7] == cube[location][2] and cube[F][1] == cube[_mod(location + 1, 4)][0]:
        edge, oriented_flag = 0, 0
    elif cube[U][5] == cube[_mod(location + 1, 4)][0] and cube[R][1] == cube[location][2]:
        edge, oriented_flag = 1, 1
    elif cube[U][5] == cube[location][2] and cube[R][1] == cube[_mod(location + 1, 4)][0]:
        edge, oriented_flag = 1, 0
    elif cube[U][1] == cube[_mod(location + 1, 4)][0] and cube[B][1] == cube[location][2]:
        edge, oriented_flag = 2, 1
    elif cube[U][1] == cube[location][2] and cube[B][1] == cube[_mod(location + 1, 4)][0]:
        edge, oriented_flag = 2, 0
    elif cube[U][3] == cube[_mod(location + 1, 4)][0] and cube[L][1] == cube[location][2]:
        edge, oriented_flag = 3, 1
    elif cube[U][3] == cube[location][2] and cube[L][1] == cube[_mod(location + 1, 4)][0]:
        edge, oriented_flag = 3, 0

    if edge == -1:
        return None

    if cube[location][8] == cube[location][4] and cube[_mod(location + 1, 4)][6] == cube[_mod(location + 1, 4)][4]:
        for opening in range(4):
            if not (cube[opening][8] == cube[opening][4] and cube[_mod(opening + 1, 4)][6] == cube[_mod(opening + 1, 4)][4]):
                u_turns = _mod(location - opening, 4)
                _apply_y_turn(cube, opening, parts)
                location = _mod(location - opening, 4)
                edge = _mod(edge - opening, 4)
                _apply_u_turn(cube, u_turns, parts)
                location = _mod(location - u_turns, 4)
                edge = _mod(edge - u_turns, 4)
                break
    else:
        _apply_y_turn(cube, location, parts)
        edge = _mod(edge - location, 4)
        location = 0

    if oriented_flag:
        if edge == 0:
            _run_algorithm(cube, "F' U2 F U", parts)
            if not _extend_case(parts, _case8(cube)):
                return None
            return " ".join(parts)
        if edge == 1:
            _run_algorithm(cube, "R U' R' U", parts)
            if not _extend_case(parts, _case7(cube)):
                return None
            return " ".join(parts)
        if edge == 2:
            _run_algorithm(cube, "F' U F U", parts)
            if not _extend_case(parts, _case8(cube)):
                return None
            return " ".join(parts)
        _run_algorithm(cube, "R U' R' U", parts)
        if not _extend_case(parts, _case7(cube)):
            return None
        return " ".join(parts)

    if edge == 0:
        _run_algorithm(cube, "F' U2 F U", parts)
        if not _extend_case(parts, _case8(cube)):
            return None
        return " ".join(parts)
    if edge == 1:
        _run_algorithm(cube, "R U' R' U", parts)
        if not _extend_case(parts, _case7(cube)):
            return None
        return " ".join(parts)
    if edge == 2:
        _run_algorithm(cube, "F' U F U", parts)
        if not _extend_case(parts, _case8(cube)):
            return None
        return " ".join(parts)
    _run_algorithm(cube, "R U' R' U", parts)
    if not _extend_case(parts, _case7(cube)):
        return None
    return " ".join(parts)


REFERENCE_CASES = (
    ("case1", _case1),
    ("case2", _case2),
    ("case4", _case4),
    ("case5", _case5),
    ("case6", _case6),
    ("case10", _case10),
    ("case11", _case11),
    ("case7", _case7),
    ("case8", _case8),
    ("case9", _case9),
    ("case3", _case3),
)


def solve_f2l_reference_partial(state: CubeState, *, normalize_orientation: bool = False) -> ReferenceF2LResult:
    cube = ReferenceCube.from_cube_state(state)
    if is_f2l_solved(state):
        return ReferenceF2LResult((), "F2L 已完成。", True, ("skip",), ())
    if not (
        cube[D][1] == 5
        and cube[F][7] == cube[F][4]
        and cube[D][3] == 5
        and cube[L][7] == cube[L][4]
        and cube[D][5] == 5
        and cube[R][7] == cube[R][4]
        and cube[D][7] == 5
        and cube[B][7] == cube[B][4]
    ):
        return ReferenceF2LResult((), "Cross 未完成，无法进入参考式 F2L。", False, ("cross-not-solved",))

    all_notations: list[str] = []
    trace: list[str] = []
    case_steps: list[tuple[str, ...]] = []

    for _ in range(4):
        current_state = cube.to_cube_state()
        if is_f2l_solved(current_state):
            break
        matched = False
        for case_name, case_func in REFERENCE_CASES:
            algorithm_text = case_func(cube)
            if algorithm_text is None:
                continue
            notations = _normalized_notations(algorithm_text)
            all_notations.extend(notations)
            trace.append(case_name)
            case_steps.append(notations)
            matched = True
            break
        if not matched:
            break

    orientation_fix: tuple[str, ...] = ()
    if normalize_orientation:
        cube, orientation_fix = normalize_reference_cube_orientation(cube)
        if orientation_fix:
            all_notations.extend(orientation_fix)
            if case_steps:
                case_steps[-1] = (*case_steps[-1], *orientation_fix)
            else:
                case_steps.append(orientation_fix)
    solved = is_f2l_solved(cube.to_cube_state())
    algorithm_text = " ".join(all_notations) if all_notations else "F2L 未找到可执行参考 case。"
    if solved and all_notations:
        algorithm_text = "\n".join(
            f"Step {index}. {notation}" for index, notation in enumerate(all_notations, start=1)
        )
    return ReferenceF2LResult(
        tuple(all_notations),
        algorithm_text,
        solved,
        tuple(trace) if trace else ("no-match",),
        tuple(case_steps),
        orientation_fix,
    )
