from __future__ import annotations

from cube_solver.cube import apply_moves, random_scramble
from cube_solver.cross_solver import solve_cross
from cube_solver.domain import CubeState
from cube_solver.human_stage_splitter import build_playback_states
from cube_solver.reference_cube import B, D, F, L, R, U, ReferenceCube


def mod(a: int, b: int) -> int:
    return (a % b + b) % b


def main() -> None:
    scramble = random_scramble(length=25, seed=10)
    state = apply_moves(CubeState.solved(), scramble)
    cross = solve_cross(state)
    after_cross = build_playback_states(state, cross.playback_notations)[-1]
    cube = ReferenceCube.from_cube_state(after_cross)

    location = -1
    for index in range(4):
        if cube[mod(index - 1, 4)][8] == 5:
            location = index
            break
    print("location", location)
    if location == -1:
        return

    d_lookup = {0: 0, 1: 2, 2: 8, 3: 6}
    d = d_lookup[location]
    print("d", d)
    print("corner colors", cube[mod(location - 1, 4)][8], cube[location][6], cube[D][d])

    edge = -1
    oriented = None
    checks = (
        ("U7/F1", cube[U][7], cube[F][1], cube[location][6], cube[D][d], 0),
        ("U5/R1", cube[U][5], cube[R][1], cube[location][6], cube[D][d], 1),
        ("U1/B1", cube[U][1], cube[B][1], cube[location][6], cube[D][d], 2),
        ("U3/L1", cube[U][3], cube[L][1], cube[location][6], cube[D][d], 3),
    )
    for label, up_color, side_color, corner_color, down_color, candidate in checks:
        print(label, up_color, side_color, corner_color, down_color)
        if up_color == corner_color and side_color == down_color:
            edge = candidate
            oriented = True
            break
        if up_color == down_color and side_color == corner_color:
            edge = candidate
            oriented = False
            break
    print("top edge", edge, oriented)

    e_edge = -1
    e_oriented = None
    for candidate in range(4):
        left_color = cube[candidate][3]
        right_color = cube[mod(candidate - 1, 4)][5]
        print("E", candidate, left_color, right_color, cube[location][6], cube[D][d])
        if left_color == cube[location][6] and right_color == cube[D][d]:
            e_edge = candidate
            e_oriented = True
            break
        if left_color == cube[D][d] and right_color == cube[location][6]:
            e_edge = candidate
            e_oriented = False
            break
    print("e edge", e_edge, e_oriented)


if __name__ == "__main__":
    main()
