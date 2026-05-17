from __future__ import annotations

from cube_solver.cube import apply_moves, random_scramble
from cube_solver.cross_solver import solve_cross
from cube_solver.domain import CubeState
from cube_solver.human_stage_splitter import build_playback_states
from cube_solver.reference_cube import ReferenceCube


def mod(a: int, b: int) -> int:
    return (a % b + b) % b


def main() -> None:
    scramble = random_scramble(length=25, seed=10)
    state = apply_moves(CubeState.solved(), scramble)
    cross = solve_cross(state)
    after_cross = build_playback_states(state, cross.playback_notations)[-1]
    cube = ReferenceCube.from_cube_state(after_cross)

    location = -1
    if cube[4][8] == 5:
        location = 0
    elif cube[4][2] == 5:
        location = 1
    elif cube[4][0] == 5:
        location = 2
    elif cube[4][6] == 5:
        location = 3
    print("location", location)

    edge = -1
    oriented = False
    for candidate in range(4):
        if cube[candidate][5] == cube[location][2] and cube[(candidate + 1) % 4][3] == cube[(location + 1) % 4][0]:
            edge = candidate
            oriented = True
            break
        if cube[(candidate + 1) % 4][3] == cube[location][2] and cube[candidate][5] == cube[(location + 1) % 4][0]:
            edge = candidate
            oriented = False
            break
    print("top edge", edge, oriented)

    edge = -1
    oriented_flag = -1
    if cube[4][7] == cube[mod(location + 1, 4)][0] and cube[0][1] == cube[location][2]:
        edge, oriented_flag = 0, 1
    elif cube[4][7] == cube[location][2] and cube[0][1] == cube[mod(location + 1, 4)][0]:
        edge, oriented_flag = 0, 0
    elif cube[4][5] == cube[mod(location + 1, 4)][0] and cube[1][1] == cube[location][2]:
        edge, oriented_flag = 1, 1
    elif cube[4][5] == cube[location][2] and cube[1][1] == cube[mod(location + 1, 4)][0]:
        edge, oriented_flag = 1, 0
    elif cube[4][1] == cube[mod(location + 1, 4)][0] and cube[2][1] == cube[location][2]:
        edge, oriented_flag = 2, 1
    elif cube[4][1] == cube[location][2] and cube[2][1] == cube[mod(location + 1, 4)][0]:
        edge, oriented_flag = 2, 0
    elif cube[4][3] == cube[mod(location + 1, 4)][0] and cube[3][1] == cube[location][2]:
        edge, oriented_flag = 3, 1
    elif cube[4][3] == cube[location][2] and cube[3][1] == cube[mod(location + 1, 4)][0]:
        edge, oriented_flag = 3, 0
    print("relative edge", edge, oriented_flag)

    if edge != -1:
        blocked = cube[location][8] == cube[location][4] and cube[mod(location + 1, 4)][6] == cube[mod(location + 1, 4)][4]
        print("blocked", blocked)
        if blocked:
            for opening in range(4):
                open_ok = not (
                    cube[opening][8] == cube[opening][4]
                    and cube[mod(opening + 1, 4)][6] == cube[mod(opening + 1, 4)][4]
                )
                print("opening", opening, open_ok)
                if open_ok:
                    u = mod(location - opening, 4)
                    print("chosen opening", opening, "u", u)
                    break


if __name__ == "__main__":
    main()
