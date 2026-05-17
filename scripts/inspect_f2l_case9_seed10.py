from __future__ import annotations

from cube_solver.cube import apply_moves, random_scramble
from cube_solver.cross_solver import solve_cross
from cube_solver.domain import CubeState
from cube_solver.f2l_reference_port import _case9
from cube_solver.human_stage_splitter import build_playback_states
from cube_solver.reference_cube import ReferenceCube


def main() -> None:
    seed = 10
    scramble = random_scramble(length=25, seed=seed)
    state = apply_moves(CubeState.solved(), scramble)
    cross = solve_cross(state)
    after_cross = build_playback_states(state, cross.playback_notations)[-1]
    cube = ReferenceCube.from_cube_state(after_cross)
    print("scramble:", " ".join(move.notation for move in scramble))
    print("case9:", _case9(cube.copy()))
    print("trace cube:", cube.as_tuple())


if __name__ == "__main__":
    main()
