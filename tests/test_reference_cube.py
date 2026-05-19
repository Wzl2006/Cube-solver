from __future__ import annotations

from cube_solver.core.domain import CubeState
from cube_solver.core.playback import apply_playback_step, build_playback_steps
from cube_solver.solvers.reference_cube import ReferenceCube, cube_state_to_reference_faces


def _apply_playback(state: CubeState, notations: tuple[str, ...]) -> CubeState:
    current = state
    for step in build_playback_steps(notations):
        current = apply_playback_step(current, step)
    return current


def test_reference_cube_solved_centers_match_reference_color_order() -> None:
    faces = cube_state_to_reference_faces(CubeState.solved())

    assert tuple(face[4] for face in faces) == (0, 1, 2, 3, 4, 5)


def test_reference_cube_algorithm_matches_playback_for_basic_turns() -> None:
    state = CubeState.solved()
    cube = ReferenceCube.from_cube_state(state)

    cube.run_algorithm("R U R'")
    expected = _apply_playback(state, ("R", "U", "R'"))

    assert cube.to_cube_state() == expected


def test_reference_cube_algorithm_matches_playback_for_rotations_and_slices() -> None:
    state = CubeState.solved()
    cube = ReferenceCube.from_cube_state(state)

    cube.run_algorithm("y R U r' M E S x z")
    expected = _apply_playback(state, ("y", "R", "U", "r'", "M", "E", "S", "x", "z"))

    assert cube.to_cube_state() == expected
