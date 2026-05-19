from __future__ import annotations

from cube_solver.core.cube import apply_moves, parse_scramble
from cube_solver.core.domain import CubeState
from cube_solver.core.playback import apply_playback_step, build_playback_steps
from cube_solver.human.stage_splitter import is_f2l_solved
from cube_solver.solvers.cross import solve_cross
from cube_solver.solvers.f2l_reference_port import solve_f2l_reference_partial


def _apply(state: CubeState, notations: tuple[str, ...]) -> CubeState:
    current = state
    for step in build_playback_steps(notations):
        current = apply_playback_step(current, step)
    return current


def test_reference_f2l_partial_reports_skip_for_solved_state() -> None:
    result = solve_f2l_reference_partial(CubeState.solved())

    assert result.solves
    assert result.playback_notations == ()
    assert result.case_trace == ("skip",)


def test_reference_f2l_partial_rejects_state_without_cross() -> None:
    state = _apply(CubeState.solved(), ("F",))

    result = solve_f2l_reference_partial(state)

    assert not result.solves
    assert result.case_trace == ("cross-not-solved",)


def test_reference_f2l_partial_handles_reference_case1_setup() -> None:
    state = _apply(CubeState.solved(), ("R", "U", "R'"))

    result = solve_f2l_reference_partial(state)
    final_state = _apply(state, result.playback_notations)

    assert result.playback_notations
    assert result.case_trace != ("no-match",)
    assert is_f2l_solved(final_state)


def test_reference_f2l_partial_handles_reference_case7_probe_sample() -> None:
    state = apply_moves(CubeState.solved(), parse_scramble("R U2 R2 F R F' U2 R' F R F' U R U' R'"))
    cross = solve_cross(state)
    assert cross.solves
    after_cross = _apply(state, cross.playback_notations)

    result = solve_f2l_reference_partial(after_cross)
    final_state = _apply(after_cross, result.playback_notations)

    assert result.solves
    assert "case7" in result.case_trace
    assert is_f2l_solved(final_state)


def test_reference_f2l_partial_reports_trace_for_unfinished_edge_case() -> None:
    scrambles = (
        "R2 F2 U' L2 D B2 R' U2 F D' L B' U R2 F' D2",
        "B U2 R' D F2 L' U B2 R D' F U' L2 B' R2 U2",
    )
    for scramble in scrambles:
        state = apply_moves(CubeState.solved(), parse_scramble(scramble))
        cross = solve_cross(state)
        assert cross.solves
        after_cross = _apply(state, cross.playback_notations)
        result = solve_f2l_reference_partial(after_cross)

        assert result.case_trace != ("no-match",)
        assert result.playback_notations or not result.solves
