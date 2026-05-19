from cube_solver.core.cube import apply_moves, random_scramble
from cube_solver.core.domain import CubeState, Move
from cube_solver.solvers.two_phase import TwoPhaseSolver


def test_solver_returns_empty_for_solved() -> None:
    solver = TwoPhaseSolver()
    steps = solver.solve(CubeState.solved())
    assert steps == []


def test_solver_solves_single_turn() -> None:
    solver = TwoPhaseSolver()
    state = apply_moves(CubeState.solved(), [Move.R])
    steps = solver.solve(state, max_depth=10)
    solved = apply_moves(state, [step.move for step in steps])
    assert solved.is_solved()


def test_solver_solves_short_scramble_samples() -> None:
    solver = TwoPhaseSolver()
    for seed in range(3):
        scramble = random_scramble(length=5, seed=seed)
        state = apply_moves(CubeState.solved(), scramble)
        steps = solver.solve(state, max_depth=20)
        solved = apply_moves(state, [step.move for step in steps])
        assert solved.is_solved()
