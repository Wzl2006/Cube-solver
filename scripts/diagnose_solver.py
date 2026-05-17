from __future__ import annotations

from time import perf_counter

from cube_solver.cube import apply_moves, random_scramble
from cube_solver.domain import CubeState
from cube_solver.solver import TwoPhaseSolver


def print_stats(stats) -> None:
    if stats is None:
        print("  no-stats")
        return
    print(
        "  "
        f"phase1_nodes={stats.phase1_nodes} phase1_pruned={stats.phase1_pruned} "
        f"subgroup_hits={stats.phase1_subgroup_hits} phase2_calls={stats.phase2_calls} "
        f"phase2_failures={stats.phase2_failures}"
    )
    print(
        "  "
        f"phase2_nodes={stats.phase2_nodes} phase2_pruned={stats.phase2_pruned} "
        f"phase1_depths={stats.phase1_depth_attempts} phase2_depths={stats.phase2_depth_attempts}"
    )


def run_case(seed: int, length: int, max_depth: int) -> None:
    solver = TwoPhaseSolver()
    scramble = random_scramble(length=length, seed=seed)
    state = apply_moves(CubeState.solved(), scramble)
    print(f"seed={seed} scramble_len={length} max_depth={max_depth}")

    started = perf_counter()
    try:
        steps = solver.solve(state, max_depth=max_depth, collect_debug=True)
        elapsed = perf_counter() - started
        solved = apply_moves(state, [step.move for step in steps]).is_solved()
        print(f"  status=ok elapsed={elapsed:.3f}s solved={solved} len={len(steps)}")
    except Exception as exc:
        elapsed = perf_counter() - started
        print(f"  status=fail elapsed={elapsed:.3f}s error={type(exc).__name__}: {exc}")
    print_stats(solver.debug_stats)


def main() -> None:
    cases = [
        (0, 3, 8),
        (1, 4, 9),
        (2, 5, 10),
        (3, 6, 11),
    ]
    for seed, length, max_depth in cases:
        run_case(seed, length, max_depth)


if __name__ == "__main__":
    main()
