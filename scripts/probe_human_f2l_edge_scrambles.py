from __future__ import annotations

from time import perf_counter

from cube_solver.cube import apply_moves, parse_scramble
from cube_solver.cross_solver import solve_cross
from cube_solver.domain import CubeState
from cube_solver.f2l_reference_port import solve_f2l_reference_partial
from cube_solver.human_solver import solve_with_human_method
from cube_solver.human_stage_splitter import build_playback_states


SCRAMBLES = (
    "R U R' U' R' F R2 U' R' U' R U R' F'",
    "F R U R' U' F' U2 R U R' U R U2 R'",
    "L' U' L U L F' L2 U L U L' U' L F",
    "R2 F2 U' L2 D B2 R' U2 F D' L B' U R2 F' D2",
    "B U2 R' D F2 L' U B2 R D' F U' L2 B' R2 U2",
    "F' L U2 B' R2 D L' U' F2 R B D2 U L2 F R'",
    "R U2 R2 F R F' U2 R' F R F' U R U' R'",
    "L F' L' U' L U F U2 R' F R F' U R",
)


def _stage_len(result, stage_key: str) -> int:
    for stage in result.stages:
        if stage.stage_key == stage_key:
            return len(stage.playback_notations)
    return 0


def _stage_case(result, stage_key: str) -> str:
    for stage in result.stages:
        if stage.stage_key == stage_key:
            return stage.local_case_id or stage.case_id or "-"
    return "-"


def main() -> None:
    for index, scramble_text in enumerate(SCRAMBLES, start=1):
        state = apply_moves(CubeState.solved(), parse_scramble(scramble_text))
        cross = solve_cross(state)
        after_cross = build_playback_states(state, cross.playback_notations)[-1] if cross.solves else state
        f2l_probe = solve_f2l_reference_partial(after_cross)
        started = perf_counter()
        result = solve_with_human_method(state)
        elapsed = perf_counter() - started
        used_fallback = result.raw_output != "LOCAL_HUMAN_SOLVER"
        print(
            f"{index}. fallback={used_fallback} raw={result.raw_output} "
            f"elapsed={elapsed:.3f}s f2l_len={_stage_len(result, 'F2L')} "
            f"f2l_case={_stage_case(result, 'F2L')} "
            f"port_solves={f2l_probe.solves} port_len={len(f2l_probe.playback_notations)} "
            f"port_trace={','.join(f2l_probe.case_trace)}"
        )
        print(f"   scramble={scramble_text}")


if __name__ == "__main__":
    main()
