from __future__ import annotations

from cube_solver.cube import apply_moves, parse_scramble
from cube_solver.cross_solver import solve_cross
from cube_solver.domain import CubeState
from cube_solver.f2l_reference_port import solve_f2l_reference_partial
from cube_solver.f2l_solver import analyze_f2l, solve_f2l
from cube_solver.human_stage_splitter import build_playback_states, is_f2l_solved
from cube_solver.playback import apply_playback_step, build_playback_steps


CASES = (
    ("wrong-slot-split", "R2 L B2 L B U2 F2 U2 D2 B F2 D2 L2 F B R U2 D2 U B' L2 F D L B"),
    ("wrong-slot-corner-anchored", "U2 R2 U2 F' B2 U' L' B D2 B2 R2 F2 L R L U L D2 U' D L2 F B D' B2"),
    ("twisted-bottom-right", "F2 L F' U' F' B' D F2 L2 D U2 L U B' L2 F2 R2 D' R F L' F2 D' B2 F'"),
    ("wrong-slot-edge-anchored", "F2 R2 U2 L' F D2 U' R2 U2 R D F' B' R2 B L U F D' F' R' F2 B U' B2"),
    ("case7-probe", "R U2 R2 F R F' U2 R' F R F' U R U' R'"),
)


def _apply(state: CubeState, notations: tuple[str, ...]) -> CubeState:
    current = state
    for step in build_playback_steps(notations):
        current = apply_playback_step(current, step)
    return current


def main() -> None:
    for label, scramble_text in CASES:
        state = apply_moves(CubeState.solved(), parse_scramble(scramble_text))
        cross = solve_cross(state)
        after_cross = build_playback_states(state, cross.playback_notations)[-1]

        analysis = analyze_f2l(after_cross)
        local = solve_f2l(after_cross)
        reference = solve_f2l_reference_partial(after_cross, normalize_orientation=True)

        local_final = _apply(after_cross, local.playback_notations)
        reference_final = _apply(after_cross, reference.playback_notations)

        print(f"[{label}]")
        print(f"  focus={analysis.focus_slot_key} case={analysis.case_id}")
        print(f"  local: solved={local.solves} fallback={local.used_fallback} len={len(local.playback_notations)}")
        print(f"  local cases={','.join(local.case_trace) or '-'}")
        print(f"  local closed={is_f2l_solved(local_final)}")
        print(f"  ref  : solved={reference.solves} len={len(reference.playback_notations)}")
        print(f"  ref   trace={','.join(reference.case_trace) or '-'}")
        print(f"  ref   closed={is_f2l_solved(reference_final)}")
        print()


if __name__ == "__main__":
    main()
