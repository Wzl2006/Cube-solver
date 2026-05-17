from __future__ import annotations

from collections import Counter, defaultdict

from cube_solver.cube import apply_moves, random_scramble
from cube_solver.cross_solver import solve_cross
from cube_solver.domain import CubeState
from cube_solver.f2l_solver import analyze_f2l, solve_f2l
from cube_solver.human_solver import solve_with_human_method
from cube_solver.human_stage_splitter import build_playback_states


def _family(case_id: str) -> str:
    if "pair-in-wrong-slot" in case_id:
        return "wrong-slot"
    if "paired-top-misoriented-edge" in case_id:
        return "misoriented"
    if "corner-bottom-twisted" in case_id:
        return "twisted-bottom"
    if "loose-corner" in case_id:
        return "loose-corner"
    if "paired-top" in case_id:
        return "paired-top"
    if "corner-bottom" in case_id:
        return "bottom-corner"
    if case_id == "F2L 4/4":
        return "solved"
    return "other"


def main() -> None:
    selected: list[tuple[int, str, str, int, bool, bool]] = []
    per_family: dict[str, int] = defaultdict(int)
    limit_per_family = 10

    for seed in range(1200):
        if len(selected) >= 50:
            break
        scramble = random_scramble(length=25, seed=seed)
        state = apply_moves(CubeState.solved(), scramble)
        cross = solve_cross(state)
        if not cross.solves:
            continue
        after_cross = build_playback_states(state, cross.playback_notations)[-1]
        analysis = analyze_f2l(after_cross)
        family = _family(analysis.case_id)
        if family == "solved":
            continue
        if per_family[family] >= limit_per_family:
            continue
        local_f2l = solve_f2l(after_cross)
        human = solve_with_human_method(state)
        selected.append(
            (
                seed,
                " ".join(move.notation for move in scramble),
                analysis.case_id,
                len(local_f2l.playback_notations),
                local_f2l.used_fallback,
                human.raw_output == "LOCAL_HUMAN_SOLVER",
            )
        )
        per_family[family] += 1

    family_counter = Counter(_family(case_id) for _, _, case_id, _, _, _ in selected)
    print(f"selected={len(selected)} family_distribution={dict(family_counter)}")

    port_fallbacks = 0
    human_unavailable = 0
    for index, (seed, scramble, case_id, length, port_fallback, human_ok) in enumerate(selected, start=1):
        port_fallbacks += int(port_fallback)
        human_unavailable += int(not human_ok)
        print(
            f"{index:02d}. seed={seed} case={case_id} len={length} "
            f"port={port_fallback} human_local={human_ok}"
        )
        print(f"    scramble={scramble}")

    print()
    print(f"port_fallbacks={port_fallbacks}/{len(selected)}")
    print(f"human_local_unavailable={human_unavailable}/{len(selected)}")


if __name__ == "__main__":
    main()
