from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from heapq import nlargest

from cube_solver.cube import apply_moves, random_scramble
from cube_solver.cross_solver import solve_cross
from cube_solver.domain import CubeState
from cube_solver.f2l_solver import analyze_f2l, solve_f2l
from cube_solver.human_solver import solve_with_human_method
from cube_solver.human_stage_splitter import build_playback_states


@dataclass(frozen=True)
class ProbeCase:
    seed: int
    scramble: str
    score: int
    solved_count: int
    focus_case: str
    focus_status: str
    local_f2l_len: int
    port_fallback: bool
    human_ok: bool


STATUS_WEIGHTS = {
    "solved": 0,
    "inserted-wrong": 8,
    "both-on-top": 6,
    "one-on-top": 5,
    "buried": 7,
    "unclassified": 6,
}


def _family(case_id: str) -> str:
    if "pair-in-wrong-slot" in case_id:
        return "wrong-slot"
    if "paired-top-misoriented-edge" in case_id:
        return "misoriented"
    if "corner-bottom-twisted" in case_id:
        return "twisted"
    if "loose-corner" in case_id:
        return "loose-corner"
    if case_id == "F2L 4/4":
        return "solved"
    return "other"


def _score_analysis_only(analysis) -> int:
    score = (4 - analysis.solved_count) * 25
    score += STATUS_WEIGHTS.get(analysis.focus_status, 4) * 3
    score += sum(STATUS_WEIGHTS.get(pair.status, 4) for pair in analysis.pairs)
    if "pair-in-wrong-slot" in analysis.case_id:
        score += 10
    if "misoriented" in analysis.case_id:
        score += 8
    if "twisted" in analysis.case_id:
        score += 8
    return score


def _build_case(seed: int, length: int = 25) -> ProbeCase | None:
    scramble = random_scramble(length=length, seed=seed)
    state = apply_moves(CubeState.solved(), scramble)
    cross = solve_cross(state)
    if not cross.solves:
        return None
    after_cross = build_playback_states(state, cross.playback_notations)[-1]
    analysis = analyze_f2l(after_cross)
    score = _score_analysis_only(analysis)
    return ProbeCase(
        seed=seed,
        scramble=" ".join(move.notation for move in scramble),
        score=score,
        solved_count=analysis.solved_count,
        focus_case=analysis.case_id,
        focus_status=analysis.focus_status,
        local_f2l_len=0,
        port_fallback=False,
        human_ok=False,
    )


def main() -> None:
    pool: list[ProbeCase] = []
    for seed in range(240):
        case = _build_case(seed)
        if case is not None:
            pool.append(case)

    top_cases = nlargest(50, pool, key=lambda item: (item.score, item.solved_count, -item.seed))
    family_counter = Counter(_family(case.focus_case) for case in top_cases)

    print("complexity=Cross->F2L after-cross score")
    print("score = unsolved-pair-pressure + status weights + case-family bonus")
    print("note: selection uses static after-cross F2L analysis; local_f2l_len/port are verification outputs only")
    print(f"pool={len(pool)} selected={len(top_cases)}")
    print(f"family_distribution={dict(family_counter)}")
    print()

    port_fallbacks = 0
    human_unavailable = 0
    verified_cases: list[ProbeCase] = []
    for case in top_cases:
        state = apply_moves(CubeState.solved(), random_scramble(length=25, seed=case.seed))
        cross = solve_cross(state)
        after_cross = build_playback_states(state, cross.playback_notations)[-1] if cross.solves else state
        local_f2l = solve_f2l(after_cross)
        human = solve_with_human_method(state)
        verified_cases.append(
            ProbeCase(
                seed=case.seed,
                scramble=case.scramble,
                score=case.score,
                solved_count=case.solved_count,
                focus_case=case.focus_case,
                focus_status=case.focus_status,
                local_f2l_len=len(local_f2l.playback_notations),
                port_fallback=local_f2l.used_fallback,
                human_ok=human.raw_output == "LOCAL_HUMAN_SOLVER",
            )
        )

    for index, case in enumerate(verified_cases, start=1):
        port_fallbacks += int(case.port_fallback)
        human_unavailable += int(not case.human_ok)
        print(
            f"{index:02d}. seed={case.seed} score={case.score} "
            f"solved={case.solved_count}/4 focus={case.focus_case} "
            f"status={case.focus_status} len={case.local_f2l_len} "
            f"port={case.port_fallback} human_local={case.human_ok}"
        )
        print(f"    scramble={case.scramble}")

    print()
    print(f"port_fallbacks={port_fallbacks}/{len(top_cases)}")
    print(f"human_local_unavailable={human_unavailable}/{len(top_cases)}")


if __name__ == "__main__":
    main()
