from cube_solver.core.domain import CubeState
from cube_solver.core.playback import apply_playback_step, build_playback_steps
from cube_solver.human.actions import extract_move_notations, normalize_algorithm_text
from cube_solver.human.solver import (
    HumanAlgorithmLine,
    HumanMoveToken,
    _convert_tokens_to_playback_moves,
    solve_with_human_method,
)
from cube_solver.human.stage_splitter import is_cross_solved, is_f2l_solved, is_oll_solved
from cube_solver.human.stage_splitter import is_pll_solved, state_matches_under_rotation
from cube_solver.solvers.cross import cross_key, solve_cross
from cube_solver.solvers.f2l import analyze_f2l, solve_f2l
from cube_solver.solvers.top_layer_id import build_oll_algorithm, build_pll_algorithm, identify_oll_case, identify_pll_case
from cube_solver.solvers.top_layer_id import _oll_cases_by_pattern, _pll_cases_by_pattern


def test_human_solver_returns_cfop_stages_for_solved_cube() -> None:
    result = solve_with_human_method(CubeState.solved())
    titles = [stage.title for stage in result.stages]
    assert titles == ["Cross", "F2L", "OLL: Skip", "PLL: Skip"]
    assert result.solved_state == CubeState.solved()


def test_human_solver_parses_animatable_and_unsupported_tokens() -> None:
    result = solve_with_human_method(CubeState.solved())
    oll_stage = result.stages[2]
    pll_stage = result.stages[3]

    assert oll_stage.description_zh
    assert oll_stage.goal_zh
    assert pll_stage.description_zh
    assert oll_stage.is_fully_animatable
    assert pll_stage.is_fully_animatable
    assert oll_stage.pre_state is not None
    assert pll_stage.post_state is not None
    assert oll_stage.case_id == "Skip"
    assert oll_stage.reference_case_id == "Skip"
    assert oll_stage.local_case_id == "Skip"
    assert oll_stage.local_algorithm_solves
    assert pll_stage.local_case_id == "Skip"
    assert pll_stage.local_algorithm_solves
    assert "skip" in oll_stage.case_tags
    assert identify_oll_case(oll_stage.post_state).case_id == "Skip"
    assert identify_pll_case(pll_stage.post_state).case_id == "Skip"


def test_human_solver_stages_include_local_metadata() -> None:
    result = solve_with_human_method(CubeState.solved())

    assert [stage.stage_key for stage in result.stages] == ["Cross", "F2L", "OLL", "PLL"]
    assert all(stage.recognition_hint for stage in result.stages)
    assert all(stage.teaching_tags for stage in result.stages)
    assert all(stage.pre_state is not None and stage.post_state is not None for stage in result.stages)
    assert all(stage.start_step == 0 and stage.end_step == 0 for stage in result.stages)
    assert all(stage.completion_step == 0 for stage in result.stages)
    assert all(stage.completion_state is not None for stage in result.stages)
    assert result.playback_steps == ()
    assert all(stage.playback_steps == () for stage in result.stages)
    assert all(stage.case_tags for stage in result.stages)
    assert result.stages[0].local_algorithm_solves
    assert result.stages[0].local_case_id == "Skip"
    assert result.stages[1].local_case_id in {"F2L 4/4", "F2L 4-step local"}
    assert result.stages[1].local_algorithm_solves


def test_y_rotation_tokens_are_remapped_into_basic_moves() -> None:
    playback_notations, unsupported = _convert_tokens_to_playback_moves(
        (
            HumanMoveToken("y", True),
            HumanMoveToken("R", True),
            HumanMoveToken("U'", True),
        )
    )
    assert playback_notations == ("y", "R", "U'")
    assert unsupported == ()


def test_human_solver_known_scramble_keeps_only_wide_moves_unsupported() -> None:
    from cube_solver.core.cube import apply_moves, parse_scramble

    scramble = "U R2 F B R B2 R U2 L B2 R U' D' R2 F R' L B2 U2 F2"
    state = apply_moves(CubeState.solved(), parse_scramble(scramble))
    result = solve_with_human_method(state)
    assert result.is_fully_animatable
    assert result.unsupported_tokens == ()
    assert state_matches_under_rotation(result.stages[-1].post_state or CubeState.solved(), is_pll_solved)
    assert state_matches_under_rotation(result.stages[0].completion_state or CubeState.solved(), is_cross_solved)
    assert state_matches_under_rotation(result.stages[1].completion_state or CubeState.solved(), is_f2l_solved)
    assert state_matches_under_rotation(result.stages[2].completion_state or CubeState.solved(), is_oll_solved)
    assert [stage.start_step for stage in result.stages] == sorted(stage.start_step for stage in result.stages)
    assert [stage.end_step for stage in result.stages] == sorted(stage.end_step for stage in result.stages)


def test_playback_supports_wide_and_slice_moves() -> None:
    steps = build_playback_steps(["r", "d", "M", "E", "S", "x", "y", "z"])
    state = CubeState.solved()
    for step in steps:
        state = apply_playback_step(state, step)
    assert isinstance(state, CubeState)


def test_human_ir_exposes_unified_playback_steps_for_scramble() -> None:
    from cube_solver.core.cube import apply_moves, parse_scramble

    scramble = "U R2 F B R B2 R U2 L B2 R U' D' R2 F R' L B2 U2 F2"
    state = apply_moves(CubeState.solved(), parse_scramble(scramble))
    result = solve_with_human_method(state)

    assert tuple(step.notation for step in result.playback_steps) == result.playback_notations
    assert tuple(step.notation for step in result.stages[0].playback_steps) == result.stages[0].playback_notations


def test_human_algorithm_line_exposes_structured_summary() -> None:
    line = HumanAlgorithmLine(
        text="R U R' U'",
        tokens=(),
        playback_notations=("R", "U", "R'", "U'"),
        unsupported_tokens=(),
        start_step=3,
        end_step=7,
        line_tags=("demo",),
    )

    assert line.move_count == 4
    assert line.action_summary == "R U R' U'"
    assert "[4 步]" in line.display_label


def test_human_action_normalization_handles_reference_parentheses_and_prime_suffixes() -> None:
    text = "(R U2) (R2 F R F' U2') (R' F R F')"

    assert extract_move_notations(text) == ("R", "U2", "R2", "F", "R", "F'", "U2", "R'", "F", "R", "F'")
    assert normalize_algorithm_text(text) == "R U2 R2 F R F' U2 R' F R F'"


def test_top_layer_identifiers_expose_stable_signatures() -> None:
    solved = CubeState.solved()
    assert identify_oll_case(solved).signature == "oll:skip"
    assert identify_pll_case(solved).signature == "pll:skip"


def test_top_layer_case_tables_are_loaded() -> None:
    assert len(_oll_cases_by_pattern()) == 58
    assert len(_pll_cases_by_pattern()) == 22


def test_top_layer_identifiers_return_known_cases_from_reference_algorithms() -> None:
    from cube_solver.core.playback import apply_playback_step, build_playback_steps

    oll_state = CubeState.solved()
    for step in build_playback_steps(["R", "U", "R'", "U", "R", "U2", "R'"]):
        oll_state = apply_playback_step(oll_state, step)

    pll_state = CubeState.solved()
    for step in build_playback_steps(["R", "U'", "R", "U", "R", "U", "R", "U'", "R'", "U'", "R2"]):
        pll_state = apply_playback_step(pll_state, step)

    assert identify_oll_case(oll_state).case_id in {entry.name for entry in _oll_cases_by_pattern().values()}
    assert identify_pll_case(pll_state).case_id in {entry.name for entry in _pll_cases_by_pattern().values()}


def test_local_cross_solver_solves_scrambled_cross() -> None:
    state = CubeState.solved()
    for step in build_playback_steps(["R", "U", "F'", "L2", "D"]):
        state = apply_playback_step(state, step)

    algorithm = solve_cross(state)

    assert cross_key(CubeState.solved()) == (4, 0, 5, 0, 6, 0, 7, 0)
    assert algorithm.solves
    assert algorithm.optimal
    assert tuple(sorted(algorithm.solved_edge_progress)) == algorithm.solved_edge_progress
    solved_cross_state = state
    for step in build_playback_steps(algorithm.playback_notations):
        solved_cross_state = apply_playback_step(solved_cross_state, step)
    assert is_cross_solved(solved_cross_state)


def test_local_cross_is_not_longer_than_reference_for_known_scrambles() -> None:
    from cube_solver.core.cube import apply_moves, parse_scramble

    scrambles = (
        "U R2 F B R B2 R U2 L B2 R U' D' R2 F R' L B2 U2 F2",
        "R U R' F2 D L2 U' B R2 U2 F' L D2",
        "F' L2 D B2 U R' F2 U2 L' B D' R2 U",
    )

    for scramble in scrambles:
        state = apply_moves(CubeState.solved(), parse_scramble(scramble))
        result = solve_with_human_method(state)
        reference_cross = result.stages[0]
        local_cross = solve_cross(state)
        assert local_cross.solves
        assert local_cross.move_count <= len(reference_cross.playback_notations)


def test_local_f2l_identifier_reports_solved_pairs() -> None:
    analysis = analyze_f2l(CubeState.solved())

    assert analysis.case_id == "F2L 4/4"
    assert analysis.solves
    assert analysis.solved_count == 4
    assert {pair.slot_key for pair in analysis.pairs} == {"FR", "FL", "BL", "BR"}
    assert all(pair.is_solved for pair in analysis.pairs)
    assert analysis.summary_zh
    assert analysis.focus_slot_key in {"FR", "FL", "BL", "BR"}


def test_local_f2l_identifier_reports_unsolved_scramble_pairs() -> None:
    state = CubeState.solved()
    for step in build_playback_steps(["R", "U", "R'", "U'"]):
        state = apply_playback_step(state, step)

    analysis = analyze_f2l(state)

    assert analysis.solved_count < 4
    assert not analysis.solves
    assert any(not pair.is_solved for pair in analysis.pairs)
    assert "重点观察:" in analysis.algorithm_text
    assert analysis.focus_status
    assert analysis.strategy_zh
    assert analysis.playback_notations

    next_state = state
    for step in build_playback_steps(analysis.playback_notations):
        next_state = apply_playback_step(next_state, step)
    next_analysis = analyze_f2l(next_state)
    assert next_analysis.solved_count >= analysis.solved_count


def test_local_f2l_identifier_exposes_wrong_slot_subcases() -> None:
    corner_anchored = CubeState(
        corner_perm=(0, 1, 2, 3, 4, 5, 6, 7),
        corner_ori=(0, 0, 0, 0, 0, 0, 0, 0),
        edge_perm=(0, 1, 2, 3, 4, 5, 6, 7, 9, 8, 10, 11),
        edge_ori=(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
    )
    edge_anchored = CubeState(
        corner_perm=(0, 1, 2, 3, 5, 4, 6, 7),
        corner_ori=(0, 0, 0, 0, 0, 0, 0, 0),
        edge_perm=(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11),
        edge_ori=(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
    )
    paired_wrong_slot = CubeState(
        corner_perm=(0, 1, 2, 3, 5, 4, 6, 7),
        corner_ori=(0, 0, 0, 0, 0, 0, 0, 0),
        edge_perm=(0, 1, 2, 3, 4, 5, 6, 7, 9, 8, 10, 11),
        edge_ori=(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
    )

    corner_analysis = analyze_f2l(corner_anchored)
    edge_analysis = analyze_f2l(edge_anchored)
    paired_analysis = analyze_f2l(paired_wrong_slot)

    assert "pair-in-wrong-slot-corner-anchored" in corner_analysis.case_id
    assert "pair-in-wrong-slot-edge-anchored" in edge_analysis.case_id
    assert "pair-in-wrong-slot-paired" in paired_analysis.case_id


def test_local_f2l_identifier_exposes_misoriented_and_twisted_subcases() -> None:
    misoriented_before = CubeState(
        corner_perm=(4, 1, 2, 3, 0, 5, 6, 7),
        corner_ori=(1, 0, 0, 0, 0, 0, 0, 0),
        edge_perm=(8, 1, 2, 3, 4, 5, 6, 7, 0, 9, 10, 11),
        edge_ori=(1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0),
    )
    twisted_right = CubeState(
        corner_perm=(0, 1, 2, 3, 4, 5, 6, 7),
        corner_ori=(0, 0, 0, 0, 1, 0, 0, 0),
        edge_perm=(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11),
        edge_ori=(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
    )
    twisted_left = CubeState(
        corner_perm=(0, 1, 2, 3, 4, 5, 6, 7),
        corner_ori=(0, 0, 0, 0, 2, 0, 0, 0),
        edge_perm=(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11),
        edge_ori=(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
    )

    misoriented_analysis = analyze_f2l(misoriented_before)
    twisted_right_analysis = analyze_f2l(twisted_right)
    twisted_left_analysis = analyze_f2l(twisted_left)

    assert "paired-top-misoriented-edge-before" in misoriented_analysis.case_id or "paired-top-misoriented-edge-after" in misoriented_analysis.case_id
    assert "corner-bottom-twisted-right" in twisted_right_analysis.case_id
    assert "corner-bottom-twisted-left" in twisted_left_analysis.case_id


def test_local_f2l_solver_reports_solved_state() -> None:
    algorithm = solve_f2l(CubeState.solved())

    assert algorithm.solves
    assert algorithm.playback_notations == ()
    assert algorithm.pair_steps == ()


def test_local_f2l_solver_closes_simple_cross_ready_case() -> None:
    state = CubeState.solved()
    for step in build_playback_steps(["U", "R", "U'", "R'"]):
        state = apply_playback_step(state, step)

    algorithm = solve_f2l(state)

    assert algorithm.solves
    solved_state = state
    for step in build_playback_steps(algorithm.playback_notations):
        solved_state = apply_playback_step(solved_state, step)
    assert is_f2l_solved(solved_state)


def test_local_human_solver_uses_local_f2l_substeps() -> None:
    state = CubeState.solved()
    for step in build_playback_steps(["U", "R", "U'", "R'"]):
        state = apply_playback_step(state, step)
    result = solve_with_human_method(state)
    f2l_stage = result.stages[1]

    assert f2l_stage.stage_key == "F2L"
    assert 1 <= len(f2l_stage.lines) <= 4
    assert result.raw_output == "LOCAL_HUMAN_SOLVER"
    assert f2l_stage.local_case_id == "F2L 4-step local"
    assert all(line.start_step <= line.end_step for line in f2l_stage.lines)


def test_local_human_solver_keeps_local_chain_for_known_scramble() -> None:
    from cube_solver.core.cube import apply_moves, random_scramble

    scramble = random_scramble(length=25, seed=0)
    state = apply_moves(CubeState.solved(), scramble)

    result = solve_with_human_method(state)

    assert result.raw_output == "LOCAL_HUMAN_SOLVER"
    assert result.stages[0].stage_key == "Cross"
    assert result.stages[0].local_case_id in {"Skip", "Optimal Cross"}
    assert state_matches_under_rotation(result.stages[0].completion_state or CubeState.solved(), is_cross_solved)
    assert state_matches_under_rotation(result.stages[1].completion_state or CubeState.solved(), is_f2l_solved)


def test_local_oll_algorithm_builder_solves_identified_case() -> None:
    state = CubeState.solved()
    for step in build_playback_steps(["R", "U", "R'", "U", "R", "U2", "R'"]):
        state = apply_playback_step(state, step)

    algorithm = build_oll_algorithm(state)

    assert algorithm is not None
    assert algorithm.case_id == identify_oll_case(state).case_id
    assert algorithm.solves
    solved_state = state
    for step in build_playback_steps(algorithm.playback_notations):
        solved_state = apply_playback_step(solved_state, step)
    assert is_oll_solved(solved_state)


def test_local_pll_algorithm_builder_solves_identified_case() -> None:
    state = CubeState.solved()
    for step in build_playback_steps(["R", "U'", "R", "U", "R", "U", "R", "U'", "R'", "U'", "R2"]):
        state = apply_playback_step(state, step)

    algorithm = build_pll_algorithm(state)

    assert algorithm is not None
    assert algorithm.case_id == identify_pll_case(state).case_id
    assert algorithm.solves
    solved_state = state
    for step in build_playback_steps(algorithm.playback_notations):
        solved_state = apply_playback_step(solved_state, step)
    assert is_pll_solved(solved_state)
