from cube_solver.cube import apply_move, apply_moves, inverse_move, normalize_moves, parse_scramble, random_scramble
from cube_solver.domain import CubeState, FaceletState, Move
from cube_solver.facelets import (
    CORNER_FACELETS,
    EDGE_FACELETS,
    cube_state_to_facelets,
    facelets_to_cube_state,
    facelets_to_string,
    string_to_facelets,
)
from cube_solver.validation import CubeValidator


def test_facelet_round_trip_solved() -> None:
    state = CubeState.solved()
    facelets = cube_state_to_facelets(state)
    rebuilt = facelets_to_cube_state(facelets)
    assert rebuilt == state


def test_facelet_string_round_trip() -> None:
    facelets = FaceletState.solved()
    text = facelets_to_string(facelets)
    rebuilt = string_to_facelets(text)
    assert rebuilt == facelets


def test_facelet_string_rejects_invalid_length() -> None:
    try:
        string_to_facelets("U" * 53)
    except ValueError as exc:
        assert "54" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("Expected invalid length to raise ValueError")


def test_facelet_string_rejects_invalid_characters() -> None:
    try:
        string_to_facelets("U" * 53 + "X")
    except ValueError as exc:
        assert "非法字符" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("Expected invalid characters to raise ValueError")


def test_move_inverse_returns_solved() -> None:
    for move in Move:
        state = apply_move(CubeState.solved(), move)
        restored = apply_move(state, inverse_move(move))
        assert restored.is_solved()


def test_normalize_moves_collapses_sequences() -> None:
    assert normalize_moves([Move.R, Move.R]) == [Move.R2]
    assert normalize_moves([Move.R, Move.R_PRIME]) == []
    assert normalize_moves([Move.R2, Move.R]) == [Move.R_PRIME]


def test_validator_accepts_solved_state() -> None:
    result = CubeValidator.validate(FaceletState.solved())
    assert result.ok
    assert result.cube_state is not None
    assert result.cube_state.is_solved()


def test_random_scramble_changes_state() -> None:
    scramble = random_scramble(seed=42)
    state = apply_moves(CubeState.solved(), scramble)
    assert not state.is_solved()


def test_parse_scramble_normalizes_moves() -> None:
    assert parse_scramble("R R") == [Move.R2]
    assert parse_scramble("R   R'") == []


def test_validator_reports_corner_twist_with_highlight() -> None:
    stickers = list(FaceletState.solved().stickers)
    indices = CORNER_FACELETS[0]
    colors = [stickers[index] for index in indices]
    rotated = [colors[1], colors[2], colors[0]]
    for index, color in zip(indices, rotated):
        stickers[index] = color
    result = CubeValidator.validate(FaceletState(tuple(stickers)))
    assert not result.ok
    assert result.error_code == "corner-twist"
    assert result.highlight_indices == indices
    assert result.suggested_fix is not None


def test_validator_reports_edge_flip_with_highlight() -> None:
    stickers = list(FaceletState.solved().stickers)
    indices = EDGE_FACELETS[0]
    stickers[indices[0]], stickers[indices[1]] = stickers[indices[1]], stickers[indices[0]]
    result = CubeValidator.validate(FaceletState(tuple(stickers)))
    assert not result.ok
    assert result.error_code == "edge-flip"
    assert result.highlight_indices == indices
    assert result.suggested_fix is not None
