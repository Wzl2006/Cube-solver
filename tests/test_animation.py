from PySide6.QtCore import QObject

from cube_solver.core.cube import apply_moves, parse_scramble
from cube_solver.core.domain import CubeState
from cube_solver.core.domain import FaceletState
from cube_solver.core.facelets import cube_state_to_facelets
from cube_solver.core.orientation import CubeOrientation, apply_orientation_to_center_stickers
from cube_solver.core.playback import apply_playback_notation_to_facelets, build_playback_steps
from cube_solver.human.solver import solve_with_human_method
from cube_solver.rendering.animation import AnimationController


def test_animation_play_range_stops_at_boundary(qtbot) -> None:
    parent = QObject()
    controller = AnimationController(parent)
    controller.set_speed_multiplier(3.0)
    controller.load_steps(build_playback_steps(["R", "U", "F"]), CubeState.solved())

    controller.play_range(1, 2)

    qtbot.waitUntil(lambda: not controller.is_playing, timeout=3000)

    assert controller.current_index == 1
    assert controller._play_range_end_exclusive is None


def test_animation_tracks_whole_cube_orientation(qtbot) -> None:
    parent = QObject()
    controller = AnimationController(parent)
    controller.load_steps(build_playback_steps(["y"]), CubeState.solved())

    controller.play()
    qtbot.waitUntil(lambda: not controller.is_playing, timeout=3000)

    assert controller.current_orientation != CubeOrientation.identity()
    assert controller.current_orientation.face_at_world("F") == "R"
    centers = apply_orientation_to_center_stickers(cube_state_to_facelets(CubeState.solved()).stickers, controller.current_orientation)
    assert centers[22] == "R"


def test_orientation_updates_center_stickers_for_multiple_whole_cube_rotations() -> None:
    facelets = cube_state_to_facelets(CubeState.solved()).stickers

    orientation_y = CubeOrientation.identity().rotated("y", 1)
    centers_y = apply_orientation_to_center_stickers(facelets, orientation_y)
    assert centers_y[22] == "R"
    assert centers_y[13] == "B"

    orientation_x = CubeOrientation.identity().rotated("x", 1)
    centers_x = apply_orientation_to_center_stickers(facelets, orientation_x)
    assert centers_x[4] == "B"
    assert centers_x[22] == "U"

    orientation_z = CubeOrientation.identity().rotated("z", 1)
    centers_z = apply_orientation_to_center_stickers(facelets, orientation_z)
    assert centers_z[4] == "R"
    assert centers_z[13] == "D"


def test_animation_orientation_uses_same_turn_direction_as_playback(qtbot) -> None:
    parent = QObject()
    controller = AnimationController(parent)
    controller.load_steps(build_playback_steps(["x", "z"]), CubeState.solved())

    controller.play()
    qtbot.waitUntil(lambda: not controller.is_playing, timeout=3000)
    centers = apply_orientation_to_center_stickers(
        cube_state_to_facelets(CubeState.solved()).stickers,
        controller.current_orientation,
    )

    assert centers[4] == "L"
    assert centers[13] == "F"
    assert centers[22] == "D"


def test_human_playback_keeps_displayed_centers_in_sync(qtbot) -> None:
    scramble = "U R2 F B R B2 R U2 L B2 R U' D' R2 F R' L B2 U2 F2"
    state = apply_moves(CubeState.solved(), parse_scramble(scramble))
    result = solve_with_human_method(state)

    parent = QObject()
    controller = AnimationController(parent)
    controller.load_steps(list(result.playback_steps), result.initial_state)
    controller.seek_to_index(len(controller.steps) - 1)

    displayed = apply_orientation_to_center_stickers(
        cube_state_to_facelets(controller.current_state).stickers,
        controller.current_orientation,
    )
    expected = cube_state_to_facelets(result.initial_state).stickers
    for notation in result.playback_notations:
        expected = apply_playback_notation_to_facelets(FaceletState(expected), notation).stickers

    assert displayed == expected
