import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from cube_solver.app import MainWindow
from cube_solver.cube import apply_moves, parse_scramble
from cube_solver.domain import CubeState
from cube_solver.human_solver import solve_with_human_method


def test_main_window_smoke(qtbot) -> None:
    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    qtbot.addWidget(window)
    window.show()
    assert window.windowTitle()
    assert window.step_list.count() == 0
    assert len(window.invalid_buttons) >= 8
    assert window.invalid_status_label.text()
    assert window.scramble_label.text()
    assert window.scramble_group.title() == "打乱信息"
    assert window.button_replay_scramble.text() == "回放到 3D"
    assert window.history_group.title() == "历史记录与最近状态"
    assert window.state_history_list.count() >= 1
    assert window.button_import_scramble.text() == "导入打乱"
    assert window.button_import_state.text() == "导入状态"
    assert window.button_export_state.text() == "导出当前状态"
    assert window.button_import_state_file.text() == "导入状态文件"
    assert window.button_export_state_file.text() == "导出状态文件"
    assert window.action_import_state.text() == "导入状态"
    assert window.action_import_state_file.text() == "导入状态文件"
    assert window.action_export_state_file.text() == "导出状态文件"
    assert window.action_export_solution_file.text() == "导出解法文件"
    assert window.button_replay_history_solution.text() == "回看所选解法"
    assert window.button_copy_history_solution.text() == "复制所选解法"
    assert not window.button_replay_history_solution.isEnabled()
    assert not window.button_copy_history_solution.isEnabled()
    assert window.quality_label.text().startswith("解法质量:")
    assert window.quality_detail_label.text().startswith("分解统计:")


def test_history_panel_undo_redo(qtbot) -> None:
    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    qtbot.addWidget(window)
    window.show()

    original = window.editor.facelets()
    updated = original.with_updates({0: "R"})
    window.editor.set_facelets(updated)

    assert window.button_undo.isEnabled()
    assert window.state_history_list.count() >= 2

    window.button_undo.click()
    assert window.editor.facelets() == original

    window.button_redo.click()
    assert window.editor.facelets() == updated


def test_new_state_clears_scramble_info(qtbot) -> None:
    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    qtbot.addWidget(window)
    window.show()

    window.current_scramble_text = "R U R'"
    window.current_scramble_moves = []
    window.scramble_label.setText("R U R'")

    window.action_new.trigger()

    assert window.current_scramble_text == "-"
    assert window.scramble_label.text() == "-"


def test_solver_mode_combo_switches_to_human(qtbot) -> None:
    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    qtbot.addWidget(window)
    window.show()

    window.solver_mode_combo.setCurrentIndex(1)

    assert window.solver_mode_combo.currentData() == "human"
    assert str(window._selected_solver_mode()) == "human"


def test_human_solution_keeps_playback_enabled_for_supported_subset(qtbot) -> None:
    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    qtbot.addWidget(window)
    window.show()

    scramble = "U R2 F B R B2 R U2 L B2 R U' D' R2 F R' L B2 U2 F2"
    state = apply_moves(CubeState.solved(), parse_scramble(scramble))
    result = solve_with_human_method(state)

    window._load_human_solution_into_view(result, "test")

    assert window.current_playback_steps
    assert window.current_human_unsupported_tokens == ()
    assert window.button_play_pause.isEnabled()
    assert window.button_play_pause.toolTip() == ""
    assert len(window.current_human_stage_ranges) == len(result.stages)
    assert window.stage_title_label.text().startswith("当前阶段: Cross")
    assert window.stage_case_label.text().startswith("阶段识别:")
    assert "底层十字" in window.stage_goal_label.text()
    assert "观察提示" in window.stage_hint_label.text()
    assert window.button_play_current_stage.isEnabled()
    assert "HTM" in window.quality_label.text()
    assert "Cross" in window.quality_detail_label.text()


def test_human_stage_navigation_does_not_autoplay_next_stage(qtbot) -> None:
    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    qtbot.addWidget(window)
    window.show()

    scramble = "U R2 F B R B2 R U2 L B2 R U' D' R2 F R' L B2 U2 F2"
    state = apply_moves(CubeState.solved(), parse_scramble(scramble))
    result = solve_with_human_method(state)

    window._load_human_solution_into_view(result, "test")
    first_stage = window.current_human_stage_ranges[0]
    second_stage = window.current_human_stage_ranges[1]

    window.button_play_current_stage.click()
    qtbot.waitUntil(lambda: not window.animation.is_playing, timeout=5000)

    assert window.animation.current_index == first_stage.end_step - 1
    assert window.current_human_stage_index == 0

    window.button_next.click()

    assert not window.animation.is_playing
    assert window.current_human_stage_index in {0, 1}
    if window.current_human_stage_index == 0:
        assert window.animation.current_index >= first_stage.end_step - 1
    else:
        assert window.animation.current_index == second_stage.start_step - 1
        assert window.stage_title_label.text().startswith("当前阶段: F2L")


def test_human_f2l_substeps_are_selectable_and_playable(qtbot) -> None:
    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    qtbot.addWidget(window)
    window.show()

    scramble = "U R2 F B R B2 R U2 L B2 R U' D' R2 F R' L B2 U2 F2"
    state = apply_moves(CubeState.solved(), parse_scramble(scramble))
    result = solve_with_human_method(state)

    window._load_human_solution_into_view(result, "test")

    f2l_stage_index = next(index for index, stage in enumerate(result.stages) if stage.stage_key == "F2L")
    f2l_stage = result.stages[f2l_stage_index]
    assert len(f2l_stage.lines) <= 4
    assert len(f2l_stage.lines) >= 1

    line_row = window.current_human_stage_ranges[f2l_stage_index].header_row + 1
    window.step_list.setCurrentRow(line_row)

    assert window.current_human_stage_index == f2l_stage_index
    assert window.current_human_range_index >= 0
    selected_range = window.current_human_playback_ranges[window.current_human_range_index]
    assert not selected_range.is_stage_header
    assert selected_range.line_index == 0

    if selected_range.end_step > selected_range.start_step:
        window.button_play_current_stage.click()
        qtbot.waitUntil(lambda: not window.animation.is_playing, timeout=5000)
        assert window.animation.current_index == selected_range.end_step - 1
