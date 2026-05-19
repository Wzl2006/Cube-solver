import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication

from cube_solver.app import MainWindow
from cube_solver.core.cube import apply_moves, parse_scramble
from cube_solver.core.domain import CubeState, build_solution_steps
from cube_solver.human.solver import solve_with_human_method
from cube_solver.services.settings_service import load_app_settings, save_app_settings
from cube_solver.settings import AppSettingsState


def test_main_window_smoke(qtbot) -> None:
    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    qtbot.addWidget(window)
    window.show()
    assert window.windowTitle()
    assert window.step_list.count() == 0
    assert len(window.invalid_actions) >= 8
    assert window.scramble_label.text()
    assert window.primary_actions_button.text() == "常用操作"
    assert window.invalid_examples_button.text() == "非法示例"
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
    assert window.action_invalid_restore_solved.text() == "一键恢复已解"
    assert window.button_replay_history_solution.text() == "回看所选解法"
    assert window.button_copy_history_solution.text() == "复制所选解法"
    assert not window.button_replay_history_solution.isEnabled()
    assert not window.button_copy_history_solution.isEnabled()
    assert window.solver_mode_combo.currentData() in {"machine", "human"}
    assert window.button_reopen_recent_state_file.text() == "重开最近状态文件"
    assert window.button_apply_recent_scramble.text() == "应用最近打乱"
    assert window.recent_state_file_label.text().startswith("最近状态文件:")
    assert window.recent_scramble_label.text().startswith("最近打乱:")
    assert window.next_hint_title_label.text().startswith("下一步提示:")
    assert window.next_hint_detail_label.text().startswith("下一步说明:")
    assert window.teaching_mode_checkbox.text() == "开启单步讲解模式"
    assert window.playback_mode_combo.count() == 3
    assert window.playback_mode_combo.currentData() in {"continuous", "step", "loop-range"}
    assert window.teaching_explanation_title_label.text().startswith("单步讲解:")
    assert window.teaching_explanation_detail_label.text().startswith("讲解内容:")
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


def test_restore_solved_resets_invalid_example_banner(qtbot) -> None:
    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    qtbot.addWidget(window)
    window.show()

    window._on_invalid_example("edge-flip")
    assert "单棱翻转" in window.status_bar.currentMessage()

    window.action_invalid_restore_solved.trigger()

    assert "当前非法示例: 无" in window.status_bar.currentMessage()


def test_settings_service_round_trip_recent_usage(tmp_path) -> None:
    settings = QSettings(str(tmp_path / "app.ini"), QSettings.Format.IniFormat)
    state = AppSettingsState(
        window_width=1200,
        window_height=800,
        speed_percent=150,
        solver_mode="human",
        playback_mode="step",
        recent_state_file="C:/tmp/cube_state.txt",
        recent_scramble_text="R U R'",
        recent_export_state_file="C:/tmp/export_state.txt",
        recent_export_solution_file="C:/tmp/solution.txt",
    )

    save_app_settings(settings, state)
    settings.sync()
    loaded = load_app_settings(settings)

    assert loaded == state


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
    assert len(window.human_stage_ranges) == len(result.stages)
    assert window.stage_title_label.text().startswith("当前阶段: Cross")
    assert window.stage_case_label.text().startswith("阶段识别:")
    assert "识别依据:" in window.stage_case_label.text()
    assert "底层十字" in window.stage_goal_label.text()
    assert "观察提示" in window.stage_hint_label.text()
    assert window.terminology_help_button.isEnabled()
    assert "底棱" in window.terminology_help_button.toolTip()
    assert window.button_play_current_stage.isEnabled()
    assert window.next_hint_title_label.text().startswith("下一步提示:")
    assert "下一步说明:" in window.next_hint_detail_label.text()
    assert window.teaching_explanation_title_label.text().startswith("单步讲解:")
    assert "讲解内容:" in window.teaching_explanation_detail_label.text()
    assert "HTM" in window.quality_label.text()
    assert "Cross" in window.quality_detail_label.text()


def test_machine_solution_populates_next_step_hint(qtbot) -> None:
    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    qtbot.addWidget(window)
    window.show()

    steps = build_solution_steps(parse_scramble("R U"))
    window._load_solution_into_view(steps, CubeState.solved(), "test")

    assert window.next_hint_title_label.text() == "下一步提示: R"
    assert "第 1 步" in window.next_hint_detail_label.text()
    assert window.teaching_explanation_title_label.text() == "单步讲解: 第 1 步 / R"
    assert "这一步在做" in window.teaching_explanation_detail_label.text()


def test_teaching_mode_checkbox_can_disable_explanation(qtbot) -> None:
    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    qtbot.addWidget(window)
    window.show()

    steps = build_solution_steps(parse_scramble("R U"))
    window._load_solution_into_view(steps, CubeState.solved(), "test")
    window.teaching_mode_checkbox.setChecked(False)

    assert window.teaching_explanation_title_label.text() == "单步讲解: 已关闭"
    assert "勾选“开启单步讲解模式”" in window.teaching_explanation_detail_label.text()


def test_human_step_mode_advances_one_move_with_synced_text(qtbot) -> None:
    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    qtbot.addWidget(window)
    window.show()

    scramble = "U R2 F B R B2 R U2 L B2 R U' D' R2 F R' L B2 U2 F2"
    state = apply_moves(CubeState.solved(), parse_scramble(scramble))
    result = solve_with_human_method(state)

    window._load_human_solution_into_view(result, "test")
    window.playback_mode_combo.setCurrentIndex(window.playback_mode_combo.findData("step"))
    start_index = window.animation.current_index
    window.button_play_pause.click()

    qtbot.waitUntil(lambda: window.animation.current_index > start_index, timeout=5000)

    assert window.playback_mode_combo.currentData() == "step"
    assert window.button_play_pause.text() == "下一步"
    assert window.next_hint_title_label.text().startswith("下一步提示:")
    assert window.teaching_explanation_title_label.text().startswith("单步讲解:")


def test_human_stage_navigation_does_not_autoplay_next_stage(qtbot) -> None:
    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    qtbot.addWidget(window)
    window.show()

    scramble = "U R2 F B R B2 R U2 L B2 R U' D' R2 F R' L B2 U2 F2"
    state = apply_moves(CubeState.solved(), parse_scramble(scramble))
    result = solve_with_human_method(state)

    window._load_human_solution_into_view(result, "test")
    first_stage = window.human_stage_ranges[0]
    second_stage = window.human_stage_ranges[1]

    window.playback_mode_combo.setCurrentIndex(window.playback_mode_combo.findData("continuous"))
    window.button_play_current_stage.click()
    qtbot.waitUntil(lambda: not window.animation.is_playing, timeout=5000)

    assert window.animation.current_index == first_stage.end_step - 1
    assert window.selected_human_stage_index == 0

    window.button_next.click()

    assert not window.animation.is_playing
    assert window.selected_human_stage_index in {0, 1}
    if window.selected_human_stage_index == 0:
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

    line_row = window.human_stage_ranges[f2l_stage_index].header_row + 1
    window.step_list.setCurrentRow(line_row)

    assert window.selected_human_stage_index == f2l_stage_index
    assert window.selected_human_range_index >= 0
    selected_range = window.human_play_ranges[window.selected_human_range_index]
    assert not selected_range.is_stage_header
    assert selected_range.line_index == 0

    if selected_range.end_step > selected_range.start_step:
        window.button_play_current_stage.click()
        qtbot.waitUntil(lambda: not window.animation.is_playing, timeout=5000)
        assert window.animation.current_index == selected_range.end_step - 1


def test_human_f2l_substep_hint_is_more_specific(qtbot) -> None:
    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    qtbot.addWidget(window)
    window.show()

    scramble = "U R2 F B R B2 R U2 L B2 R U' D' R2 F R' L B2 U2 F2"
    state = apply_moves(CubeState.solved(), parse_scramble(scramble))
    result = solve_with_human_method(state)

    window._load_human_solution_into_view(result, "test")

    f2l_stage_index = next(index for index, stage in enumerate(result.stages) if stage.stage_key == "F2L")
    line_row = window.human_stage_ranges[f2l_stage_index].header_row + 1
    window.step_list.setCurrentRow(line_row)

    assert window.selected_human_stage_index == f2l_stage_index
    assert "F2L / Pair 1" in window.next_hint_title_label.text()
    assert "目标槽位" in window.next_hint_detail_label.text()
    assert "之前完成的 pair" in window.teaching_explanation_detail_label.text()


def test_human_playback_keeps_f2l_substep_selection(qtbot) -> None:
    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    qtbot.addWidget(window)
    window.show()

    scramble = "U R2 F B R B2 R U2 L B2 R U' D' R2 F R' L B2 U2 F2"
    state = apply_moves(CubeState.solved(), parse_scramble(scramble))
    result = solve_with_human_method(state)

    window._load_human_solution_into_view(result, "test")
    f2l_stage_index = next(index for index, stage in enumerate(result.stages) if stage.stage_key == "F2L")
    line_row = window.human_stage_ranges[f2l_stage_index].header_row + 1
    window.step_list.setCurrentRow(line_row)
    selected_before = window.selected_human_range_index
    selected_range = window.human_play_ranges[selected_before]

    window.button_play_current_stage.click()
    qtbot.waitUntil(lambda: not window.animation.is_playing, timeout=5000)

    assert window.selected_human_range_index == selected_before
    assert window.animation.current_index == selected_range.end_step - 1


def test_human_playback_keeps_current_selection_after_finish(qtbot) -> None:
    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    qtbot.addWidget(window)
    window.show()

    scramble = "U R2 F B R B2 R U2 L B2 R U' D' R2 F R' L B2 U2 F2"
    state = apply_moves(CubeState.solved(), parse_scramble(scramble))
    result = solve_with_human_method(state)

    window._load_human_solution_into_view(result, "test")
    f2l_stage_index = next(index for index, stage in enumerate(result.stages) if stage.stage_key == "F2L")
    line_row = window.human_stage_ranges[f2l_stage_index].header_row + 1
    window.step_list.setCurrentRow(line_row)
    selected_before = window.selected_human_range_index

    window.button_play_current_stage.click()
    qtbot.waitUntil(lambda: not window.animation.is_playing, timeout=5000)

    assert window.selected_human_range_index == selected_before
    assert window.selected_human_stage_index == f2l_stage_index
    assert window.step_list.currentRow() == line_row


def test_human_loop_range_mode_restarts_current_module(qtbot) -> None:
    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    qtbot.addWidget(window)
    window.show()

    scramble = "U R2 F B R B2 R U2 L B2 R U' D' R2 F R' L B2 U2 F2"
    state = apply_moves(CubeState.solved(), parse_scramble(scramble))
    result = solve_with_human_method(state)

    window._load_human_solution_into_view(result, "test")
    window.playback_mode_combo.setCurrentIndex(window.playback_mode_combo.findData("loop-range"))
    selected_range = window.human_play_ranges[window.selected_human_range_index]
    window.button_play_current_stage.click()
    qtbot.waitUntil(
        lambda: window.animation.is_playing and window.animation.current_index >= selected_range.start_step,
        timeout=5000,
    )
    first_index = window.animation.current_index
    qtbot.wait(900)
    second_index = window.animation.current_index

    assert window.animation.is_playing
    assert window.button_play_current_stage.text() == "循环当前模块"
    assert selected_range.start_step <= first_index < selected_range.end_step
    assert selected_range.start_step <= second_index < selected_range.end_step
    assert first_index != second_index or second_index == selected_range.start_step
