from __future__ import annotations

import sys
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from threading import Event
from time import perf_counter

from PySide6.QtCore import QObject, QRunnable, Qt, QThreadPool, QSettings, Signal
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QInputDialog,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
)

from .animation import AnimationController
from .cube import apply_move, apply_moves, parse_scramble, random_scramble
from .domain import CubeState, FaceletState, Move, SolutionStep, build_solution_steps
from .facelets import CORNER_FACELETS, EDGE_FACELETS, cube_state_to_facelets, facelets_to_string, string_to_facelets
from .gl_widget import CubeOpenGLWidget
from .human_solver import HumanSolveResult, HumanSolveStage, solve_with_human_method
from .orientation import CubeOrientation
from .playback import PlaybackStep, apply_playback_step, build_playback_steps, build_playback_steps_from_moves
from .quality import SolveQualityMetrics, evaluate_human_solution, evaluate_machine_solution
from .services.history_service import (
    build_state_history_view,
    can_redo,
    can_undo,
    initialize_state_history,
    record_state_history,
)
from .settings import AppSettingsState, SETTINGS_APP, SETTINGS_ORG
from .services.settings_service import load_app_settings, save_app_settings
from .services.solve_history_service import build_solve_history_view, has_selected_solve_history
from .services.status_service import build_idle_status, build_quality_display, build_validation_display
from .services.state_io import load_facelets_from_file, save_facelets_to_file, save_text_to_file
from .solver import TwoPhaseSolver
from .ui.layout import build_main_window_ui
from .ui.solution_view import HumanSolverDisplayItem, HumanStagePlaybackRange, build_human_display_items
from .validation import CubeValidator


class SolverMode(StrEnum):
    MACHINE = "machine"
    HUMAN = "human"


@dataclass
class SolverResult:
    steps: list[SolutionStep]
    elapsed: float
    solved_state: CubeState


@dataclass(frozen=True)
class StateHistoryEntry:
    facelets: FaceletState
    label: str


@dataclass(frozen=True)
class SolveHistoryEntry:
    move_count: int
    elapsed: float
    initial_state: CubeState
    steps: tuple[SolutionStep, ...]
    solver_mode: SolverMode = SolverMode.MACHINE
    human_stages: tuple[HumanSolveStage, ...] = ()
    quality: SolveQualityMetrics | None = None


class SolverWorkerSignals(QObject):
    finished = Signal(object)
    failed = Signal(str)


class SolverWorker(QRunnable):
    def __init__(self, cube_state: CubeState, cancel_token: Event, solver_mode: SolverMode) -> None:
        super().__init__()
        self.cube_state = cube_state
        self.cancel_token = cancel_token
        self.solver_mode = solver_mode
        self.signals = SolverWorkerSignals()

    def run(self) -> None:
        try:
            if self.solver_mode == SolverMode.HUMAN:
                result = solve_with_human_method(self.cube_state, cancel_token=self.cancel_token)
                self.signals.finished.emit(result)
                return

            started = perf_counter()
            solver = TwoPhaseSolver()
            steps = solver.solve(self.cube_state, cancel_token=self.cancel_token)
            elapsed = perf_counter() - started
            solved_state = apply_moves(self.cube_state, [step.move for step in steps])
            self.signals.finished.emit(SolverResult(steps, elapsed, solved_state))
        except InterruptedError:
            self.signals.failed.emit("求解已取消。")
        except Exception as exc:  # pragma: no cover
            self.signals.failed.emit(str(exc))


class MainWindow(QMainWindow):
    MAX_STATE_HISTORY = 12
    MAX_SOLVE_HISTORY = 8
    INVALID_EXAMPLES = (
        ("corner-twist", "单角扭转", "模拟一个角块三色顺序录反。"),
        ("edge-flip", "单棱翻转", "模拟一条棱块双色顺序录反。"),
        ("corner-swap", "角块互换奇偶错误", "模拟两个角块整体位置互换。"),
        ("edge-swap", "棱块互换奇偶错误", "模拟两条棱块整体位置互换。"),
        ("color-count", "两颜色数量错误", "模拟两个面的颜色数量不再是 9。"),
        ("center-changed", "中心块被修改", "模拟中心块颜色被手动改错。"),
        ("corner-combination", "角块颜色组合非法", "模拟一个角块出现不存在的三色组合。"),
        ("edge-combination", "棱块颜色组合非法", "模拟一条棱块出现不存在的双色组合。"),
    )

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("三阶魔方求解器")
        self.resize(1460, 860)
        self.thread_pool = QThreadPool.globalInstance()
        self.cancel_token = Event()
        self.initial_cube_state = CubeState.solved()
        self.current_steps: list[SolutionStep] = []
        self.current_playback_steps: list[PlaybackStep] = []
        self.current_human_items: list[HumanSolverDisplayItem] = []
        self.current_human_stage_ranges: list[HumanStagePlaybackRange] = []
        self.current_human_playback_ranges: list[HumanStagePlaybackRange] = []
        self.current_human_row_to_range_index: dict[int, int] = {}
        self.current_human_unsupported_tokens: tuple[str, ...] = ()
        self.current_human_stage_index = -1
        self.current_human_range_index = -1
        self._human_stage_sync_with_animation = False
        self._suppress_human_row_sync = False
        self.current_scramble_moves: list[Move] = []
        self.current_scramble_text = "-"
        self._history_entries: list[StateHistoryEntry] = []
        self._history_index = -1
        self._history_restoring = True
        self._pending_history_label: str | None = None
        self._solve_history_entries: list[SolveHistoryEntry] = []
        self._settings = QSettings(SETTINGS_ORG, SETTINGS_APP, self)
        self._build_ui()
        self._connect_signals()
        self._restore_settings()
        self._sync_from_facelets(FaceletState.solved())
        self._history_restoring = False
        self._initialize_history(FaceletState.solved())

    def _build_ui(self) -> None:
        build_main_window_ui(self)

    def _connect_signals(self) -> None:
        self.palette.colorChanged.connect(self.editor.set_current_color)
        self.editor.faceletsChanged.connect(self._sync_from_facelets)
        self.button_clear.clicked.connect(self._clear_facelets)
        self.button_solved.clicked.connect(self._restore_solved_state)
        self.button_random.clicked.connect(self._on_random_scramble)
        self.button_copy_scramble.clicked.connect(self._copy_scramble)
        self.button_import_scramble.clicked.connect(self._import_scramble)
        self.button_replay_scramble.clicked.connect(self._replay_scramble)
        self.button_undo.clicked.connect(self._undo_history)
        self.button_redo.clicked.connect(self._redo_history)
        self.button_import_state.clicked.connect(self._import_state)
        self.button_export_state.clicked.connect(self._export_current_state)
        self.button_import_state_file.clicked.connect(self._import_state_file)
        self.button_export_state_file.clicked.connect(self._export_state_file)
        self.state_history_list.itemDoubleClicked.connect(self._restore_selected_history_item)
        self.solve_history_list.itemDoubleClicked.connect(self._replay_selected_solve_history)
        self.solve_history_list.currentRowChanged.connect(lambda _row: self._refresh_solve_history_actions())
        self.button_replay_history_solution.clicked.connect(self._replay_selected_solve_history)
        self.button_copy_history_solution.clicked.connect(self._copy_selected_solve_history)
        self.step_list.currentRowChanged.connect(self._on_step_list_row_changed)
        for code, button in self.invalid_buttons.items():
            button.clicked.connect(lambda _checked=False, invalid_code=code: self._on_invalid_example(invalid_code))
        self.action_new.triggered.connect(self._new_state)
        self.action_validate.triggered.connect(self._on_validate)
        self.action_solve.triggered.connect(self._on_solve)
        self.action_import_state.triggered.connect(self._import_state)
        self.action_import_state_file.triggered.connect(self._import_state_file)
        self.action_export_state_file.triggered.connect(self._export_state_file)
        self.action_export_solution_file.triggered.connect(self._export_solution_file)
        self.action_apply_current.triggered.connect(self._apply_current_step_to_3d)
        self.action_reset_view.triggered.connect(self.gl_widget.reset_view)
        self.button_prev.clicked.connect(self._on_prev_clicked)
        self.button_next.clicked.connect(self._on_next_clicked)
        self.button_play_pause.clicked.connect(self._toggle_play_pause)
        self.button_stop.clicked.connect(self._on_stop_clicked)
        self.button_play_current_stage.clicked.connect(self._play_current_human_stage)
        self.radio_continuous.toggled.connect(self.animation.set_continuous_mode)
        self.speed_slider.valueChanged.connect(lambda value: self.animation.set_speed_multiplier(value / 100.0))
        self.animation.stateUpdated.connect(self.gl_widget.set_animation_state)
        self.animation.stepChanged.connect(self._highlight_step)
        self.animation.playbackFinished.connect(self._on_playback_finished)
        self.solver_mode_combo.currentIndexChanged.connect(self._on_solver_mode_changed)

    def _sync_from_facelets(self, facelets: FaceletState) -> None:
        self._record_history_entry(facelets)
        self.color_counts.update_counts(facelets)
        complete = all(value == 9 for value in facelets.color_counts().values())
        self.action_solve.setEnabled(complete)

        validation = CubeValidator.validate(facelets)
        validation_text, fix_text = build_validation_display(validation)
        self.validation_label.setText(validation_text)
        self.fix_hint_label.setText(fix_text)
        quality_text, quality_detail = build_quality_display(None)
        self.quality_label.setText(quality_text)
        self.quality_detail_label.setText(quality_detail)
        self.editor.set_highlight_indices(validation.highlight_indices)
        self.gl_widget.set_facelet_preview(facelets, validation.highlight_indices)
        if validation.ok and validation.cube_state is not None:
            self.initial_cube_state = validation.cube_state
            self.gl_widget.set_animation_state(validation.cube_state, CubeOrientation.identity(), None, 1.0)
            self._reset_solution_view(validation.cube_state)
        else:
            self._reset_solution_view(CubeState.solved())
        idle_status, idle_elapsed = build_idle_status()
        self.solve_status_label.setText(idle_status)
        self.elapsed_label.setText(idle_elapsed)

    def _initialize_history(self, facelets: FaceletState) -> None:
        self._history_entries, self._history_index = initialize_state_history(facelets)
        self._refresh_history_panel()

    def _record_history_entry(self, facelets: FaceletState) -> None:
        if self._history_restoring:
            self._pending_history_label = None
            return
        label = self._pending_history_label or "手工编辑"
        self._pending_history_label = None
        if 0 <= self._history_index < len(self._history_entries):
            current = self._history_entries[self._history_index]
            if current.facelets == facelets:
                self._refresh_history_panel()
                return
        self._history_entries, self._history_index, changed = record_state_history(
            self._history_entries,
            self._history_index,
            facelets,
            label,
            self.MAX_STATE_HISTORY,
        )
        if changed:
            self._refresh_history_panel()
        else:
            self._refresh_history_panel()

    def _refresh_history_panel(self) -> None:
        self.button_undo.setEnabled(can_undo(self._history_index))
        self.button_redo.setEnabled(can_redo(self._history_entries, self._history_index))
        self.state_history_list.clear()
        current_row = -1
        for display_row, item_data in enumerate(build_state_history_view(self._history_entries, self._history_index)):
            item = QListWidgetItem(item_data.text)
            item.setData(Qt.ItemDataRole.UserRole, item_data.history_index)
            self.state_history_list.addItem(item)
            if item_data.is_current:
                current_row = display_row
        if current_row >= 0:
            self.state_history_list.setCurrentRow(current_row)

    def _refresh_solve_history_panel(self) -> None:
        self.solve_history_list.clear()
        for view_item in build_solve_history_view(self._solve_history_entries):
            item = QListWidgetItem(view_item.text)
            item.setData(Qt.ItemDataRole.UserRole, view_item.history_index)
            self.solve_history_list.addItem(item)
        if self.solve_history_list.count() > 0:
            self.solve_history_list.setCurrentRow(0)
        self._refresh_solve_history_actions()

    def _refresh_solve_history_actions(self) -> None:
        enabled = has_selected_solve_history(self.solve_history_list.currentItem())
        self.button_replay_history_solution.setEnabled(enabled)
        self.button_copy_history_solution.setEnabled(enabled)

    def _set_facelets_with_history(self, facelets: FaceletState, label: str) -> None:
        self._pending_history_label = label
        self.editor.set_facelets(facelets)

    def _reset_solution_view(self, initial_state: CubeState) -> None:
        self.current_steps = []
        self.current_playback_steps = []
        self.current_human_items = []
        self.current_human_stage_ranges = []
        self.current_human_unsupported_tokens = ()
        self.current_human_stage_index = -1
        self._human_stage_sync_with_animation = False
        self.step_list.clear()
        self.animation.load_steps([], initial_state)
        self.button_play_pause.setText("播放")
        quality_text, quality_detail = build_quality_display(None)
        self.quality_label.setText(quality_text)
        self.quality_detail_label.setText(quality_detail)
        self._set_current_human_stage(-1)
        self._update_playback_controls()

    def _load_solution_into_view(self, steps: list[SolutionStep], initial_state: CubeState, status_text: str) -> None:
        self.initial_cube_state = initial_state
        self.current_steps = steps
        self.current_playback_steps = build_playback_steps(step.notation for step in steps)
        self.current_human_items = []
        self.current_human_stage_ranges = []
        self.current_human_unsupported_tokens = ()
        self.current_human_stage_index = -1
        self._human_stage_sync_with_animation = False
        self.step_list.clear()
        for step in steps:
            QListWidgetItem(f"{step.index}. {step.notation} {step.description_zh}", self.step_list)
        self.animation.load_steps(self.current_playback_steps, initial_state)
        self.solve_status_label.setText(status_text)
        self.button_play_pause.setText("播放")
        quality = evaluate_machine_solution(steps)
        quality_text, quality_detail = build_quality_display(quality)
        self.quality_label.setText(quality_text)
        self.quality_detail_label.setText(quality_detail)
        self._set_current_human_stage(-1)
        self._update_playback_controls()

    def _load_human_solution_into_view(
        self,
        result: HumanSolveResult,
        status_text: str,
    ) -> None:
        self.initial_cube_state = result.initial_state
        self.current_steps = []
        self.current_playback_steps = list(result.playback_steps)
        self.current_human_items = []
        self.current_human_stage_ranges = []
        self.current_human_playback_ranges = []
        self.current_human_row_to_range_index = {}
        self.current_human_unsupported_tokens = result.unsupported_tokens
        self.current_human_stage_index = -1
        self.current_human_range_index = -1
        self._human_stage_sync_with_animation = False
        self.step_list.clear()
        self.current_human_items = build_human_display_items(result.stages)
        for stage_index, stage in enumerate(result.stages):
            header_row = self.step_list.count()
            item = QListWidgetItem(stage.display_title)
            item.setToolTip(stage.display_tooltip)
            self.step_list.addItem(item)
            self.current_human_stage_ranges.append(
                HumanStagePlaybackRange(
                    stage_index=stage_index,
                    title=stage.title,
                    header_row=header_row,
                    start_step=stage.start_step,
                    end_step=stage.end_step,
                    line_index=-1,
                    is_stage_header=True,
                )
            )
            self.current_human_playback_ranges.append(self.current_human_stage_ranges[-1])
            self.current_human_row_to_range_index[header_row] = len(self.current_human_playback_ranges) - 1
            expand_line_ranges = stage.stage_key == "F2L" or len(stage.lines) > 1
            for line_index, line in enumerate(stage.display_lines):
                row = self.step_list.count()
                line_item = QListWidgetItem(f"  {line}")
                if line_index < len(stage.lines):
                    line_item.setToolTip(stage.lines[line_index].source_text or stage.lines[line_index].display_text)
                    if expand_line_ranges:
                        line_data = stage.lines[line_index]
                        self.current_human_playback_ranges.append(
                            HumanStagePlaybackRange(
                                stage_index=stage_index,
                                title=f"{stage.title} / {line_data.display_text}",
                                header_row=row,
                                start_step=line_data.start_step,
                                end_step=line_data.end_step,
                                line_index=line_index,
                                is_stage_header=False,
                            )
                        )
                        self.current_human_row_to_range_index[row] = len(self.current_human_playback_ranges) - 1
                self.step_list.addItem(line_item)
        if result.unsupported_tokens:
            blocked_item = QListWidgetItem(f"[动画未接入] {', '.join(result.unsupported_tokens)}")
            blocked_item.setToolTip("当前人类解法包含未接入的宽体或切片动作，动画将只播放可支持部分。")
            self.step_list.addItem(blocked_item)
        self.animation.load_steps(self.current_playback_steps, result.initial_state)
        self.solve_status_label.setText(status_text)
        self.button_play_pause.setText("播放")
        quality = evaluate_human_solution(result.stages)
        quality_text, quality_detail = build_quality_display(quality)
        self.quality_label.setText(quality_text)
        self.quality_detail_label.setText(quality_detail)
        self._select_human_range(0 if self.current_human_playback_ranges else -1)
        self._update_playback_controls()

    def _restore_settings(self) -> None:
        state = load_app_settings(self._settings)
        self.resize(state.window_width, state.window_height)
        self.speed_slider.setValue(state.speed_percent)
        mode_index = 1 if state.solver_mode == SolverMode.HUMAN else 0
        self.solver_mode_combo.setCurrentIndex(mode_index)
        self.radio_continuous.setChecked(state.continuous)
        self.radio_step.setChecked(not state.continuous)

    def _save_settings(self) -> None:
        save_app_settings(
            self._settings,
            AppSettingsState(
                window_width=self.width(),
                window_height=self.height(),
                speed_percent=self.speed_slider.value(),
                solver_mode=str(self._selected_solver_mode()),
                continuous=self.radio_continuous.isChecked(),
            ),
        )

    def closeEvent(self, event) -> None:  # type: ignore[override]
        self._save_settings()
        super().closeEvent(event)

    def _selected_solver_mode(self) -> SolverMode:
        data = self.solver_mode_combo.currentData()
        if isinstance(data, SolverMode):
            return data
        if isinstance(data, str):
            try:
                return SolverMode(data)
            except ValueError:
                return SolverMode.MACHINE
        return SolverMode.MACHINE

    def _update_playback_controls(self) -> None:
        animation_enabled = bool(self.current_playback_steps)
        self.button_play_pause.setEnabled(animation_enabled)
        self.button_stop.setEnabled(animation_enabled)
        self.radio_continuous.setEnabled(animation_enabled)
        self.radio_step.setEnabled(animation_enabled)
        self.speed_slider.setEnabled(animation_enabled)
        self.action_apply_current.setEnabled(animation_enabled and not self.current_human_items)
        if self.current_human_items:
            browse_enabled = animation_enabled and not self.animation.is_playing
            self.button_prev.setEnabled(browse_enabled and self.current_human_range_index > 0)
            self.button_next.setEnabled(
                browse_enabled and 0 <= self.current_human_range_index < len(self.current_human_playback_ranges) - 1
            )
            self.button_play_current_stage.setEnabled(browse_enabled and self._can_play_current_human_stage())
        else:
            self.button_prev.setEnabled(animation_enabled)
            self.button_next.setEnabled(animation_enabled)
            self.button_play_current_stage.setEnabled(False)
        tooltip = ""
        if self.current_human_unsupported_tokens:
            tooltip = f"当前人类解法包含未接入动作: {', '.join(self.current_human_unsupported_tokens)}，动画仅播放可支持部分。"
        for widget in (
            self.button_prev,
            self.button_next,
            self.button_play_pause,
            self.button_stop,
            self.radio_continuous,
            self.radio_step,
            self.speed_slider,
        ):
            widget.setToolTip(tooltip)
        self.button_play_current_stage.setToolTip(self._current_human_stage_tooltip())

    def _restore_history_index(self, history_index: int) -> None:
        if not (0 <= history_index < len(self._history_entries)):
            return
        self._history_restoring = True
        self._history_index = history_index
        self.editor.set_facelets(self._history_entries[history_index].facelets)
        self._history_restoring = False
        self._refresh_history_panel()

    def _undo_history(self) -> None:
        if self._history_index <= 0:
            return
        self._restore_history_index(self._history_index - 1)
        self.status_bar.showMessage("已撤销到上一条状态。", 3000)

    def _redo_history(self) -> None:
        if self._history_index >= len(self._history_entries) - 1:
            return
        self._restore_history_index(self._history_index + 1)
        self.status_bar.showMessage("已重做到下一条状态。", 3000)

    def _restore_selected_history_item(self, item: QListWidgetItem) -> None:
        history_index = item.data(Qt.ItemDataRole.UserRole)
        if not isinstance(history_index, int):
            return
        self._restore_history_index(history_index)
        self.status_bar.showMessage("已恢复所选历史快照。", 3000)

    def _selected_solve_history_entry(self) -> SolveHistoryEntry | None:
        item = self.solve_history_list.currentItem()
        if item is None:
            return None
        history_index = item.data(Qt.ItemDataRole.UserRole)
        if not isinstance(history_index, int):
            return None
        if not (0 <= history_index < len(self._solve_history_entries)):
            return None
        return self._solve_history_entries[history_index]

    def _new_state(self) -> None:
        self._set_facelets_with_history(FaceletState.solved(), "新建已解状态")
        self._clear_scramble_state()

    def _restore_solved_state(self) -> None:
        self._set_facelets_with_history(FaceletState.solved(), "恢复已解")
        self._clear_scramble_state()

    def _import_state(self) -> None:
        current_text = facelets_to_string(self.editor.facelets())
        text, accepted = QInputDialog.getMultiLineText(
            self,
            "导入状态",
            "请输入 54 位状态字符串，仅允许 U R F D L B：",
            current_text,
        )
        if not accepted:
            return
        try:
            facelets = string_to_facelets(text)
        except ValueError as exc:
            QMessageBox.warning(self, "导入失败", str(exc))
            return
        self.current_scramble_moves = []
        self.current_scramble_text = "-"
        self.scramble_label.setText("-")
        self._set_facelets_with_history(facelets, "导入状态")
        self.invalid_status_label.setText("当前示例: 无")
        self.invalid_help_label.setText("说明: 点击下方按钮生成指定非法状态。")
        self.status_bar.showMessage("已导入状态字符串。", 4000)

    def _import_state_file(self) -> None:
        path, _filter = QFileDialog.getOpenFileName(
            self,
            "导入状态文件",
            "",
            "状态文件 (*.txt *.cube);;文本文件 (*.txt);;所有文件 (*.*)",
        )
        if not path:
            return
        try:
            facelets = load_facelets_from_file(path)
        except Exception as exc:
            QMessageBox.warning(self, "导入失败", str(exc))
            return
        self.current_scramble_moves = []
        self.current_scramble_text = "-"
        self.scramble_label.setText("-")
        self._set_facelets_with_history(facelets, "导入状态文件")
        self.invalid_status_label.setText("当前示例: 无")
        self.invalid_help_label.setText("说明: 点击下方按钮生成指定非法状态。")
        self.status_bar.showMessage(f"已导入状态文件: {Path(path).name}", 4000)

    def _export_current_state(self) -> None:
        text = facelets_to_string(self.editor.facelets())
        QApplication.clipboard().setText(text)
        self.status_bar.showMessage("已复制当前状态字符串。", 4000)

    def _export_state_file(self) -> None:
        path, _filter = QFileDialog.getSaveFileName(
            self,
            "导出状态文件",
            "cube_state.txt",
            "状态文件 (*.txt *.cube);;文本文件 (*.txt)",
        )
        if not path:
            return
        try:
            save_facelets_to_file(path, self.editor.facelets())
        except Exception as exc:
            QMessageBox.warning(self, "导出失败", str(exc))
            return
        self.status_bar.showMessage(f"已导出状态文件: {Path(path).name}", 4000)

    def _export_solution_file(self) -> None:
        if self.current_human_items:
            content = "\n\n".join(
                f"{item.title}\n{item.detail or item.description_zh}" for item in self.current_human_items
            ) or "(已解，无阶段)"
            default_name = "human_solution.txt"
        else:
            content = " ".join(step.notation for step in self.current_steps) or "(已解，无步骤)"
            default_name = "solution.txt"
        path, _filter = QFileDialog.getSaveFileName(
            self,
            "导出解法文件",
            default_name,
            "文本文件 (*.txt);;所有文件 (*.*)",
        )
        if not path:
            return
        try:
            save_text_to_file(path, content)
        except Exception as exc:
            QMessageBox.warning(self, "导出失败", str(exc))
            return
        self.status_bar.showMessage(f"已导出解法文件: {Path(path).name}", 4000)

    def _clear_scramble_state(self) -> None:
        self.current_scramble_moves = []
        self.current_scramble_text = "-"
        self.scramble_label.setText("-")

    def _clear_facelets(self) -> None:
        self._pending_history_label = "清空录入"
        self.editor.clear_non_centers()

    def _on_random_scramble(self) -> None:
        scramble = random_scramble()
        state = apply_moves(CubeState.solved(), scramble)
        self.current_scramble_moves = scramble
        self.current_scramble_text = " ".join(move.notation for move in scramble)
        self.scramble_label.setText(self.current_scramble_text)
        self._set_facelets_with_history(cube_state_to_facelets(state), "随机打乱")
        self.invalid_status_label.setText("当前示例: 无")
        self.invalid_help_label.setText("说明: 点击下方按钮生成指定非法状态。")
        self.status_bar.showMessage(f"已生成随机打乱: {self.current_scramble_text}", 8000)

    def _copy_scramble(self) -> None:
        if self.current_scramble_text == "-":
            self.status_bar.showMessage("当前没有可复制的打乱。", 3000)
            return
        QApplication.clipboard().setText(self.current_scramble_text)
        self.status_bar.showMessage("已复制当前打乱。", 3000)

    def _import_scramble(self) -> None:
        text, accepted = QInputDialog.getMultiLineText(
            self,
            "导入打乱",
            "请输入打乱记号，例如：R U R' U'",
            self.current_scramble_text if self.current_scramble_text != "-" else "",
        )
        if not accepted:
            return
        try:
            scramble = parse_scramble(text)
        except ValueError as exc:
            QMessageBox.warning(self, "导入失败", str(exc))
            return
        state = apply_moves(CubeState.solved(), scramble)
        self.current_scramble_moves = scramble
        self.current_scramble_text = " ".join(move.notation for move in scramble) or "-"
        self.scramble_label.setText(self.current_scramble_text)
        self._set_facelets_with_history(cube_state_to_facelets(state), "导入打乱")
        self.invalid_status_label.setText("当前示例: 无")
        self.invalid_help_label.setText("说明: 点击下方按钮生成指定非法状态。")
        self.status_bar.showMessage("已导入打乱。", 4000)

    def _replay_scramble(self) -> None:
        if not self.current_scramble_moves:
            self.status_bar.showMessage("当前没有可回放的打乱。", 3000)
            return
        self.animation.load_steps(build_playback_steps_from_moves(self.current_scramble_moves), CubeState.solved())
        self.step_list.clearSelection()
        self.button_play_pause.setText("暂停")
        self.animation.play()
        self.status_bar.showMessage("正在回放当前打乱。", 3000)

    def _replay_selected_solve_history(self) -> None:
        entry = self._selected_solve_history_entry()
        if entry is None:
            self.status_bar.showMessage("请先选择一条求解记录。", 3000)
            return
        if entry.solver_mode == SolverMode.HUMAN:
            self._load_human_solution_into_view(
                HumanSolveResult(
                    stages=entry.human_stages,
                    elapsed=entry.elapsed,
                    raw_output="",
                    initial_state=entry.initial_state,
                    solved_state=CubeState.solved(),
                ),
                f"已载入历史人类解法，共 {entry.move_count} 个阶段",
            )
            self.status_bar.showMessage("已载入所选人类解法。", 3000)
            return
        steps = list(entry.steps)
        self._load_solution_into_view(steps, entry.initial_state, f"已载入历史解法，共 {entry.move_count} 步")
        self.animation.play()
        self.button_play_pause.setText("暂停")
        self.status_bar.showMessage("正在回看所选解法。", 3000)

    def _copy_selected_solve_history(self) -> None:
        entry = self._selected_solve_history_entry()
        if entry is None:
            self.status_bar.showMessage("请先选择一条求解记录。", 3000)
            return
        if entry.solver_mode == SolverMode.HUMAN:
            solution_text = "\n\n".join(
                f"{stage.title}\n{stage.algorithm_text or '此阶段已完成，无需额外公式。'}"
                for stage in entry.human_stages
            ) or "(已解，无阶段)"
        else:
            solution_text = " ".join(step.notation for step in entry.steps) or "(已解，无步骤)"
        QApplication.clipboard().setText(solution_text)
        self.status_bar.showMessage("已复制所选解法。", 3000)

    def _on_invalid_example(self, example_type: str) -> None:
        facelets = cube_state_to_facelets(CubeState.solved())
        stickers = list(facelets.stickers)

        if example_type == "corner-twist":
            indices = CORNER_FACELETS[0]
            colors = [stickers[index] for index in indices]
            rotated = [colors[1], colors[2], colors[0]]
            for index, color in zip(indices, rotated):
                stickers[index] = color
            label = "单角扭转"
        elif example_type == "edge-flip":
            indices = EDGE_FACELETS[0]
            stickers[indices[0]], stickers[indices[1]] = stickers[indices[1]], stickers[indices[0]]
            label = "单棱翻转"
        elif example_type == "corner-swap":
            a_corner = CORNER_FACELETS[0]
            b_corner = CORNER_FACELETS[1]
            for left, right in zip(a_corner, b_corner):
                stickers[left], stickers[right] = stickers[right], stickers[left]
            label = "角块互换奇偶错误"
        elif example_type == "edge-swap":
            a_edge = EDGE_FACELETS[0]
            b_edge = EDGE_FACELETS[1]
            for left, right in zip(a_edge, b_edge):
                stickers[left], stickers[right] = stickers[right], stickers[left]
            label = "棱块互换奇偶错误"
        elif example_type == "color-count":
            stickers[0] = "R"
            stickers[9] = "U"
            label = "颜色数量错误"
        elif example_type == "center-changed":
            stickers[4] = "R"
            label = "中心块被修改"
        elif example_type == "corner-combination":
            indices = CORNER_FACELETS[0]
            stickers[indices[0]] = "U"
            stickers[indices[1]] = "U"
            stickers[indices[2]] = "R"
            label = "角块颜色组合非法"
        else:
            indices = EDGE_FACELETS[0]
            stickers[indices[0]] = "U"
            stickers[indices[1]] = "U"
            label = "棱块颜色组合非法"

        self._set_facelets_with_history(FaceletState(tuple(stickers)), label)
        description = next(description for code, _title, description in self.INVALID_EXAMPLES if code == example_type)
        self.invalid_status_label.setText(f"当前示例: {label}")
        self.invalid_help_label.setText(f"说明: {description}")
        self.status_bar.showMessage(f"已生成错误示例: {label}", 8000)

    def _on_validate(self) -> None:
        validation = CubeValidator.validate(self.editor.facelets())
        self.validation_label.setText(validation.message)
        self.fix_hint_label.setText(f"纠错建议: {validation.suggested_fix or '-'}")
        self.editor.set_highlight_indices(validation.highlight_indices)
        self.gl_widget.set_facelet_preview(self.editor.facelets(), validation.highlight_indices)
        self.status_bar.showMessage(validation.message, 5000)

    def _on_solve(self) -> None:
        validation = CubeValidator.validate(self.editor.facelets())
        if not validation.ok or validation.cube_state is None:
            QMessageBox.warning(self, "无法求解", validation.message)
            return

        self.cancel_token = Event()
        solver_mode = self._selected_solver_mode()
        worker = SolverWorker(validation.cube_state, self.cancel_token, solver_mode)
        worker.signals.finished.connect(self._on_solver_finished)
        worker.signals.failed.connect(self._on_solver_failed)
        self.solve_status_label.setText("求解中...")
        self.step_list.clear()
        self.thread_pool.start(worker)

    def _on_solver_finished(self, result: object) -> None:
        if isinstance(result, HumanSolveResult):
            if result.is_fully_animatable:
                status_text = f"已生成人类解法，共 {len(result.stages)} 个阶段，可直接播放"
            else:
                status_text = (
                    f"已生成人类解法，共 {len(result.stages)} 个阶段，"
                    f"已播放可支持部分，未支持动作: {', '.join(result.unsupported_tokens)}"
                )
            self._load_human_solution_into_view(result, status_text)
            self.elapsed_label.setText(f"耗时: {result.elapsed:.3f}s")
            self._solve_history_entries.append(
                SolveHistoryEntry(
                    move_count=len(result.stages),
                    elapsed=result.elapsed,
                    initial_state=result.initial_state,
                    steps=(),
                    solver_mode=SolverMode.HUMAN,
                    human_stages=result.stages,
                    quality=evaluate_human_solution(result.stages),
                )
            )
            self._solve_history_entries = self._solve_history_entries[-self.MAX_SOLVE_HISTORY :]
            self._refresh_solve_history_panel()
            self.status_bar.showMessage("人类求解结果已生成。", 5000)
            return

        if not isinstance(result, SolverResult):
            self._on_solver_failed("未知求解结果。")
            return
        self._load_solution_into_view(result.steps, self.initial_cube_state, f"已求解，共 {len(result.steps)} 步")
        self.elapsed_label.setText(f"耗时: {result.elapsed:.3f}s")
        self._solve_history_entries.append(
            SolveHistoryEntry(
                move_count=len(result.steps),
                elapsed=result.elapsed,
                initial_state=self.initial_cube_state,
                steps=tuple(result.steps),
                solver_mode=SolverMode.MACHINE,
                quality=evaluate_machine_solution(result.steps),
            )
        )
        self._solve_history_entries = self._solve_history_entries[-self.MAX_SOLVE_HISTORY :]
        self._refresh_solve_history_panel()
        self.status_bar.showMessage("求解完成。", 5000)

    def _on_solver_failed(self, message: str) -> None:
        self.solve_status_label.setText(message)
        self.status_bar.showMessage(message, 5000)

    def _apply_current_step_to_3d(self) -> None:
        if self.current_human_items:
            return
        row = self.step_list.currentRow()
        if row < 0 or row >= len(self.current_playback_steps):
            return
        state = self.initial_cube_state
        for step in self.current_playback_steps[: row + 1]:
            state = apply_playback_step(state, step)
        self.gl_widget.set_animation_state(state, CubeOrientation.identity(), None, 1.0)

    def _toggle_play_pause(self) -> None:
        if self.animation.is_playing:
            self.animation.pause()
            self._human_stage_sync_with_animation = False
            self.button_play_pause.setText("播放")
            self._update_playback_controls()
            return
        if self.current_human_items:
            self._human_stage_sync_with_animation = True
        self.animation.play()
        self.button_play_pause.setText("暂停")
        self._update_playback_controls()

    def _highlight_step(self, index: int) -> None:
        if self.current_human_items:
            if self._human_stage_sync_with_animation:
                self._select_human_range(self._human_range_index_for_step(index), seek_animation=False)
            if 0 <= self.current_human_range_index < len(self.current_human_playback_ranges):
                self._set_step_list_row_safely(
                    self.current_human_playback_ranges[self.current_human_range_index].header_row
                )
            else:
                self._clear_step_list_selection_safely()
            return
        if 0 <= index < self.step_list.count():
            self.step_list.setCurrentRow(index)
        else:
            self.step_list.clearSelection()

    def _on_solver_mode_changed(self) -> None:
        mode = self._selected_solver_mode()
        if mode == SolverMode.HUMAN:
            self.solve_status_label.setText("当前为人类求解（实验）。结果以阶段和公式文本展示。")
        else:
            self.solve_status_label.setText("尚未求解")

    def _human_stage_index_for_step(self, step_index: int) -> int:
        if not self.current_human_stage_ranges:
            return -1
        completed_steps = max(0, step_index + 1)
        for stage in self.current_human_stage_ranges:
            if completed_steps <= stage.end_step:
                return stage.stage_index
        return self.current_human_stage_ranges[-1].stage_index

    def _human_range_index_for_step(self, step_index: int) -> int:
        if not self.current_human_playback_ranges:
            return -1
        completed_steps = max(0, step_index + 1)
        last_nonempty = 0
        for range_index, playback_range in enumerate(self.current_human_playback_ranges):
            if playback_range.end_step > playback_range.start_step:
                last_nonempty = range_index
            if completed_steps <= playback_range.end_step and playback_range.end_step > playback_range.start_step:
                return range_index
        return last_nonempty

    def _set_current_human_stage(self, stage_index: int) -> None:
        self.current_human_stage_index = stage_index
        if not (0 <= stage_index < len(self.current_human_items)):
            self.stage_title_label.setText("当前阶段: -")
            self.stage_case_label.setText("阶段识别: -")
            self.stage_goal_label.setText("阶段目标: -")
            self.stage_hint_label.setText("观察提示: -")
            self._clear_step_list_selection_safely()
            return
        item = self.current_human_items[stage_index]
        self.stage_title_label.setText(f"当前阶段: {item.title}")
        self.stage_case_label.setText(f"阶段识别: {item.case_text}")
        self.stage_goal_label.setText(f"阶段目标: {item.goal_zh}")
        self.stage_hint_label.setText(f"观察提示: {item.recognition_hint}")

    def _set_current_human_selection(self, range_index: int) -> None:
        self.current_human_range_index = range_index
        if not (0 <= range_index < len(self.current_human_playback_ranges)):
            self._set_current_human_stage(-1)
            return
        playback_range = self.current_human_playback_ranges[range_index]
        self._set_current_human_stage(playback_range.stage_index)
        self._set_step_list_row_safely(playback_range.header_row)

    def _can_play_current_human_stage(self) -> bool:
        if not (0 <= self.current_human_range_index < len(self.current_human_playback_ranges)):
            return False
        stage_range = self.current_human_playback_ranges[self.current_human_range_index]
        return stage_range.end_step > stage_range.start_step

    def _current_human_stage_tooltip(self) -> str:
        if not self.current_human_items:
            return ""
        if not (0 <= self.current_human_range_index < len(self.current_human_playback_ranges)):
            return "当前没有可播放的人类解法阶段。"
        stage_range = self.current_human_playback_ranges[self.current_human_range_index]
        item = self.current_human_items[stage_range.stage_index]
        if stage_range.end_step <= stage_range.start_step:
            return f"{item.title} 当前没有可播放动作。"
        if not stage_range.is_stage_header:
            return f"播放当前子步骤: {stage_range.title}"
        return f"从 {item.title} 起始状态开始，自动播放到该阶段结束。"

    def _play_current_human_stage(self) -> None:
        if not self.current_human_items:
            self.status_bar.showMessage("当前不是人类教学解法视图。", 3000)
            return
        if not (0 <= self.current_human_range_index < len(self.current_human_playback_ranges)):
            self.status_bar.showMessage("当前没有可播放阶段。", 3000)
            return
        stage_range = self.current_human_playback_ranges[self.current_human_range_index]
        if stage_range.end_step <= stage_range.start_step:
            self.status_bar.showMessage("当前阶段没有转动动作。", 3000)
            return
        self._human_stage_sync_with_animation = True
        self.button_play_pause.setText("暂停")
        self.animation.play_range(stage_range.start_step, stage_range.end_step)
        self._update_playback_controls()
        self.status_bar.showMessage(f"正在播放阶段: {stage_range.title}", 3000)

    def _select_human_range(self, range_index: int, *, seek_animation: bool = True) -> None:
        if not (0 <= range_index < len(self.current_human_playback_ranges)):
            return
        self._human_stage_sync_with_animation = False
        self._set_current_human_selection(range_index)
        stage_range = self.current_human_playback_ranges[range_index]
        if seek_animation:
            self.animation.seek_to_index(stage_range.start_step - 1)
        self.button_play_pause.setText("播放")
        self._update_playback_controls()

    def _on_prev_clicked(self) -> None:
        if self.current_human_items:
            if self.animation.is_playing:
                self.status_bar.showMessage("请先暂停或等待当前阶段播放结束。", 3000)
                return
            if self.current_human_range_index <= 0:
                return
            self._select_human_range(self.current_human_range_index - 1)
            self.status_bar.showMessage("已切换到上一教学阶段。", 3000)
            return
        self.animation.step_backward()

    def _on_next_clicked(self) -> None:
        if self.current_human_items:
            if self.animation.is_playing:
                self.status_bar.showMessage("请先暂停或等待当前阶段播放结束。", 3000)
                return
            if self.current_human_range_index >= len(self.current_human_playback_ranges) - 1:
                return
            self._select_human_range(self.current_human_range_index + 1)
            self.status_bar.showMessage("已切换到下一教学阶段。", 3000)
            return
        self.animation.step_forward()

    def _on_stop_clicked(self) -> None:
        self.animation.stop()
        self.button_play_pause.setText("播放")
        if self.current_human_items:
            self._human_stage_sync_with_animation = False
            self._select_human_range(0 if self.current_human_playback_ranges else -1)
        self._update_playback_controls()

    def _on_playback_finished(self) -> None:
        self.button_play_pause.setText("播放")
        if self.current_human_items:
            self._human_stage_sync_with_animation = False
        self._update_playback_controls()

    def _on_step_list_row_changed(self, row: int) -> None:
        if not self.current_human_items:
            return
        if self._suppress_human_row_sync:
            return
        range_index = self.current_human_row_to_range_index.get(row)
        if range_index is None or range_index == self.current_human_range_index:
            return
        self._select_human_range(range_index)

    def _set_step_list_row_safely(self, row: int) -> None:
        if not (0 <= row < self.step_list.count()):
            return
        if self.step_list.currentRow() == row:
            return
        self._suppress_human_row_sync = True
        try:
            self.step_list.setCurrentRow(row)
        finally:
            self._suppress_human_row_sync = False

    def _clear_step_list_selection_safely(self) -> None:
        self._suppress_human_row_sync = True
        try:
            self.step_list.clearSelection()
        finally:
            self._suppress_human_row_sync = False


def main() -> int:
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
