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

from .core.cube import apply_moves, parse_scramble, random_scramble
from .core.domain import FACE_DISPLAY, CubeState, FaceletState, Move, SolutionStep
from .core.facelets import CORNER_FACELETS, EDGE_FACELETS, cube_state_to_facelets, facelets_to_string, string_to_facelets
from .core.orientation import CubeOrientation
from .core.playback import PlaybackStep, apply_playback_step, build_playback_steps, build_playback_steps_from_moves
from .core.quality import SolveQualityMetrics, evaluate_human_solution, evaluate_machine_solution
from .core.validation import CubeValidator
from .human.solver import HumanSolveResult, HumanSolveStage, solve_with_human_method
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
from .services.state_io import StateIOError, load_facelets_from_file, save_facelets_to_file, save_text_to_file
from .solvers.two_phase import TABLE_FILE, TwoPhaseSolver
from .ui.layout import build_main_window_ui
from .ui.solution_view import HumanSolverDisplayItem, HumanStagePlaybackRange, populate_human_solution_list


class SolverMode(StrEnum):
    MACHINE = "machine"
    HUMAN = "human"


class PlaybackMode(StrEnum):
    CONTINUOUS = "continuous"
    STEP = "step"
    LOOP_RANGE = "loop-range"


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
        self.current_human_stages: tuple[HumanSolveStage, ...] = ()
        self.human_stage_ranges: list[HumanStagePlaybackRange] = []
        self.human_play_ranges: list[HumanStagePlaybackRange] = []
        self.human_row_to_range_index: dict[int, int] = {}
        self.current_human_unsupported_tokens: tuple[str, ...] = ()
        self.playback_mode = PlaybackMode.CONTINUOUS
        self.selected_human_stage_index = -1
        self.selected_human_range_index = -1
        self._suppress_human_row_sync = False
        self._loop_range_active = False
        self.current_scramble_moves: list[Move] = []
        self.current_scramble_text = "-"
        self._history_entries: list[StateHistoryEntry] = []
        self._history_index = -1
        self._history_restoring = True
        self._pending_history_label: str | None = None
        self._solve_history_entries: list[SolveHistoryEntry] = []
        self._recent_state_file_path = ""
        self._recent_scramble_text = ""
        self._recent_export_state_file_path = ""
        self._recent_export_solution_file_path = ""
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
        self.button_reopen_recent_state_file.clicked.connect(self._reopen_recent_state_file)
        self.button_apply_recent_scramble.clicked.connect(self._apply_recent_scramble)
        self.step_list.currentRowChanged.connect(self._on_step_list_row_changed)
        for code, action in self.invalid_actions.items():
            action.triggered.connect(lambda _checked=False, invalid_code=code: self._on_invalid_example(invalid_code))
        self.action_new.triggered.connect(self._new_state)
        self.action_validate.triggered.connect(self._on_validate)
        self.action_solve.triggered.connect(self._on_solve)
        self.action_import_state.triggered.connect(self._import_state)
        self.action_import_state_file.triggered.connect(self._import_state_file)
        self.action_export_state_file.triggered.connect(self._export_state_file)
        self.action_export_solution_file.triggered.connect(self._export_solution_file)
        self.action_apply_current.triggered.connect(self._apply_current_step_to_3d)
        self.action_reset_view.triggered.connect(self.gl_widget.reset_view)
        self.action_invalid_restore_solved.triggered.connect(self._restore_solved_state)
        self.button_prev.clicked.connect(self._on_prev_clicked)
        self.button_next.clicked.connect(self._on_next_clicked)
        self.button_play_pause.clicked.connect(self._toggle_play_pause)
        self.button_stop.clicked.connect(self._on_stop_clicked)
        self.button_play_current_stage.clicked.connect(self._play_current_human_stage)
        self.teaching_mode_checkbox.toggled.connect(lambda _checked: self._refresh_teaching_next_hint())
        self.playback_mode_combo.currentIndexChanged.connect(self._on_playback_mode_changed)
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

    def _refresh_recent_usage_panel(self) -> None:
        self.recent_state_file_label.setText(f"最近状态文件: {self._recent_state_file_path or '-'}")
        self.recent_scramble_label.setText(f"最近打乱: {self._recent_scramble_text or '-'}")
        self.recent_export_state_file_label.setText(
            f"最近导出状态文件: {self._recent_export_state_file_path or '-'}"
        )
        self.recent_export_solution_file_label.setText(
            f"最近导出解法文件: {self._recent_export_solution_file_path or '-'}"
        )
        self.button_reopen_recent_state_file.setEnabled(bool(self._recent_state_file_path))
        self.button_apply_recent_scramble.setEnabled(bool(self._recent_scramble_text))

    def _remember_recent_state_file(self, path: str, *, persist: bool = True) -> None:
        self._recent_state_file_path = str(Path(path)) if path else ""
        self._refresh_recent_usage_panel()
        if persist:
            self._save_settings()

    def _remember_recent_scramble(self, scramble_text: str, *, persist: bool = True) -> None:
        self._recent_scramble_text = scramble_text if scramble_text and scramble_text != "-" else ""
        self._refresh_recent_usage_panel()
        if persist:
            self._save_settings()

    def _remember_recent_export_state_file(self, path: str, *, persist: bool = True) -> None:
        self._recent_export_state_file_path = str(Path(path)) if path else ""
        self._refresh_recent_usage_panel()
        if persist:
            self._save_settings()

    def _remember_recent_export_solution_file(self, path: str, *, persist: bool = True) -> None:
        self._recent_export_solution_file_path = str(Path(path)) if path else ""
        self._refresh_recent_usage_panel()
        if persist:
            self._save_settings()

    def _set_facelets_with_history(self, facelets: FaceletState, label: str) -> None:
        self._pending_history_label = label
        self.editor.set_facelets(facelets)

    def _reset_solution_view(self, initial_state: CubeState) -> None:
        self.current_steps = []
        self.current_playback_steps = []
        self.current_human_items = []
        self.current_human_stages = ()
        self.human_stage_ranges = []
        self.current_human_unsupported_tokens = ()
        self.playback_mode = PlaybackMode.CONTINUOUS
        self.selected_human_stage_index = -1
        self._loop_range_active = False
        self.step_list.clear()
        self.animation.load_steps([], initial_state)
        self.button_play_pause.setText("播放")
        quality_text, quality_detail = build_quality_display(None)
        self.quality_label.setText(quality_text)
        self.quality_detail_label.setText(quality_detail)
        self._set_current_human_stage(-1)
        self._refresh_teaching_next_hint()
        self._update_playback_controls()

    def _load_solution_into_view(self, steps: list[SolutionStep], initial_state: CubeState, status_text: str) -> None:
        self.initial_cube_state = initial_state
        self.current_steps = steps
        self.current_playback_steps = build_playback_steps(step.notation for step in steps)
        self.current_human_items = []
        self.current_human_stages = ()
        self.human_stage_ranges = []
        self.current_human_unsupported_tokens = ()
        self.playback_mode = PlaybackMode.CONTINUOUS
        self.selected_human_stage_index = -1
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
        self._refresh_teaching_next_hint()
        self._update_playback_controls()

    def _load_human_solution_into_view(
        self,
        result: HumanSolveResult,
        status_text: str,
    ) -> None:
        self.initial_cube_state = result.initial_state
        self.current_steps = []
        self.current_playback_steps = list(result.playback_steps)
        self.current_human_stages = result.stages
        self.current_human_unsupported_tokens = result.unsupported_tokens
        self.playback_mode = PlaybackMode.CONTINUOUS
        self.selected_human_stage_index = -1
        self.selected_human_range_index = -1
        self._loop_range_active = False
        self.step_list.clear()
        built = populate_human_solution_list(self.step_list, result)
        self.current_human_items = built.items
        self.human_stage_ranges = built.stage_ranges
        self.human_play_ranges = built.playback_ranges
        self.human_row_to_range_index = built.row_to_range_index
        self.animation.load_steps(self.current_playback_steps, result.initial_state)
        self.solve_status_label.setText(status_text)
        self.button_play_pause.setText("播放")
        quality = evaluate_human_solution(result.stages)
        quality_text, quality_detail = build_quality_display(quality)
        self.quality_label.setText(quality_text)
        self.quality_detail_label.setText(quality_detail)
        self._select_human_range(0 if self.human_play_ranges else -1)
        self._refresh_teaching_next_hint()
        self._update_playback_controls()

    def _restore_settings(self) -> None:
        state = load_app_settings(self._settings)
        self.resize(state.window_width, state.window_height)
        self.speed_slider.setValue(state.speed_percent)
        mode_index = 1 if state.solver_mode == SolverMode.HUMAN else 0
        self.solver_mode_combo.setCurrentIndex(mode_index)
        self._set_playback_mode(PlaybackMode(state.playback_mode))
        self._remember_recent_state_file(state.recent_state_file, persist=False)
        self._remember_recent_scramble(state.recent_scramble_text, persist=False)
        self._remember_recent_export_state_file(state.recent_export_state_file, persist=False)
        self._remember_recent_export_solution_file(state.recent_export_solution_file, persist=False)

    def _save_settings(self) -> None:
        save_app_settings(
            self._settings,
            AppSettingsState(
                window_width=self.width(),
                window_height=self.height(),
                speed_percent=self.speed_slider.value(),
                solver_mode=str(self._selected_solver_mode()),
                playback_mode=str(self.playback_mode),
                recent_state_file=self._recent_state_file_path,
                recent_scramble_text=self._recent_scramble_text,
                recent_export_state_file=self._recent_export_state_file_path,
                recent_export_solution_file=self._recent_export_solution_file_path,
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
        self.playback_mode_combo.setEnabled(animation_enabled)
        self.speed_slider.setEnabled(animation_enabled)
        self.action_apply_current.setEnabled(animation_enabled and not self.current_human_items)
        if self.current_human_items:
            browse_enabled = animation_enabled and not self.animation.is_playing
            self.button_prev.setEnabled(browse_enabled and self.selected_human_range_index > 0)
            self.button_next.setEnabled(
                browse_enabled and 0 <= self.selected_human_range_index < len(self.human_play_ranges) - 1
            )
            self.button_play_current_stage.setEnabled(browse_enabled and self._can_play_current_human_stage())
            self.button_prev.setText("上一段")
            self.button_next.setText("下一段")
            self.button_prev.setToolTip("切换到上一教学段。")
            self.button_next.setToolTip("切换到下一教学段。")
        else:
            self.button_prev.setEnabled(animation_enabled)
            self.button_next.setEnabled(animation_enabled)
            self.button_play_current_stage.setEnabled(False)
            self.button_prev.setText("上一步")
            self.button_next.setText("下一步")
            self.button_prev.setToolTip("回退动画一步。")
            self.button_next.setToolTip("推进动画一步。")
        tooltip = ""
        if self.current_human_unsupported_tokens:
            tooltip = f"当前人类解法包含未接入动作: {', '.join(self.current_human_unsupported_tokens)}，动画仅播放可支持部分。"
        for widget in (
            self.button_prev,
            self.button_next,
            self.button_play_pause,
            self.button_stop,
            self.playback_mode_combo,
            self.speed_slider,
        ):
            widget.setToolTip(tooltip)
        self.button_play_current_stage.setToolTip(self._current_human_stage_tooltip())
        if self.playback_mode == PlaybackMode.STEP:
            self.button_play_pause.setText("下一步")
        elif self.animation.is_playing:
            self.button_play_pause.setText("暂停")
        else:
            self.button_play_pause.setText("循环" if self.playback_mode == PlaybackMode.LOOP_RANGE and self.current_human_items else "播放")
        self.button_play_current_stage.setText(
            "循环当前模块" if self.playback_mode == PlaybackMode.LOOP_RANGE else "播放当前模块"
        )

    def _set_teaching_next_hint(self, title: str, detail: str) -> None:
        self.next_hint_title_label.setText(title)
        self.next_hint_detail_label.setText(detail)

    def _set_teaching_explanation(self, title: str, detail: str) -> None:
        self.teaching_explanation_title_label.setText(title)
        self.teaching_explanation_detail_label.setText(detail)

    def _refresh_teaching_next_hint(self) -> None:
        if self.current_human_stages:
            title, detail = self._build_human_next_hint()
        elif self.current_steps:
            title, detail = self._build_machine_next_hint()
        else:
            title, detail = "下一步提示: -", "下一步说明: 请选择一步或直接开始播放。"
        self._set_teaching_next_hint(title, detail)
        self._refresh_teaching_explanation()

    def _build_machine_next_hint(self) -> tuple[str, str]:
        if not self.current_steps:
            return "下一步提示: -", "下一步说明: 当前没有可用步骤。"
        selected_row = self.step_list.currentRow()
        if self.animation.current_index < 0 and 0 <= selected_row < len(self.current_steps):
            step = self.current_steps[selected_row]
            return (
                f"下一步提示: {step.notation}",
                f"下一步说明: 当前选中第 {step.index} 步，建议先执行 {step.notation}，也就是{step.description_zh}。",
            )

        next_index = self.animation.current_index + 1
        if next_index >= len(self.current_steps):
            return (
                "下一步提示: 已完成全部步骤",
                "下一步说明: 当前解法已经播放完成。可点击“停止并复位”回到起点，或在步骤列表中选中某一步重新观察。",
            )

        step = self.current_steps[next_index]
        completed = max(0, self.animation.current_index + 1)
        return (
            f"下一步提示: {step.notation}",
            f"下一步说明: 当前已完成 {completed}/{len(self.current_steps)} 步。建议下一步执行第 {step.index} 步：{step.description_zh}。",
        )

    def _build_human_next_hint(self) -> tuple[str, str]:
        display_context = self._display_human_context()
        if display_context is None:
            return "下一步提示: -", "下一步说明: 当前没有可用教学步骤。"
        stage, playback_range = display_context

        if not playback_range.is_stage_header and 0 <= playback_range.line_index < len(stage.lines):
            line = stage.lines[playback_range.line_index]
            if line.move_count > 0:
                return (
                    f"下一步提示: {stage.title} / {line.display_text}",
                    f"下一步说明: {self._human_range_focus_text(stage, playback_range)} 阶段目标：{stage.display_goal}",
                )
            return (
                f"下一步提示: {stage.title} / {line.display_text}",
                f"下一步说明: 当前子步骤“{line.display_text}”没有转动动作，可直接进入下一子步骤。{self._human_stage_learning_focus(stage.stage_key)} 阶段目标：{stage.display_goal}",
            )

        first_moving_line = next((line for line in stage.lines if line.move_count > 0), None)
        if first_moving_line is not None:
            return (
                f"下一步提示: {stage.title}",
                f"下一步说明: 先聚焦这个阶段，再从“{first_moving_line.display_text}”开始。{self._human_range_focus_text(stage, playback_range)} 你也可以直接点击“播放当前阶段”。观察重点：{stage.recognition_hint}",
            )

        return (
            f"下一步提示: {stage.title}",
            f"下一步说明: 当前阶段没有额外动作，可直接切换到下一阶段。{self._human_stage_learning_focus(stage.stage_key)} 观察重点：{stage.recognition_hint}",
        )

    def _machine_step_learning_focus(self, step: SolutionStep) -> str:
        face = step.notation[0]
        face_name = f"{face}面{FACE_DISPLAY.get(face, face)}"
        return (
            f"这一步在做：{step.description_zh}。建议先盯住{face_name}以及与它相邻的一圈面片，"
            "观察哪些块被带走、哪些块被送回目标位置。"
        )

    def _human_stage_learning_focus(self, stage_key: str) -> str:
        mapping = {
            "Cross": "先看底层十字是否在逐条建立，并确认侧面颜色有没有继续贴合中心。",
            "F2L": "先看当前角棱对有没有被配成一组，再看它是不是被送进了正确槽位。",
            "OLL": "先只关注顶面颜色是否越来越统一，不必先管块位。",
            "PLL": "先观察最后一层块位是否正在交换回正确位置，顶面颜色此时通常已经统一。",
        }
        return mapping.get(stage_key, "先观察这一小步最直接影响的块，再看它是否更接近阶段目标。")

    def _human_f2l_step_focus(self, stage: HumanSolveStage, playback_range: HumanStagePlaybackRange) -> str:
        if playback_range.is_stage_header or not (0 <= playback_range.line_index < len(stage.lines)):
            return (
                "先看这一组角棱对有没有先配成一对，再看它是不是被送进对应槽位。"
                "如果上一组已经完成，也要顺手确认它没有被新动作带乱。"
            )
        line = stage.lines[playback_range.line_index]
        return (
            f"当前子步骤是“{line.display_text}”。先盯住这对角棱是否已经配好，"
            f"再看它是否沿着 {line.action_summary} 进入目标槽位。最后检查之前完成的 pair 有没有保持稳定。"
        )

    def _human_range_focus_text(self, stage: HumanSolveStage, playback_range: HumanStagePlaybackRange) -> str:
        if stage.stage_key == "F2L":
            return self._human_f2l_step_focus(stage, playback_range)
        if not playback_range.is_stage_header and 0 <= playback_range.line_index < len(stage.lines):
            line = stage.lines[playback_range.line_index]
            return f"当前子步骤“{line.display_text}”建议按 {line.action_summary} 观察。{self._human_stage_learning_focus(stage.stage_key)}"
        return self._human_stage_learning_focus(stage.stage_key)

    def _selected_human_context(self) -> tuple[HumanSolveStage, HumanStagePlaybackRange] | None:
        if not self.current_human_stages or not self.human_play_ranges:
            return None
        range_index = self.selected_human_range_index if self.selected_human_range_index >= 0 else 0
        if not (0 <= range_index < len(self.human_play_ranges)):
            return None
        playback_range = self.human_play_ranges[range_index]
        if not (0 <= playback_range.stage_index < len(self.current_human_stages)):
            return None
        return self.current_human_stages[playback_range.stage_index], playback_range

    def _display_human_context(self) -> tuple[HumanSolveStage, HumanStagePlaybackRange] | None:
        if not self.current_human_stages or not self.human_play_ranges:
            return None
        if self.animation.is_playing and self.animation.current_index >= 0:
            range_index = self._human_range_index_for_step(self.animation.current_index)
            if 0 <= range_index < len(self.human_play_ranges):
                playback_range = self.human_play_ranges[range_index]
                if 0 <= playback_range.stage_index < len(self.current_human_stages):
                    return self.current_human_stages[playback_range.stage_index], playback_range
        return self._selected_human_context()

    def _refresh_teaching_explanation(self) -> None:
        if not self.teaching_mode_checkbox.isChecked():
            self._set_teaching_explanation(
                "单步讲解: 已关闭",
                "讲解内容: 你可以勾选“开启单步讲解模式”，让右侧随当前机器步或人类阶段给出更细的观察建议。",
            )
            return

        if self.current_human_stages:
            self._refresh_human_teaching_explanation()
            return
        if self.current_steps:
            self._refresh_machine_teaching_explanation()
            return
        self._set_teaching_explanation("单步讲解: -", "讲解内容: 求解后这里会显示当前步骤为什么要这么做。")

    def _refresh_machine_teaching_explanation(self) -> None:
        if not self.current_steps:
            self._set_teaching_explanation("单步讲解: -", "讲解内容: 当前没有机器求解步骤。")
            return

        selected_row = self.step_list.currentRow()
        if self.animation.current_index < 0 and 0 <= selected_row < len(self.current_steps):
            step = self.current_steps[selected_row]
        else:
            next_index = min(max(self.animation.current_index + 1, 0), len(self.current_steps) - 1)
            step = self.current_steps[next_index]

        self._set_teaching_explanation(
            f"单步讲解: 第 {step.index} 步 / {step.notation}",
            f"讲解内容: {self._machine_step_learning_focus(step)} 如果你是在复盘，建议先执行这一步，再对照 3D 观察该面的块位变化。",
        )

    def _refresh_human_teaching_explanation(self) -> None:
        display_context = self._display_human_context()
        if display_context is None:
            self._set_teaching_explanation("单步讲解: -", "讲解内容: 当前没有可讲解的人类步骤。")
            return
        stage, playback_range = display_context
        focus = self._human_stage_learning_focus(stage.stage_key)

        if not playback_range.is_stage_header and 0 <= playback_range.line_index < len(stage.lines):
            line = stage.lines[playback_range.line_index]
            if line.move_count > 0:
                detail = (
                    f"讲解内容: 这一小步的目标是“{stage.display_goal}”。"
                    f"{self._human_range_focus_text(stage, playback_range)} 识别依据：{stage.display_recognition_basis}。"
                    f"观察重点：{stage.recognition_hint}"
                )
            else:
                detail = (
                    f"讲解内容: 当前子步骤“{line.display_text}”没有额外转动，更多是在确认局面是否已经满足下一步条件。"
                    f"{focus} 识别依据：{stage.display_recognition_basis}。"
                    f"观察重点：{stage.recognition_hint}"
                )
            self._set_teaching_explanation(f"单步讲解: {stage.title} / 子步骤", detail)
            return

        self._set_teaching_explanation(
            f"单步讲解: {stage.title}",
            f"讲解内容: 这一阶段的总目标是“{stage.display_goal}”。{focus} 识别依据：{stage.display_recognition_basis}。"
            f"你可以先看阶段提示，再决定是逐子步骤观察还是直接播放当前阶段。",
        )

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
        self._reset_invalid_example_status()

    def _restore_solved_state(self) -> None:
        self._set_facelets_with_history(FaceletState.solved(), "恢复已解")
        self._clear_scramble_state()
        self._reset_invalid_example_status()

    def _show_import_error(self, title: str, detail: str) -> None:
        QMessageBox.warning(self, title, detail)

    def _show_export_error(self, title: str, detail: str) -> None:
        QMessageBox.warning(self, title, detail)

    def _import_state(self) -> None:
        existing_text = facelets_to_string(self.editor.facelets())
        imported_text, accepted = QInputDialog.getMultiLineText(
            self,
            "导入状态",
            "请输入 54 位状态字符串，仅允许 U R F D L B：",
            existing_text,
        )
        if not accepted:
            return
        try:
            facelets = string_to_facelets(imported_text)
        except ValueError as exc:
            self._show_import_error("导入失败", f"状态字符串无效。\n\n具体原因: {exc}")
            return
        self.current_scramble_moves = []
        self.current_scramble_text = "-"
        self.scramble_label.setText("-")
        self._set_facelets_with_history(facelets, "导入状态")
        self._reset_invalid_example_status()
        self.status_bar.showMessage("已导入状态字符串。", 4000)

    def _import_state_file(self) -> None:
        path, _filter = QFileDialog.getOpenFileName(
            self,
            "导入状态文件",
            self._recent_state_file_path,
            "状态文件 (*.txt *.cube);;文本文件 (*.txt);;所有文件 (*.*)",
        )
        if not path:
            return
        self._load_state_file(path, "导入状态文件")

    def _load_state_file(self, path: str, history_label: str) -> bool:
        try:
            facelets = load_facelets_from_file(path)
        except StateIOError as exc:
            self._show_import_error("导入失败", str(exc))
            return False
        except Exception as exc:
            self._show_import_error("导入失败", f"读取状态文件时发生未知错误。\n\n具体原因: {exc}")
            return False
        self.current_scramble_moves = []
        self.current_scramble_text = "-"
        self.scramble_label.setText("-")
        self._set_facelets_with_history(facelets, history_label)
        self._reset_invalid_example_status()
        self._remember_recent_state_file(path)
        self.status_bar.showMessage(f"已导入状态文件: {Path(path).name}", 4000)
        return True

    def _export_current_state(self) -> None:
        text = facelets_to_string(self.editor.facelets())
        QApplication.clipboard().setText(text)
        self.status_bar.showMessage("已复制当前状态字符串。", 4000)

    def _export_state_file(self) -> None:
        path, _filter = QFileDialog.getSaveFileName(
            self,
            "导出状态文件",
            self._recent_export_state_file_path or "cube_state.txt",
            "状态文件 (*.txt *.cube);;文本文件 (*.txt)",
        )
        if not path:
            return
        try:
            save_facelets_to_file(path, self.editor.facelets())
        except StateIOError as exc:
            self._show_export_error("导出失败", str(exc))
            return
        except Exception as exc:
            self._show_export_error("导出失败", f"导出状态文件时发生未知错误。\n\n具体原因: {exc}")
            return
        self._remember_recent_export_state_file(path)
        self.status_bar.showMessage(f"已导出状态文件: {Path(path).name}", 4000)

    def _export_solution_file(self) -> None:
        if self.current_human_items:
            content = "\n\n".join(
                f"{item.title}\n{item.summary_text}" for item in self.current_human_items
            ) or "(已解，无阶段)"
            default_name = "human_solution.txt"
        else:
            content = " ".join(step.notation for step in self.current_steps) or "(已解，无步骤)"
            default_name = "solution.txt"
        path, _filter = QFileDialog.getSaveFileName(
            self,
            "导出解法文件",
            self._recent_export_solution_file_path or default_name,
            "文本文件 (*.txt);;所有文件 (*.*)",
        )
        if not path:
            return
        try:
            save_text_to_file(path, content)
        except StateIOError as exc:
            self._show_export_error("导出失败", str(exc))
            return
        except Exception as exc:
            self._show_export_error("导出失败", f"导出解法文件时发生未知错误。\n\n具体原因: {exc}")
            return
        self._remember_recent_export_solution_file(path)
        self.status_bar.showMessage(f"已导出解法文件: {Path(path).name}", 4000)

    def _clear_scramble_state(self) -> None:
        self.current_scramble_moves = []
        self.current_scramble_text = "-"
        self.scramble_label.setText("-")

    def _reset_invalid_example_status(self) -> None:
        self.status_bar.showMessage("当前非法示例: 无。可从顶部“非法示例”下拉选择生成。", 3000)

    def _clear_facelets(self) -> None:
        self._pending_history_label = "清空录入"
        self.editor.clear_non_centers()

    def _on_random_scramble(self) -> None:
        scramble = random_scramble()
        state = apply_moves(CubeState.solved(), scramble)
        self.current_scramble_moves = scramble
        self.current_scramble_text = " ".join(move.notation for move in scramble)
        self.scramble_label.setText(self.current_scramble_text)
        self._remember_recent_scramble(self.current_scramble_text)
        self._set_facelets_with_history(cube_state_to_facelets(state), "随机打乱")
        self._reset_invalid_example_status()
        self.status_bar.showMessage(f"已生成随机打乱: {self.current_scramble_text}", 8000)

    def _copy_scramble(self) -> None:
        if self.current_scramble_text == "-":
            self.status_bar.showMessage("当前没有可复制的打乱。", 3000)
            return
        QApplication.clipboard().setText(self.current_scramble_text)
        self.status_bar.showMessage("已复制当前打乱。", 3000)

    def _import_scramble(self) -> None:
        imported_text, accepted = QInputDialog.getMultiLineText(
            self,
            "导入打乱",
            "请输入打乱记号，例如：R U R' U'",
            self.current_scramble_text if self.current_scramble_text != "-" else self._recent_scramble_text,
        )
        if not accepted:
            return
        try:
            scramble = parse_scramble(imported_text)
        except ValueError as exc:
            self._show_import_error("导入失败", f"打乱记号无效。\n\n具体原因: {exc}")
            return
        state = apply_moves(CubeState.solved(), scramble)
        self.current_scramble_moves = scramble
        self.current_scramble_text = " ".join(move.notation for move in scramble) or "-"
        self.scramble_label.setText(self.current_scramble_text)
        self._remember_recent_scramble(self.current_scramble_text)
        self._set_facelets_with_history(cube_state_to_facelets(state), "导入打乱")
        self._reset_invalid_example_status()
        self.status_bar.showMessage("已导入打乱。", 4000)

    def _reopen_recent_state_file(self) -> None:
        if not self._recent_state_file_path:
            self.status_bar.showMessage("当前没有最近状态文件。", 3000)
            return
        if not Path(self._recent_state_file_path).exists():
            QMessageBox.warning(self, "打开失败", "最近状态文件不存在，已清除该记录。")
            self._remember_recent_state_file("")
            return
        self._load_state_file(self._recent_state_file_path, "重新导入最近状态文件")

    def _apply_recent_scramble(self) -> None:
        if not self._recent_scramble_text:
            self.status_bar.showMessage("当前没有最近打乱。", 3000)
            return
        try:
            scramble = parse_scramble(self._recent_scramble_text)
        except ValueError as exc:
            QMessageBox.warning(self, "应用失败", f"最近打乱已失效: {exc}")
            self._remember_recent_scramble("")
            return
        state = apply_moves(CubeState.solved(), scramble)
        self.current_scramble_moves = scramble
        self.current_scramble_text = self._recent_scramble_text
        self.scramble_label.setText(self.current_scramble_text)
        self._set_facelets_with_history(cube_state_to_facelets(state), "应用最近打乱")
        self._reset_invalid_example_status()
        self.status_bar.showMessage("已应用最近打乱。", 4000)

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
        self.status_bar.showMessage(f"当前非法示例: {label}。{description}", 8000)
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
        if solver_mode == SolverMode.MACHINE and not TABLE_FILE.exists():
            self.status_bar.showMessage("首次机器求解将生成剪枝表，可能需要稍等一会。", 6000)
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
        self._refresh_teaching_next_hint()

    def _toggle_play_pause(self) -> None:
        if self.animation.is_playing:
            self.animation.pause()
            self.button_play_pause.setText("下一步" if self.playback_mode == PlaybackMode.STEP else "播放")
            self._update_playback_controls()
            return
        if self.playback_mode == PlaybackMode.STEP:
            self.animation.step_forward()
            self.button_play_pause.setText("下一步")
            self._update_playback_controls()
            return
        if self.current_human_items and self.playback_mode == PlaybackMode.LOOP_RANGE:
            self._play_current_human_stage(loop=True)
            return
        self.animation.play()
        self.button_play_pause.setText("暂停")
        self._update_playback_controls()

    def _highlight_step(self, index: int) -> None:
        if self.current_human_items:
            context = self._display_human_context()
            if context is not None:
                _stage, playback_range = context
                self._set_step_list_row_safely(playback_range.header_row)
            elif 0 <= self.selected_human_range_index < len(self.human_play_ranges):
                self._set_step_list_row_safely(self.human_play_ranges[self.selected_human_range_index].header_row)
            else:
                self._clear_step_list_selection_safely()
            self._refresh_teaching_next_hint()
            return
        if 0 <= index < self.step_list.count():
            self.step_list.setCurrentRow(index)
        else:
            self.step_list.clearSelection()
        self._refresh_teaching_next_hint()

    def _on_solver_mode_changed(self) -> None:
        mode = self._selected_solver_mode()
        if mode == SolverMode.HUMAN:
            self.solve_status_label.setText("当前为人类求解（实验）。结果以阶段和公式文本展示。")
        else:
            self.solve_status_label.setText("尚未求解")

    def _human_stage_index_for_step(self, step_index: int) -> int:
        if not self.human_stage_ranges:
            return -1
        completed_steps = max(0, step_index + 1)
        for stage in self.human_stage_ranges:
            if completed_steps <= stage.end_step:
                return stage.stage_index
        return self.human_stage_ranges[-1].stage_index

    def _human_range_index_for_step(self, step_index: int) -> int:
        if not self.human_play_ranges:
            return -1
        if step_index < 0:
            if 0 <= self.selected_human_range_index < len(self.human_play_ranges):
                return self.selected_human_range_index
            for range_index, playback_range in enumerate(self.human_play_ranges):
                if playback_range.end_step > playback_range.start_step:
                    return range_index
            return 0

        best_range_index = -1
        best_span = None
        for range_index, playback_range in enumerate(self.human_play_ranges):
            if playback_range.end_step <= playback_range.start_step:
                continue
            if not (playback_range.start_step <= step_index < playback_range.end_step):
                continue
            span = playback_range.end_step - playback_range.start_step
            if best_range_index == -1 or span < best_span or (
                span == best_span and playback_range.start_step >= self.human_play_ranges[best_range_index].start_step
            ):
                best_range_index = range_index
                best_span = span

        if best_range_index != -1:
            return best_range_index
        if 0 <= self.selected_human_range_index < len(self.human_play_ranges):
            return self.selected_human_range_index
        for range_index, playback_range in enumerate(self.human_play_ranges):
            if playback_range.end_step > playback_range.start_step:
                return range_index
        return 0

    def _set_playback_mode(self, mode: PlaybackMode) -> None:
        self.playback_mode = mode
        self.playback_mode_combo.blockSignals(True)
        try:
            index = self.playback_mode_combo.findData(str(mode))
            if index >= 0:
                self.playback_mode_combo.setCurrentIndex(index)
        finally:
            self.playback_mode_combo.blockSignals(False)
        self.animation.set_continuous_mode(mode == PlaybackMode.CONTINUOUS)
        if mode != PlaybackMode.LOOP_RANGE:
            self._loop_range_active = False
        self._update_playback_controls()

    def _selected_playback_mode(self) -> PlaybackMode:
        data = self.playback_mode_combo.currentData()
        if isinstance(data, PlaybackMode):
            return data
        if isinstance(data, str):
            try:
                return PlaybackMode(data)
            except ValueError:
                return PlaybackMode.CONTINUOUS
        return PlaybackMode.CONTINUOUS

    def _on_playback_mode_changed(self) -> None:
        self.playback_mode = self._selected_playback_mode()
        self.animation.set_continuous_mode(self.playback_mode == PlaybackMode.CONTINUOUS)
        if self.playback_mode != PlaybackMode.LOOP_RANGE:
            self._loop_range_active = False
        self._update_playback_controls()

    def _set_current_human_stage(self, stage_index: int) -> None:
        self.selected_human_stage_index = stage_index
        if not (0 <= stage_index < len(self.current_human_items)):
            self.stage_title_label.setText("当前阶段: -")
            self.stage_case_label.setText("阶段识别: -")
            self.stage_goal_label.setText("阶段目标: -")
            self.stage_hint_label.setText("观察提示: -")
            self.terminology_help_button.setToolTip("当前没有可用术语说明。")
            self.terminology_help_button.setEnabled(False)
            self._clear_step_list_selection_safely()
            self._refresh_teaching_next_hint()
            return
        item = self.current_human_items[stage_index]
        self.stage_title_label.setText(f"当前阶段: {item.title}")
        self.stage_case_label.setText(f"阶段识别: {item.case_text}\n识别依据: {item.recognition_basis}")
        self.stage_goal_label.setText(f"阶段目标: {item.goal_zh}")
        self.stage_hint_label.setText(f"观察提示: {item.recognition_hint}")
        tooltip = item.terminology_hint or "当前阶段没有额外术语说明。"
        self.terminology_help_button.setToolTip(tooltip)
        self.terminology_help_button.setEnabled(bool(item.terminology_hint))
        self._refresh_teaching_next_hint()

    def _set_current_human_selection(self, range_index: int) -> None:
        self.selected_human_range_index = range_index
        if not (0 <= range_index < len(self.human_play_ranges)):
            self._set_current_human_stage(-1)
            return
        playback_range = self.human_play_ranges[range_index]
        self._set_current_human_stage(playback_range.stage_index)
        self._set_step_list_row_safely(playback_range.header_row)

    def _can_play_current_human_stage(self) -> bool:
        if not (0 <= self.selected_human_range_index < len(self.human_play_ranges)):
            return False
        stage_range = self.human_play_ranges[self.selected_human_range_index]
        return stage_range.end_step > stage_range.start_step

    def _current_human_stage_tooltip(self) -> str:
        if not self.current_human_items:
            return ""
        if not (0 <= self.selected_human_range_index < len(self.human_play_ranges)):
            return "当前没有可播放的人类解法阶段。"
        stage_range = self.human_play_ranges[self.selected_human_range_index]
        item = self.current_human_items[stage_range.stage_index]
        if stage_range.end_step <= stage_range.start_step:
            return f"{item.title} 当前没有可播放动作。"
        if not stage_range.is_stage_header:
            return f"播放当前子步骤: {stage_range.title}"
        if self.playback_mode == PlaybackMode.LOOP_RANGE:
            return f"循环播放 {item.title}，直到手动暂停。"
        return f"从 {item.title} 起始状态开始，播放到该阶段结束。"

    def _play_current_human_stage(self, *, loop: bool = False) -> None:
        if not self.current_human_items:
            self.status_bar.showMessage("当前不是人类教学解法视图。", 3000)
            return
        if not (0 <= self.selected_human_range_index < len(self.human_play_ranges)):
            self.status_bar.showMessage("当前没有可播放阶段。", 3000)
            return
        stage_range = self.human_play_ranges[self.selected_human_range_index]
        if stage_range.end_step <= stage_range.start_step:
            self.status_bar.showMessage("当前阶段没有转动动作。", 3000)
            return
        self._loop_range_active = loop or self.playback_mode == PlaybackMode.LOOP_RANGE
        self.button_play_pause.setText("暂停")
        self.animation.play_range(stage_range.start_step, stage_range.end_step)
        self._update_playback_controls()
        if self._loop_range_active:
            self.status_bar.showMessage(f"正在循环播放: {stage_range.title}", 3000)
        else:
            self.status_bar.showMessage(f"正在播放阶段: {stage_range.title}", 3000)

    def _select_human_range(self, range_index: int, *, seek_animation: bool = True) -> None:
        if not (0 <= range_index < len(self.human_play_ranges)):
            return
        self._loop_range_active = False
        self._set_current_human_selection(range_index)
        stage_range = self.human_play_ranges[range_index]
        if seek_animation:
            self.animation.seek_to_index(stage_range.start_step - 1)
        self.button_play_pause.setText("下一步" if self.playback_mode == PlaybackMode.STEP else "播放")
        self._refresh_teaching_next_hint()
        self._update_playback_controls()

    def _on_prev_clicked(self) -> None:
        if self.current_human_items:
            if self.animation.is_playing:
                self.status_bar.showMessage("请先暂停或等待当前阶段播放结束。", 3000)
                return
            if self.selected_human_range_index <= 0:
                return
            self._select_human_range(self.selected_human_range_index - 1)
            self.status_bar.showMessage("已切换到上一教学阶段。", 3000)
            return
        self.animation.step_backward()

    def _on_next_clicked(self) -> None:
        if self.current_human_items:
            if self.animation.is_playing:
                self.status_bar.showMessage("请先暂停或等待当前阶段播放结束。", 3000)
                return
            if self.selected_human_range_index >= len(self.human_play_ranges) - 1:
                return
            self._select_human_range(self.selected_human_range_index + 1)
            self.status_bar.showMessage("已切换到下一教学阶段。", 3000)
            return
        self.animation.step_forward()

    def _on_stop_clicked(self) -> None:
        self.animation.stop()
        self.button_play_pause.setText("播放")
        if self.current_human_items:
            self._loop_range_active = False
            self._select_human_range(0 if self.human_play_ranges else -1)
        self._refresh_teaching_next_hint()
        self._update_playback_controls()

    def _on_playback_finished(self) -> None:
        self.button_play_pause.setText("下一步" if self.playback_mode == PlaybackMode.STEP else "播放")
        if self.current_human_items:
            if self._loop_range_active and self.playback_mode == PlaybackMode.LOOP_RANGE:
                self.animation.play_range(
                    self.human_play_ranges[self.selected_human_range_index].start_step,
                    self.human_play_ranges[self.selected_human_range_index].end_step,
                )
                return
            self._loop_range_active = False
        self._refresh_teaching_next_hint()
        self._update_playback_controls()

    def _on_step_list_row_changed(self, row: int) -> None:
        if not self.current_human_items:
            self._refresh_teaching_next_hint()
            return
        if self._suppress_human_row_sync:
            return
        range_index = self.human_row_to_range_index.get(row)
        if range_index is None or range_index == self.selected_human_range_index:
            self._refresh_teaching_next_hint()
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
