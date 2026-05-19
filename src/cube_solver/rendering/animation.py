from __future__ import annotations

from collections.abc import Callable

from PySide6.QtCore import QEasingCurve, QElapsedTimer, QObject, Qt, QTimer, Signal

from ..core.domain import CubeState
from ..core.orientation import CubeOrientation
from ..core.playback import PlaybackStep, apply_playback_step, invert_playback_step


class AnimationController(QObject):
    stepChanged = Signal(int)
    playbackFinished = Signal()
    stateUpdated = Signal(object, object, object, float)

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.steps: list[PlaybackStep] = []
        self.initial_state = CubeState.solved()
        self.initial_orientation = CubeOrientation.identity()
        self.current_state = self.initial_state
        self.current_orientation = self.initial_orientation
        self.current_index = -1
        self.is_playing = False
        self.continuous_mode = True
        self.speed_multiplier = 1.0
        self._timer = QTimer(self)
        self._timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._timer.setInterval(16)
        self._timer.timeout.connect(self._tick)
        self._clock = QElapsedTimer()
        self._active_step: PlaybackStep | None = None
        self._from_state = self.current_state
        self._to_state = self.current_state
        self._from_orientation = self.current_orientation
        self._to_orientation = self.current_orientation
        self._duration_ms = 0.0
        self._pause_gap_ms = 0.0
        self._easing = QEasingCurve(QEasingCurve.Type.OutCubic)
        self._direction = 1
        self._pending_action: Callable[[], None] | None = None
        self._play_range_end_exclusive: int | None = None

    def load_steps(self, steps: list[PlaybackStep], initial_state: CubeState) -> None:
        self.stop()
        self.steps = steps
        self.initial_state = initial_state
        self.initial_orientation = CubeOrientation.identity()
        self.current_state = initial_state
        self.current_orientation = self.initial_orientation
        self.current_index = -1
        self.stateUpdated.emit(self.current_state, self.current_orientation, None, 1.0)
        self.stepChanged.emit(self.current_index)

    def set_continuous_mode(self, enabled: bool) -> None:
        self.continuous_mode = enabled

    def set_speed_multiplier(self, multiplier: float) -> None:
        self.speed_multiplier = max(0.25, min(3.0, multiplier))

    def seek_to_index(self, step_index: int) -> None:
        bounded_index = max(-1, min(step_index, len(self.steps) - 1))
        self.pause()
        self._timer.stop()
        self._active_step = None
        self._pending_action = None
        self._play_range_end_exclusive = None

        state = self.initial_state
        orientation = self.initial_orientation
        for step in self.steps[: bounded_index + 1]:
            state = apply_playback_step(state, step)
            orientation = self._apply_orientation_step(orientation, step)

        self.current_state = state
        self.current_orientation = orientation
        self.current_index = bounded_index
        self.stateUpdated.emit(self.current_state, self.current_orientation, None, 1.0)
        self.stepChanged.emit(self.current_index)

    def play_range(self, start_index: int, end_exclusive: int) -> None:
        bounded_start = max(0, min(start_index, len(self.steps)))
        bounded_end = max(bounded_start, min(end_exclusive, len(self.steps)))
        self.pause()
        self._timer.stop()
        self._active_step = None
        self._pending_action = None
        self._play_range_end_exclusive = bounded_end

        state = self.initial_state
        orientation = self.initial_orientation
        for step in self.steps[:bounded_start]:
            state = apply_playback_step(state, step)
            orientation = self._apply_orientation_step(orientation, step)

        self.current_state = state
        self.current_orientation = orientation
        self.current_index = bounded_start - 1
        self.stateUpdated.emit(self.current_state, self.current_orientation, None, 1.0)
        self.stepChanged.emit(self.current_index)

        if bounded_start >= bounded_end:
            self._play_range_end_exclusive = None
            self.playbackFinished.emit()
            return

        self.is_playing = True
        self.step_forward()

    def step_forward(self) -> None:
        if self._active_step is not None or self.current_index + 1 >= len(self.steps):
            return
        step = self.steps[self.current_index + 1]
        self._begin_step(step, forward=True)

    def step_backward(self) -> None:
        if self._active_step is not None or self.current_index < 0:
            return
        step = self.steps[self.current_index]
        self._begin_step(step, forward=False)

    def play(self) -> None:
        self.is_playing = True
        if self.current_index + 1 >= len(self.steps) and self.steps:
            self.stop()
            self.load_steps(self.steps, self.initial_state)
        if self._active_step is None:
            self.step_forward()

    def pause(self) -> None:
        self.is_playing = False

    def stop(self) -> None:
        self.is_playing = False
        self._timer.stop()
        self._active_step = None
        self._pending_action = None
        self._play_range_end_exclusive = None
        self.current_state = self.initial_state
        self.current_orientation = self.initial_orientation
        self.current_index = -1
        self.stateUpdated.emit(self.current_state, self.current_orientation, None, 1.0)
        self.stepChanged.emit(self.current_index)

    def _begin_step(self, step: PlaybackStep, forward: bool) -> None:
        self._active_step = step
        self._direction = 1 if forward else -1
        self._from_state = self.current_state
        self._from_orientation = self.current_orientation
        self._to_state = (
            apply_playback_step(self.current_state, step)
            if forward
            else apply_playback_step(self.current_state, invert_playback_step(step))
        )
        orientation_step = step if forward else invert_playback_step(step)
        self._to_orientation = self._apply_orientation_step(self.current_orientation, orientation_step)
        base_duration = 300.0 if "2" in step.notation else 220.0
        self._duration_ms = base_duration / self.speed_multiplier
        self._pause_gap_ms = 80.0 / self.speed_multiplier
        self._clock.restart()
        self._pending_action = None
        self._timer.start()
        self.stateUpdated.emit(self._from_state, self._from_orientation, step, 0.0)

    def _tick(self) -> None:
        if self._active_step is None:
            self._timer.stop()
            return

        elapsed = self._clock.elapsed()
        progress = min(1.0, elapsed / self._duration_ms) if self._duration_ms else 1.0
        eased = self._easing.valueForProgress(progress)
        self.stateUpdated.emit(self._from_state, self._from_orientation, self._active_step, eased)

        if progress < 1.0:
            return

        self.current_state = self._to_state
        self.current_orientation = self._to_orientation
        self._active_step = None
        self.stateUpdated.emit(self.current_state, self.current_orientation, None, 1.0)
        if self._direction > 0:
            self.current_index += 1
        else:
            self.current_index -= 1
        self.stepChanged.emit(self.current_index)

        reached_range_end = (
            self._direction > 0
            and self._play_range_end_exclusive is not None
            and self.current_index + 1 >= self._play_range_end_exclusive
        )
        if reached_range_end:
            self._play_range_end_exclusive = None
            self._timer.stop()
            self.is_playing = False
            self.playbackFinished.emit()
            return

        in_play_range = self._play_range_end_exclusive is not None and self.current_index + 1 < self._play_range_end_exclusive
        if self.is_playing and (in_play_range or self.continuous_mode) and self.current_index + 1 < len(self.steps):
            self._pending_action = self.step_forward
            QTimer.singleShot(int(self._pause_gap_ms), self._run_pending_action)
        else:
            self._play_range_end_exclusive = None
            self._timer.stop()
            self.is_playing = False
            self.playbackFinished.emit()

    def _run_pending_action(self) -> None:
        if self._pending_action is None or not self.is_playing:
            return
        action = self._pending_action
        self._pending_action = None
        action()

    def _apply_orientation_step(self, orientation: CubeOrientation, step: PlaybackStep) -> CubeOrientation:
        base = step.notation[0]
        if base not in {"x", "y", "z", "r", "l", "u", "d", "f", "b", "M", "E", "S"}:
            return orientation
        return orientation.applied_playback_notation(step.notation)
