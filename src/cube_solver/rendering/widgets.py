from __future__ import annotations

from dataclasses import dataclass

from PySide6.QtCore import QPoint, Qt, Signal
from PySide6.QtGui import QColor, QMouseEvent, QPainter, QPaintEvent, QPen
from PySide6.QtWidgets import QButtonGroup, QFrame, QGridLayout, QHBoxLayout, QLabel, QSizePolicy, QToolButton, QWidget

from ..core.domain import CubeState, FACE_DISPLAY, FACE_ORDER, FaceletState
from ..core.facelets import cube_state_to_facelets


FACE_COLORS = {
    "U": QColor("#f5f5f5"),
    "R": QColor("#d53b2f"),
    "F": QColor("#2c9f46"),
    "D": QColor("#f0cb38"),
    "L": QColor("#ef8b2c"),
    "B": QColor("#2f65c8"),
}

FACE_LAYOUT = {
    "U": (0, 1),
    "L": (1, 0),
    "F": (1, 1),
    "R": (1, 2),
    "B": (1, 3),
    "D": (2, 1),
}

FACE_CENTERS = {4, 13, 22, 31, 40, 49}


@dataclass(frozen=True)
class StickerRect:
    index: int
    x: int
    y: int
    size: int

    def contains(self, point: QPoint) -> bool:
        return self.x <= point.x() <= self.x + self.size and self.y <= point.y() <= self.y + self.size


class FaceletEditorWidget(QWidget):
    faceletsChanged = Signal(object)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(320, 240)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self._current_color = "U"
        self._facelets = FaceletState.solved()
        self._sticker_rects: list[StickerRect] = []
        self._highlight_indices: set[int] = set()

    def facelets(self) -> FaceletState:
        return self._facelets

    def set_current_color(self, color: str) -> None:
        self._current_color = color

    def set_facelets(self, facelets: FaceletState) -> None:
        self._facelets = facelets
        self.update()
        self.faceletsChanged.emit(facelets)

    def set_highlight_indices(self, indices: tuple[int, ...] | list[int] | set[int]) -> None:
        self._highlight_indices = set(indices)
        self.update()

    def reset_solved(self) -> None:
        self.set_facelets(FaceletState.solved())

    def clear_non_centers(self) -> None:
        stickers = list(self._facelets.stickers)
        for face_index, face in enumerate(FACE_ORDER):
            for offset in range(9):
                index = face_index * 9 + offset
                if index in FACE_CENTERS:
                    stickers[index] = face
                else:
                    stickers[index] = "U"
        self.set_facelets(FaceletState(tuple(stickers)))

    def set_from_cube_state(self, state: CubeState) -> None:
        self.set_facelets(cube_state_to_facelets(state))

    def paintEvent(self, event: QPaintEvent) -> None:
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(self.rect(), QColor("#f4f0ea"))

        gap = 8
        sticker_size = max(22, min((self.width() - gap * 16) // 12, (self.height() - gap * 12) // 9))
        origin_x = max(12, (self.width() - (sticker_size * 12 + gap * 11)) // 2)
        origin_y = max(12, (self.height() - (sticker_size * 9 + gap * 8)) // 2)
        self._sticker_rects.clear()

        painter.setPen(QPen(QColor("#3b2f2a"), 1.5))
        for face_index, face in enumerate(FACE_ORDER):
            face_row, face_col = FACE_LAYOUT[face]
            base_x = origin_x + face_col * (sticker_size * 3 + gap * 3)
            base_y = origin_y + face_row * (sticker_size * 3 + gap * 3)
            for local_row in range(3):
                for local_col in range(3):
                    sticker_index = face_index * 9 + local_row * 3 + local_col
                    x = base_x + local_col * (sticker_size + gap)
                    y = base_y + local_row * (sticker_size + gap)
                    self._sticker_rects.append(StickerRect(sticker_index, x, y, sticker_size))
                    painter.setBrush(FACE_COLORS[self._facelets.stickers[sticker_index]])
                    painter.drawRoundedRect(x, y, sticker_size, sticker_size, 4, 4)
                    if sticker_index in self._highlight_indices:
                        painter.save()
                        painter.setPen(Qt.PenStyle.NoPen)
                        painter.setBrush(QColor(57, 73, 171, 70))
                        painter.drawRoundedRect(x + 1, y + 1, sticker_size - 2, sticker_size - 2, 4, 4)
                        painter.setPen(QPen(QColor("#3949ab"), 3))
                        painter.setBrush(Qt.BrushStyle.NoBrush)
                        painter.drawRoundedRect(x - 2, y - 2, sticker_size + 4, sticker_size + 4, 6, 6)
                        painter.restore()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() != Qt.MouseButton.LeftButton:
            return
        point = event.position().toPoint()
        for sticker in self._sticker_rects:
            if not sticker.contains(point):
                continue
            if sticker.index in FACE_CENTERS:
                return
            self.set_facelets(self._facelets.with_updates({sticker.index: self._current_color}))
            return


class ColorPaletteWidget(QWidget):
    colorChanged = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        self._group = QButtonGroup(self)
        self._group.setExclusive(True)
        for index, face in enumerate(FACE_ORDER):
            button = QToolButton(self)
            button.setText(FACE_DISPLAY[face])
            button.setCheckable(True)
            button.setAutoRaise(False)
            button.setStyleSheet(
                f"QToolButton {{ background: {FACE_COLORS[face].name()}; border: 2px solid #5e524a; padding: 8px; }}"
                "QToolButton:checked { border: 3px solid #1a1a1a; }"
            )
            if index == 0:
                button.setChecked(True)
            self._group.addButton(button)
            self._group.setId(button, index)
            layout.addWidget(button)
        self._group.idClicked.connect(lambda idx: self.colorChanged.emit(FACE_ORDER[idx]))


class ColorCountWidget(QFrame):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFrameShape(QFrame.Shape.StyledPanel)
        layout = QGridLayout(self)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setHorizontalSpacing(12)
        self._labels: dict[str, QLabel] = {}
        for row, face in enumerate(FACE_ORDER):
            swatch = QLabel("")
            swatch.setFixedSize(18, 18)
            swatch.setStyleSheet(
                f"background: {FACE_COLORS[face].name()};"
                "border: 1px solid #5a5149; border-radius: 4px;"
            )
            name = QLabel(f"{face} / {FACE_DISPLAY[face]}")
            value = QLabel("9 / 9")
            layout.addWidget(swatch, row, 0)
            layout.addWidget(name, row, 1)
            layout.addWidget(value, row, 2)
            self._labels[face] = value

    def update_counts(self, facelets: FaceletState) -> None:
        counts = facelets.color_counts()
        for face, label in self._labels.items():
            count = counts.get(face, 0)
            label.setText(f"{count} / 9")
            label.setStyleSheet("color: #1d6f42;" if count == 9 else "color: #ad2e24;")
