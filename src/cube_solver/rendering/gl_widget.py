from __future__ import annotations

from dataclasses import dataclass
from math import cos, radians, sin

from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtGui import QColor, QFont, QMouseEvent, QPainter, QPainterPath, QPen, QPolygonF, QWheelEvent
from PySide6.QtOpenGLWidgets import QOpenGLWidget

from ..core.domain import CubeState, FaceletState
from ..core.domain import FACE_DISPLAY
from ..core.facelets import cube_state_to_facelets, facelet_index_for_position
from ..core.orientation import CENTER_INDEX_BY_FACE, CubeOrientation, apply_orientation_to_center_stickers
from ..core.playback import PlaybackStep, get_playback_spec
from .widgets import FACE_COLORS


@dataclass(frozen=True)
class FaceGeometry:
    face: str
    normal: tuple[float, float, float]
    corners: tuple[tuple[float, float, float], ...]
    inset: float


@dataclass(frozen=True)
class RenderPolygon:
    depth: float
    color: QColor
    points: tuple[QPointF, ...]
    outline: QColor
    outline_width: float


FACE_GEOMETRIES = (
    FaceGeometry(
        face="U",
        normal=(0.0, 1.0, 0.0),
        corners=(
            (-0.5, 0.5, -0.5),
            (0.5, 0.5, -0.5),
            (0.5, 0.5, 0.5),
            (-0.5, 0.5, 0.5),
        ),
        inset=0.18,
    ),
    FaceGeometry(
        face="D",
        normal=(0.0, -1.0, 0.0),
        corners=(
            (-0.5, -0.5, 0.5),
            (0.5, -0.5, 0.5),
            (0.5, -0.5, -0.5),
            (-0.5, -0.5, -0.5),
        ),
        inset=0.18,
    ),
    FaceGeometry(
        face="R",
        normal=(1.0, 0.0, 0.0),
        corners=(
            (0.5, 0.5, -0.5),
            (0.5, -0.5, -0.5),
            (0.5, -0.5, 0.5),
            (0.5, 0.5, 0.5),
        ),
        inset=0.18,
    ),
    FaceGeometry(
        face="L",
        normal=(-1.0, 0.0, 0.0),
        corners=(
            (-0.5, 0.5, 0.5),
            (-0.5, -0.5, 0.5),
            (-0.5, -0.5, -0.5),
            (-0.5, 0.5, -0.5),
        ),
        inset=0.18,
    ),
    FaceGeometry(
        face="F",
        normal=(0.0, 0.0, 1.0),
        corners=(
            (-0.5, 0.5, 0.5),
            (0.5, 0.5, 0.5),
            (0.5, -0.5, 0.5),
            (-0.5, -0.5, 0.5),
        ),
        inset=0.18,
    ),
    FaceGeometry(
        face="B",
        normal=(0.0, 0.0, -1.0),
        corners=(
            (0.5, 0.5, -0.5),
            (-0.5, 0.5, -0.5),
            (-0.5, -0.5, -0.5),
            (0.5, -0.5, -0.5),
        ),
        inset=0.18,
    ),
)

CENTER_LOGICAL_POSITIONS = {
    "U": (0, 1, 0),
    "D": (0, -1, 0),
    "R": (1, 0, 0),
    "L": (-1, 0, 0),
    "F": (0, 0, 1),
    "B": (0, 0, -1),
}


class CubeOpenGLWidget(QOpenGLWidget):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._state = CubeState.solved()
        self._orientation = CubeOrientation.identity()
        self._facelets_override: FaceletState | None = None
        self._highlight_indices: set[int] = set()
        self._step: PlaybackStep | None = None
        self._progress = 1.0
        self._yaw = -35.0
        self._pitch = 25.0
        self._zoom = 1.18
        self._last_pos = QPoint()
        self.setMinimumSize(420, 420)

    def set_animation_state(
        self,
        state: CubeState,
        orientation: CubeOrientation,
        step: PlaybackStep | None,
        progress: float,
    ) -> None:
        self._state = state
        self._orientation = orientation
        self._facelets_override = None
        self._highlight_indices.clear()
        self._step = step
        self._progress = progress
        self.update()

    def set_facelet_preview(self, facelets: FaceletState, highlight_indices: tuple[int, ...] | list[int] | set[int] = ()) -> None:
        self._facelets_override = facelets
        self._highlight_indices = set(highlight_indices)
        self._step = None
        self._progress = 1.0
        self.update()

    def reset_view(self) -> None:
        self._yaw = -35.0
        self._pitch = 25.0
        self._zoom = 1.18
        self.update()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        self._last_pos = event.position().toPoint()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if not (event.buttons() & Qt.MouseButton.LeftButton):
            return
        current = event.position().toPoint()
        delta = current - self._last_pos
        self._yaw += delta.x() * 0.6
        self._pitch = max(-89.0, min(89.0, self._pitch + delta.y() * 0.6))
        self._last_pos = current
        self.update()

    def wheelEvent(self, event: QWheelEvent) -> None:
        angle = event.angleDelta().y()
        self._zoom = max(0.5, min(2.5, self._zoom + angle / 2400.0))
        self.update()

    def paintGL(self) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(self.rect(), QColor("#131516"))

        polygons = self._build_render_polygons()
        polygons.sort(key=lambda polygon: polygon.depth)

        for polygon in polygons:
            path = QPainterPath()
            path.addPolygon(QPolygonF(list(polygon.points)))
            painter.setPen(QPen(polygon.outline, polygon.outline_width))
            painter.setBrush(polygon.color)
            painter.drawPath(path)

        self._draw_face_markers(painter)

        if self._step is not None:
            painter.setPen(QColor("#ffffff"))
            painter.drawText(18, 28, f"{self._step.notation}  {self._step.description_zh}")
        painter.end()

    def _build_render_polygons(self) -> list[RenderPolygon]:
        base_facelets = self._facelets_override or cube_state_to_facelets(self._state)
        facelets = FaceletState(apply_orientation_to_center_stickers(base_facelets.stickers, self._orientation))
        scene_scale = min(self.width(), self.height()) * 0.46 * self._zoom
        center_x = self.width() / 2
        center_y = self.height() / 2
        polygons: list[RenderPolygon] = []

        for cx in (-1, 0, 1):
            for cy in (-1, 0, 1):
                for cz in (-1, 0, 1):
                    world_center = self._animated_position(cx, cy, cz)
                    polygons.extend(
                        self._build_cubie_polygons(
                            world_center,
                            (cx, cy, cz),
                            facelets,
                            scene_scale,
                            center_x,
                            center_y,
                        )
                    )
        return polygons

    def _build_cubie_polygons(
        self,
        world_center: tuple[float, float, float],
        logical_position: tuple[int, int, int],
        facelets,
        scene_scale: float,
        center_x: float,
        center_y: float,
    ) -> list[RenderPolygon]:
        cx, cy, cz = logical_position
        polygons: list[RenderPolygon] = []

        body_faces: list[tuple[float, tuple[tuple[float, float, float], ...], tuple[QPointF, ...], QColor]] = []
        for geometry in FACE_GEOMETRIES:
            if not self._is_face_exposed(geometry.face, cx, cy, cz):
                continue
            transformed_normal = self._transform_normal(geometry.normal, logical_position)
            rotated_normal = self._rotate_vector(*transformed_normal)
            if rotated_normal[2] <= 0.0:
                continue

            outer_world = tuple(
                self._transform_cubie_point(logical_position, (px, py, pz))
                for px, py, pz in geometry.corners
            )
            outer_projected = tuple(
                self._project_point(*point, scene_scale, center_x, center_y)
                for point in outer_world
            )
            face_depth = sum(depth for _, _, depth in outer_projected) / 4.0

            sticker_world = self._sticker_corners(logical_position, geometry)
            sticker_projected = tuple(
                self._project_point(*point, scene_scale, center_x, center_y)
                for point in sticker_world
            )
            sticker_index = facelet_index_for_position(geometry.face, cx, cy, cz)
            color = FACE_COLORS[facelets.stickers[sticker_index]]
            sticker_outline = QColor("#3949ab") if sticker_index in self._highlight_indices else QColor("#111111")
            sticker_width = 2.6 if sticker_index in self._highlight_indices else 1.4
            body_faces.append(
                (
                    face_depth,
                    outer_world,
                    tuple(QPointF(px, py) for px, py, _ in sticker_projected),
                    color,
                    sticker_outline,
                    sticker_width,
                )
            )

        for face_depth, body_world, sticker_points, sticker_color, sticker_outline, sticker_width in body_faces:
            projected = tuple(self._project_point(*point, scene_scale, center_x, center_y) for point in body_world)
            polygons.append(
                RenderPolygon(
                    depth=face_depth,
                    color=QColor("#1f2224"),
                    points=tuple(QPointF(px, py) for px, py, _ in projected),
                    outline=QColor("#050505"),
                    outline_width=1.1,
                )
            )
            polygons.append(
                RenderPolygon(
                    depth=face_depth + 0.002,
                    color=sticker_color,
                    points=sticker_points,
                    outline=sticker_outline,
                    outline_width=sticker_width,
                )
            )
        return polygons

    def _is_face_exposed(self, face: str, x: int, y: int, z: int) -> bool:
        if face == "U":
            return y == 1
        if face == "D":
            return y == -1
        if face == "R":
            return x == 1
        if face == "L":
            return x == -1
        if face == "F":
            return z == 1
        return z == -1

    def _sticker_corners(
        self,
        logical_position: tuple[int, int, int],
        geometry: FaceGeometry,
    ) -> tuple[tuple[float, float, float], ...]:
        inset = geometry.inset
        nx, ny, nz = geometry.normal
        corners: list[tuple[float, float, float]] = []
        for px, py, pz in geometry.corners:
            local_x = px - (inset if px > 0 else -inset if px < 0 else 0.0)
            local_y = py - (inset if py > 0 else -inset if py < 0 else 0.0)
            local_z = pz - (inset if pz > 0 else -inset if pz < 0 else 0.0)
            corners.append(
                self._transform_cubie_point(
                    logical_position,
                    (local_x + nx * 0.045, local_y + ny * 0.045, local_z + nz * 0.045),
                )
            )
        return tuple(corners)

    def _project_point(
        self,
        x: float,
        y: float,
        z: float,
        scene_scale: float,
        center_x: float,
        center_y: float,
    ) -> tuple[float, float, float]:
        rx, ry, rz = self._rotate_point(x, y, z)
        camera_distance = 4.8
        perspective = scene_scale / (camera_distance - rz)
        screen_x = center_x + rx * perspective
        screen_y = center_y - ry * perspective
        return screen_x, screen_y, rz

    def _rotate_vector(self, x: float, y: float, z: float) -> tuple[float, float, float]:
        return self._rotate_point(x, y, z)

    def _draw_face_markers(self, painter: QPainter) -> None:
        scene_scale = min(self.width(), self.height()) * 0.46 * self._zoom
        center_x = self.width() / 2
        center_y = self.height() / 2
        base_facelets = self._facelets_override or cube_state_to_facelets(self._state)
        facelets = FaceletState(apply_orientation_to_center_stickers(base_facelets.stickers, self._orientation))
        markers: list[tuple[float, float, float, str, str]] = []
        for geometry in FACE_GEOMETRIES:
            logical_position = CENTER_LOGICAL_POSITIONS.get(geometry.face)
            if logical_position is None:
                continue
            transformed_normal = self._transform_normal(geometry.normal, logical_position)
            rotated_normal = self._rotate_vector(*transformed_normal)
            if rotated_normal[2] <= 0.0:
                continue
            sticker_world = self._sticker_corners(logical_position, geometry)
            anchor = (
                sum(point[0] for point in sticker_world) / 4.0 + transformed_normal[0] * 0.18,
                sum(point[1] for point in sticker_world) / 4.0 + transformed_normal[1] * 0.18,
                sum(point[2] for point in sticker_world) / 4.0 + transformed_normal[2] * 0.18,
            )
            px, py, depth = self._project_point(*anchor, scene_scale, center_x, center_y)
            cube_face = self._orientation.face_at_world(geometry.face)
            color_face = facelets.stickers[CENTER_INDEX_BY_FACE[geometry.face]]
            markers.append((depth, px, py, cube_face, color_face))

        markers.sort(key=lambda item: item[0])
        for _, px, py, cube_face, color_face in markers:
            self._draw_face_marker(painter, px, py, cube_face, color_face)

    def _draw_face_marker(self, painter: QPainter, px: float, py: float, face: str, color_face: str) -> None:
        text = f"{face} / {FACE_DISPLAY[color_face]}"
        painter.save()
        font = QFont(painter.font())
        font.setBold(True)
        font.setPointSize(9)
        painter.setFont(font)
        metrics = painter.fontMetrics()
        padding_x = 10
        padding_y = 6
        swatch_size = 16
        width = padding_x * 3 + swatch_size + metrics.horizontalAdvance(text)
        height = max(24, padding_y * 2 + swatch_size)
        rect_x = px - width / 2
        rect_y = py - height / 2
        painter.setPen(QPen(QColor("#111111"), 1.0))
        painter.setBrush(QColor(255, 255, 255, 220))
        painter.drawRoundedRect(rect_x, rect_y, width, height, 8, 8)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(FACE_COLORS[color_face])
        painter.drawRoundedRect(rect_x + padding_x, rect_y + (height - swatch_size) / 2, swatch_size, swatch_size, 4, 4)
        painter.setPen(QColor("#1d1d1d"))
        baseline = rect_y + (height + metrics.ascent() - metrics.descent()) / 2
        painter.drawText(rect_x + padding_x * 2 + swatch_size, baseline, text)
        painter.restore()

    def _transform_cubie_point(
        self,
        logical_position: tuple[int, int, int],
        local_point: tuple[float, float, float],
    ) -> tuple[float, float, float]:
        lx, ly, lz = local_point
        cx, cy, cz = logical_position
        px = cx + lx
        py = cy + ly
        pz = cz + lz
        if not self._is_active_layer(logical_position):
            return px, py, pz
        spec, _turns = get_playback_spec(self._step.notation)
        return self._rotate_layer_point(spec.axis, px, py, pz, self._current_step_angle())

    def _transform_normal(
        self,
        normal: tuple[float, float, float],
        logical_position: tuple[int, int, int],
    ) -> tuple[float, float, float]:
        nx, ny, nz = normal
        if not self._is_active_layer(logical_position):
            return nx, ny, nz
        spec, _turns = get_playback_spec(self._step.notation)
        return self._rotate_layer_vector(spec.axis, nx, ny, nz, self._current_step_angle())

    def _is_active_layer(self, logical_position: tuple[int, int, int]) -> bool:
        if self._step is None or self._progress >= 1.0:
            return False
        x, y, z = logical_position
        spec, _turns = get_playback_spec(self._step.notation)
        axis_index = {"x": 0, "y": 1, "z": 2}[spec.axis]
        return (x, y, z)[axis_index] in spec.layers

    def _rotate_point(self, x: float, y: float, z: float) -> tuple[float, float, float]:
        yaw = radians(self._yaw)
        pitch = radians(self._pitch)
        x1 = x * cos(yaw) - z * sin(yaw)
        z1 = x * sin(yaw) + z * cos(yaw)
        y1 = y * cos(pitch) - z1 * sin(pitch)
        z2 = y * sin(pitch) + z1 * cos(pitch)
        return x1, y1, z2

    def _animated_position(self, x: float, y: float, z: float) -> tuple[float, float, float]:
        if not self._is_active_layer((int(x), int(y), int(z))):
            return x, y, z
        spec, _turns = get_playback_spec(self._step.notation)
        return self._rotate_layer_point(spec.axis, x, y, z, self._current_step_angle())

    def _current_step_angle(self) -> float:
        _spec, turns = get_playback_spec(self._step.notation)
        return 90.0 * turns * self._progress

    def _rotate_layer_point(self, axis: str, x: float, y: float, z: float, angle_deg: float) -> tuple[float, float, float]:
        angle = radians(angle_deg)
        if axis == "y":
            x1 = x * cos(angle) - z * sin(angle)
            z1 = x * sin(angle) + z * cos(angle)
            return x1, y, z1
        if axis == "x":
            y1 = y * cos(angle) - z * sin(angle)
            z1 = y * sin(angle) + z * cos(angle)
            return x, y1, z1
        x1 = x * cos(angle) - y * sin(angle)
        y1 = x * sin(angle) + y * cos(angle)
        return x1, y1, z

    def _rotate_layer_vector(self, axis: str, x: float, y: float, z: float, angle_deg: float) -> tuple[float, float, float]:
        return self._rotate_layer_point(axis, x, y, z, angle_deg)
