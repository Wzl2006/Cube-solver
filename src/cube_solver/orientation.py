from __future__ import annotations

from dataclasses import dataclass

from .domain import FaceletState
from .playback import apply_playback_notation_to_facelets, get_playback_spec


FACE_NORMALS = {
    "U": (0, 1, 0),
    "D": (0, -1, 0),
    "R": (1, 0, 0),
    "L": (-1, 0, 0),
    "F": (0, 0, 1),
    "B": (0, 0, -1),
}

NORMAL_TO_FACE = {value: key for key, value in FACE_NORMALS.items()}
CENTER_INDEX_BY_FACE = {
    "U": 4,
    "R": 13,
    "F": 22,
    "D": 31,
    "L": 40,
    "B": 49,
}


@dataclass(frozen=True)
class CubeOrientation:
    world_to_cube: dict[str, str]

    @classmethod
    def identity(cls) -> "CubeOrientation":
        return cls({face: face for face in FACE_NORMALS})

    def face_at_world(self, world_face: str) -> str:
        return self.world_to_cube[world_face]

    def rotated(self, axis: str, turns: int) -> "CubeOrientation":
        normalized_turns = turns % 4
        if normalized_turns == 0:
            return self
        notation = _notation_for_axis_turns(axis, turns)
        return self.applied_playback_notation(notation)

    def applied_playback_notation(self, notation: str) -> "CubeOrientation":
        stickers = list(FaceletState.solved().stickers)
        for world_face, center_index in CENTER_INDEX_BY_FACE.items():
            stickers[center_index] = self.world_to_cube[world_face]
        rotated = apply_playback_notation_to_facelets(FaceletState(tuple(stickers)), notation)
        mapping = {
            world_face: rotated.stickers[center_index]
            for world_face, center_index in CENTER_INDEX_BY_FACE.items()
        }
        return CubeOrientation(mapping)


def apply_orientation_to_center_stickers(stickers: tuple[str, ...], orientation: CubeOrientation) -> tuple[str, ...]:
    oriented = list(stickers)
    for world_face, center_index in CENTER_INDEX_BY_FACE.items():
        cube_face = orientation.face_at_world(world_face)
        oriented[center_index] = cube_face
    return tuple(oriented)


def _notation_for_axis_turns(axis: str, turns: int) -> str:
    normalized = turns % 4
    candidates = (axis, f"{axis}2", f"{axis}'")
    for notation in candidates:
        _spec, notation_turns = get_playback_spec(notation)
        if notation_turns % 4 == normalized:
            return notation
    raise ValueError(f"unsupported whole-cube rotation: axis={axis}, turns={turns}")
