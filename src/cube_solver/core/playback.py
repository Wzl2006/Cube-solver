from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Iterable

from .cube import apply_move
from .domain import CubeState, FaceletState, Move
from .facelets import cube_state_to_facelets, facelet_index_for_position, facelets_to_cube_state


@dataclass(frozen=True)
class PlaybackMoveSpec:
    axis: str
    layers: tuple[int, ...]
    base_turns: int
    label_zh: str


@dataclass(frozen=True)
class PlaybackStep:
    notation: str
    description_zh: str
    index: int


PLAYBACK_BASE_SPECS: dict[str, PlaybackMoveSpec] = {
    "U": PlaybackMoveSpec("y", (1,), 1, "上面"),
    "R": PlaybackMoveSpec("x", (1,), -1, "右面"),
    "F": PlaybackMoveSpec("z", (1,), -1, "前面"),
    "D": PlaybackMoveSpec("y", (-1,), -1, "下面"),
    "L": PlaybackMoveSpec("x", (-1,), 1, "左面"),
    "B": PlaybackMoveSpec("z", (-1,), 1, "后面"),
    "r": PlaybackMoveSpec("x", (0, 1), -1, "右两层"),
    "l": PlaybackMoveSpec("x", (-1, 0), 1, "左两层"),
    "u": PlaybackMoveSpec("y", (0, 1), 1, "上两层"),
    "d": PlaybackMoveSpec("y", (-1, 0), -1, "下两层"),
    "f": PlaybackMoveSpec("z", (0, 1), -1, "前两层"),
    "b": PlaybackMoveSpec("z", (-1, 0), 1, "后两层"),
    "M": PlaybackMoveSpec("x", (0,), 1, "M 切片"),
    "E": PlaybackMoveSpec("y", (0,), -1, "E 切片"),
    "S": PlaybackMoveSpec("z", (0,), -1, "S 切片"),
    "x": PlaybackMoveSpec("x", (-1, 0, 1), -1, "整球 X 旋转"),
    "y": PlaybackMoveSpec("y", (-1, 0, 1), 1, "整球 Y 旋转"),
    "z": PlaybackMoveSpec("z", (-1, 0, 1), -1, "整球 Z 旋转"),
}

PLAYBACK_NOTATION_SET = frozenset(
    f"{base}{suffix}"
    for base in PLAYBACK_BASE_SPECS
    for suffix in ("", "2", "'")
)

FACE_NORMALS = {
    "U": (0, 1, 0),
    "D": (0, -1, 0),
    "R": (1, 0, 0),
    "L": (-1, 0, 0),
    "F": (0, 0, 1),
    "B": (0, 0, -1),
}
NORMAL_TO_FACE = {value: key for key, value in FACE_NORMALS.items()}
CENTER_FACELETS = (4, 13, 22, 31, 40, 49)
MOVE_LOOKUP = {move.notation: move for move in Move}


def is_playback_notation_supported(notation: str) -> bool:
    return notation in PLAYBACK_NOTATION_SET


def _is_face_exposed(face: str, x: int, y: int, z: int) -> bool:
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


def _build_facelet_specs() -> tuple[tuple[int, int, int, str], ...]:
    specs: list[tuple[int, int, int, str] | None] = [None] * 54
    for x in (-1, 0, 1):
        for y in (-1, 0, 1):
            for z in (-1, 0, 1):
                for face in FACE_NORMALS:
                    if not _is_face_exposed(face, x, y, z):
                        continue
                    index = facelet_index_for_position(face, x, y, z)
                    specs[index] = (x, y, z, face)
    return tuple(spec for spec in specs if spec is not None)


FACELET_SPECS = _build_facelet_specs()


def get_playback_spec(notation: str) -> tuple[PlaybackMoveSpec, int]:
    if notation not in PLAYBACK_NOTATION_SET:
        raise ValueError(f"unsupported playback notation: {notation}")
    base = notation[0]
    suffix = notation[1:]
    spec = PLAYBACK_BASE_SPECS[base]
    turns = spec.base_turns
    if suffix == "2":
        turns *= 2
    elif suffix == "'":
        turns *= -1
    return spec, turns


def playback_description(notation: str) -> str:
    spec, turns = get_playback_spec(notation)
    if abs(turns) == 2:
        return f"{spec.label_zh}旋转 180°"
    direction = "顺时针 90°" if turns > 0 else "逆时针 90°"
    return f"{spec.label_zh}{direction}"


def build_playback_steps(notations: Iterable[str]) -> list[PlaybackStep]:
    steps: list[PlaybackStep] = []
    for index, notation in enumerate(notations, start=1):
        steps.append(
            PlaybackStep(
                notation=notation,
                description_zh=playback_description(notation),
                index=index,
            )
        )
    return steps


def build_playback_steps_from_moves(moves: Iterable[Move]) -> list[PlaybackStep]:
    return build_playback_steps(move.notation for move in moves)


def invert_playback_step(step: PlaybackStep) -> PlaybackStep:
    notation = step.notation
    if notation.endswith("2"):
        return PlaybackStep(notation=notation, description_zh=playback_description(notation), index=step.index)
    if notation.endswith("'"):
        inverse = notation[:-1]
    else:
        inverse = f"{notation}'"
    return PlaybackStep(notation=inverse, description_zh=playback_description(inverse), index=step.index)


def _rotate_vector(vector: tuple[int, int, int], axis: str, turns: int) -> tuple[int, int, int]:
    turns %= 4
    x, y, z = vector
    for _ in range(turns):
        if axis == "x":
            x, y, z = x, -z, y
        elif axis == "y":
            x, y, z = -z, y, x
        else:
            x, y, z = -y, x, z
    return x, y, z


@lru_cache(maxsize=None)
def _facelet_permutation(notation: str) -> tuple[int, ...]:
    spec, turns = get_playback_spec(notation)
    axis = spec.axis
    axis_index = {"x": 0, "y": 1, "z": 2}[axis]
    permutation = [0] * 54
    for index, (x, y, z, face) in enumerate(FACELET_SPECS):
        position = (x, y, z)
        if position[axis_index] not in spec.layers:
            permutation[index] = index
            continue
        rotated_position = _rotate_vector(position, axis, turns)
        rotated_normal = _rotate_vector(FACE_NORMALS[face], axis, turns)
        new_face = NORMAL_TO_FACE[rotated_normal]
        permutation[index] = facelet_index_for_position(new_face, *rotated_position)
    return tuple(permutation)


def apply_playback_step(state: CubeState, step: PlaybackStep) -> CubeState:
    if step.notation in MOVE_LOOKUP:
        return apply_move(state, MOVE_LOOKUP[step.notation])
    return facelets_to_cube_state(apply_playback_notation_to_facelets(cube_state_to_facelets(state), step.notation))


def apply_playback_notation_to_facelets(facelets: FaceletState, notation: str) -> FaceletState:
    stickers = list(facelets.stickers)
    new_stickers = ["?"] * 54
    permutation = _facelet_permutation(notation)
    for index, new_index in enumerate(permutation):
        new_stickers[new_index] = stickers[index]
    return FaceletState(tuple(new_stickers))
