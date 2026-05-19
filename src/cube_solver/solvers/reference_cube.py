from __future__ import annotations

from dataclasses import dataclass

from ..core.domain import CubeState, FaceletState
from ..core.facelets import cube_state_to_facelets, facelets_to_cube_state
from ..core.playback import apply_playback_notation_to_facelets
from ..human.actions import extract_move_notations


F = 0
R = 1
B = 2
L = 3
U = 4
D = 5
M = 6
E = 7
S = 8

REFERENCE_FACE_ORDER = ("F", "R", "B", "L", "U", "D")
REFERENCE_FACE_TO_STANDARD = {
    "F": slice(18, 27),
    "R": slice(9, 18),
    "B": slice(45, 54),
    "L": slice(36, 45),
    "U": slice(0, 9),
    "D": slice(27, 36),
}
REFERENCE_COLOR_BY_FACE = {
    "F": 0,
    "R": 1,
    "B": 2,
    "L": 3,
    "U": 4,
    "D": 5,
}
REFERENCE_FACE_BY_COLOR = {value: key for key, value in REFERENCE_COLOR_BY_FACE.items()}

# Keep the token semantics aligned with cube.c, including the current lowercase `b`
# implementation in the reference source.
REFERENCE_MOVE_EQUIVALENTS = {
    "F": ("F",),
    "f": ("F", "S"),
    "R": ("R",),
    "r": ("R", "M'"),
    "B": ("B",),
    "b": ("S'",),
    "L": ("L",),
    "l": ("L", "M"),
    "U": ("U",),
    "u": ("U", "E'"),
    "D": ("D",),
    "d": ("D", "E"),
    "M": ("M",),
    "E": ("E",),
    "S": ("S",),
    "x": ("R", "M'", "L'"),
    "y": ("U", "E'", "D'"),
    "z": ("F", "S", "B'"),
}
REFERENCE_MOVE_BY_INDEX = {
    F: "F",
    R: "R",
    B: "B",
    L: "L",
    U: "U",
    D: "D",
    M: "M",
    E: "E",
    S: "S",
}

REFERENCE_ROTATION_SEQUENCES: tuple[tuple[str, ...], ...] = (
    (),
    ("x",),
    ("x2",),
    ("x'",),
    ("y",),
    ("y", "x"),
    ("y", "x2"),
    ("y", "x'"),
    ("y2",),
    ("y2", "x"),
    ("y2", "x2"),
    ("y2", "x'"),
    ("y'",),
    ("y'", "x"),
    ("y'", "x2"),
    ("y'", "x'"),
    ("z",),
    ("z", "x"),
    ("z", "x2"),
    ("z", "x'"),
    ("z'",),
    ("z'", "x"),
    ("z'", "x2"),
    ("z'", "x'"),
)


def _with_suffix(notation: str, suffix: str) -> str:
    base = notation[0]
    base_suffix = notation[1:]
    if suffix == "2":
        return f"{base}2"
    if suffix == "'":
        if base_suffix == "'":
            return base
        return f"{base}'"
    return notation


def _reference_token_to_playback_notations(token: str) -> tuple[str, ...]:
    base = token[0]
    suffix = token[1:]
    equivalents = REFERENCE_MOVE_EQUIVALENTS.get(base)
    if equivalents is None:
        raise ValueError(f"unsupported reference move token: {token}")
    return tuple(_with_suffix(notation, suffix) for notation in equivalents)


def reference_faces_from_facelets(facelets: FaceletState) -> tuple[tuple[int, ...], ...]:
    faces: list[tuple[int, ...]] = []
    stickers = facelets.stickers
    for face in REFERENCE_FACE_ORDER:
        face_slice = REFERENCE_FACE_TO_STANDARD[face]
        faces.append(tuple(REFERENCE_COLOR_BY_FACE[sticker] for sticker in stickers[face_slice]))
    return tuple(faces)


def facelets_from_reference_faces(faces: tuple[tuple[int, ...], ...]) -> FaceletState:
    stickers = ["?"] * 54
    for index, face in enumerate(REFERENCE_FACE_ORDER):
        face_slice = REFERENCE_FACE_TO_STANDARD[face]
        stickers[face_slice] = [REFERENCE_FACE_BY_COLOR[color] for color in faces[index]]
    return FaceletState(tuple(stickers))


def cube_state_to_reference_faces(state: CubeState) -> tuple[tuple[int, ...], ...]:
    return reference_faces_from_facelets(cube_state_to_facelets(state))


def reference_faces_to_cube_state(faces: tuple[tuple[int, ...], ...]) -> CubeState:
    return facelets_to_cube_state(facelets_from_reference_faces(faces))


@dataclass
class ReferenceCube:
    faces: list[list[int]]

    @classmethod
    def from_cube_state(cls, state: CubeState) -> "ReferenceCube":
        return cls([list(face) for face in cube_state_to_reference_faces(state)])

    @classmethod
    def solved(cls) -> "ReferenceCube":
        return cls.from_cube_state(CubeState.solved())

    def copy(self) -> "ReferenceCube":
        return ReferenceCube([face[:] for face in self.faces])

    def __getitem__(self, index: int) -> list[int]:
        return self.faces[index]

    def as_tuple(self) -> tuple[tuple[int, ...], ...]:
        return tuple(tuple(face) for face in self.faces)

    def to_facelets(self) -> FaceletState:
        return facelets_from_reference_faces(self.as_tuple())

    def to_cube_state(self) -> CubeState:
        return reference_faces_to_cube_state(self.as_tuple())

    def run_algorithm(self, algorithm: str) -> None:
        facelets = self.to_facelets()
        for token in extract_move_notations(algorithm):
            for notation in _reference_token_to_playback_notations(token):
                facelets = apply_playback_notation_to_facelets(facelets, notation)
        updated = reference_faces_from_facelets(facelets)
        self.faces = [list(face) for face in updated]

    def move_index(self, move: int, times: int) -> None:
        if times <= 0:
            return
        notation = REFERENCE_MOVE_BY_INDEX[move]
        suffix = ""
        normalized = times % 4
        if normalized == 0:
            return
        if normalized == 2:
            suffix = "2"
        elif normalized == 3:
            suffix = "'"
        self.run_algorithm(f"{notation}{suffix}")


def apply_reference_algorithm(state: CubeState, algorithm: str) -> CubeState:
    cube = ReferenceCube.from_cube_state(state)
    cube.run_algorithm(algorithm)
    return cube.to_cube_state()


def normalize_reference_cube_orientation(cube: ReferenceCube) -> tuple[ReferenceCube, tuple[str, ...]]:
    expected_centers = (0, 1, 2, 3, 4, 5)
    for sequence in REFERENCE_ROTATION_SEQUENCES:
        rotated = cube.copy()
        for notation in sequence:
            rotated.run_algorithm(notation)
        centers = tuple(rotated[index][4] for index in (F, R, B, L, U, D))
        if centers == expected_centers:
            return rotated, sequence
    raise ValueError("unable to normalize reference cube orientation")


def normalize_cube_state_orientation(state: CubeState) -> tuple[CubeState, tuple[str, ...]]:
    cube = ReferenceCube.from_cube_state(state)
    normalized_cube, sequence = normalize_reference_cube_orientation(cube)
    return normalized_cube.to_cube_state(), sequence
