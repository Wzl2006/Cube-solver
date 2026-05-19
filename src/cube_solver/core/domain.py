from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum, StrEnum
from typing import Iterable


FACE_ORDER = ("U", "R", "F", "D", "L", "B")


class Face(StrEnum):
    U = "U"
    R = "R"
    F = "F"
    D = "D"
    L = "L"
    B = "B"


class Move(IntEnum):
    U = 0
    U2 = 1
    U_PRIME = 2
    R = 3
    R2 = 4
    R_PRIME = 5
    F = 6
    F2 = 7
    F_PRIME = 8
    D = 9
    D2 = 10
    D_PRIME = 11
    L = 12
    L2 = 13
    L_PRIME = 14
    B = 15
    B2 = 16
    B_PRIME = 17

    @property
    def notation(self) -> str:
        return MOVE_NOTATIONS[int(self)]

    @property
    def face(self) -> Face:
        return Face(FACE_ORDER[int(self) // 3])

    @property
    def turns(self) -> int:
        return (int(self) % 3) + 1


MOVE_NOTATIONS = (
    "U",
    "U2",
    "U'",
    "R",
    "R2",
    "R'",
    "F",
    "F2",
    "F'",
    "D",
    "D2",
    "D'",
    "L",
    "L2",
    "L'",
    "B",
    "B2",
    "B'",
)

MOVE_DESCRIPTIONS_ZH = {
    "U": "\u4e0a\u9762\u987a\u65f6\u9488 90\u00b0",
    "U2": "\u4e0a\u9762\u65cb\u8f6c 180\u00b0",
    "U'": "\u4e0a\u9762\u9006\u65f6\u9488 90\u00b0",
    "R": "\u53f3\u9762\u987a\u65f6\u9488 90\u00b0",
    "R2": "\u53f3\u9762\u65cb\u8f6c 180\u00b0",
    "R'": "\u53f3\u9762\u9006\u65f6\u9488 90\u00b0",
    "F": "\u524d\u9762\u987a\u65f6\u9488 90\u00b0",
    "F2": "\u524d\u9762\u65cb\u8f6c 180\u00b0",
    "F'": "\u524d\u9762\u9006\u65f6\u9488 90\u00b0",
    "D": "\u4e0b\u9762\u987a\u65f6\u9488 90\u00b0",
    "D2": "\u4e0b\u9762\u65cb\u8f6c 180\u00b0",
    "D'": "\u4e0b\u9762\u9006\u65f6\u9488 90\u00b0",
    "L": "\u5de6\u9762\u987a\u65f6\u9488 90\u00b0",
    "L2": "\u5de6\u9762\u65cb\u8f6c 180\u00b0",
    "L'": "\u5de6\u9762\u9006\u65f6\u9488 90\u00b0",
    "B": "\u540e\u9762\u987a\u65f6\u9488 90\u00b0",
    "B2": "\u540e\u9762\u65cb\u8f6c 180\u00b0",
    "B'": "\u540e\u9762\u9006\u65f6\u9488 90\u00b0",
}

FACE_DISPLAY = {
    "U": "\u767d",
    "R": "\u7ea2",
    "F": "\u7eff",
    "D": "\u9ec4",
    "L": "\u6a59",
    "B": "\u84dd",
}


@dataclass(frozen=True)
class FaceletState:
    stickers: tuple[str, ...]

    def __post_init__(self) -> None:
        if len(self.stickers) != 54:
            raise ValueError("FaceletState requires exactly 54 stickers.")

    @classmethod
    def solved(cls) -> "FaceletState":
        return cls(tuple(face for face in FACE_ORDER for _ in range(9)))

    def with_updates(self, updates: dict[int, str]) -> "FaceletState":
        stickers = list(self.stickers)
        for index, color in updates.items():
            stickers[index] = color
        return FaceletState(tuple(stickers))

    def color_counts(self) -> dict[str, int]:
        counts = {face: 0 for face in FACE_ORDER}
        for sticker in self.stickers:
            counts[sticker] = counts.get(sticker, 0) + 1
        return counts


@dataclass(frozen=True)
class CubeState:
    corner_perm: tuple[int, ...]
    corner_ori: tuple[int, ...]
    edge_perm: tuple[int, ...]
    edge_ori: tuple[int, ...]

    def __post_init__(self) -> None:
        if len(self.corner_perm) != 8 or len(self.corner_ori) != 8:
            raise ValueError("Corner arrays must contain 8 items.")
        if len(self.edge_perm) != 12 or len(self.edge_ori) != 12:
            raise ValueError("Edge arrays must contain 12 items.")

    @classmethod
    def solved(cls) -> "CubeState":
        return cls(
            corner_perm=tuple(range(8)),
            corner_ori=(0,) * 8,
            edge_perm=tuple(range(12)),
            edge_ori=(0,) * 12,
        )

    def is_solved(self) -> bool:
        return self == CubeState.solved()


@dataclass(frozen=True)
class ValidationResult:
    ok: bool
    message: str
    cube_state: CubeState | None = None
    error_code: str | None = None
    suggested_fix: str | None = None
    highlight_indices: tuple[int, ...] = ()


@dataclass(frozen=True)
class SolutionStep:
    move: Move
    notation: str
    description_zh: str
    index: int


def build_solution_steps(moves: Iterable[Move]) -> list[SolutionStep]:
    steps: list[SolutionStep] = []
    for index, move in enumerate(moves, start=1):
        notation = move.notation
        steps.append(
            SolutionStep(
                move=move,
                notation=notation,
                description_zh=MOVE_DESCRIPTIONS_ZH[notation],
                index=index,
            )
        )
    return steps
