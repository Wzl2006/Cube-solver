from __future__ import annotations

from .cube import DB, DBL, DFR, DLF, DR, DRB, FL, FR, UB, UBR, UF, UFL, UL, ULB, UR, URF, BL, BR, DF, DL
from .domain import CubeState, FACE_ORDER, FaceletState


U1, U2, U3, U4, U5, U6, U7, U8, U9 = range(0, 9)
R1, R2, R3, R4, R5, R6, R7, R8, R9 = range(9, 18)
F1, F2, F3, F4, F5, F6, F7, F8, F9 = range(18, 27)
D1, D2, D3, D4, D5, D6, D7, D8, D9 = range(27, 36)
L1, L2, L3, L4, L5, L6, L7, L8, L9 = range(36, 45)
B1, B2, B3, B4, B5, B6, B7, B8, B9 = range(45, 54)

CORNER_FACELETS = (
    (U9, R1, F3),
    (U7, F1, L3),
    (U1, L1, B3),
    (U3, B1, R3),
    (D3, F9, R7),
    (D1, L9, F7),
    (D7, B9, L7),
    (D9, R9, B7),
)

EDGE_FACELETS = (
    (U6, R2),
    (U8, F2),
    (U4, L2),
    (U2, B2),
    (D6, R8),
    (D2, F8),
    (D4, L8),
    (D8, B8),
    (F6, R4),
    (F4, L6),
    (B6, L4),
    (B4, R6),
)

CORNER_COLORS = (
    ("U", "R", "F"),
    ("U", "F", "L"),
    ("U", "L", "B"),
    ("U", "B", "R"),
    ("D", "F", "R"),
    ("D", "L", "F"),
    ("D", "B", "L"),
    ("D", "R", "B"),
)

EDGE_COLORS = (
    ("U", "R"),
    ("U", "F"),
    ("U", "L"),
    ("U", "B"),
    ("D", "R"),
    ("D", "F"),
    ("D", "L"),
    ("D", "B"),
    ("F", "R"),
    ("F", "L"),
    ("B", "L"),
    ("B", "R"),
)


def facelets_to_string(facelets: FaceletState) -> str:
    return "".join(facelets.stickers)


def string_to_facelets(text: str) -> FaceletState:
    cleaned = "".join(char for char in text.upper() if not char.isspace())
    if len(cleaned) != 54:
        raise ValueError("状态字符串长度必须正好为 54。")
    invalid = sorted({char for char in cleaned if char not in FACE_ORDER})
    if invalid:
        joined = ", ".join(invalid)
        raise ValueError(f"状态字符串包含非法字符: {joined}。仅允许 U R F D L B。")
    return FaceletState(tuple(cleaned))


def facelet_index_for_position(face: str, x: int, y: int, z: int) -> int:
    if face == "U":
        return (0 * 9) + (z + 1) * 3 + (x + 1)
    if face == "R":
        return (1 * 9) + (1 - y) * 3 + (1 - z)
    if face == "F":
        return (2 * 9) + (1 - y) * 3 + (x + 1)
    if face == "D":
        return (3 * 9) + (1 - z) * 3 + (x + 1)
    if face == "L":
        return (4 * 9) + (1 - y) * 3 + (z + 1)
    if face == "B":
        return (5 * 9) + (1 - y) * 3 + (1 - x)
    raise ValueError(f"Unknown face: {face}")


def cube_state_to_facelets(state: CubeState) -> FaceletState:
    stickers = ["?"] * 54
    for face_index, face in enumerate(FACE_ORDER):
        stickers[face_index * 9 + 4] = face

    for position, facelets in enumerate(CORNER_FACELETS):
        cubie = state.corner_perm[position]
        orientation = state.corner_ori[position]
        colors = CORNER_COLORS[cubie]
        for offset, facelet in enumerate(facelets):
            stickers[facelet] = colors[(offset - orientation) % 3]

    for position, facelets in enumerate(EDGE_FACELETS):
        cubie = state.edge_perm[position]
        orientation = state.edge_ori[position]
        colors = EDGE_COLORS[cubie]
        stickers[facelets[0]] = colors[orientation % 2]
        stickers[facelets[1]] = colors[(orientation + 1) % 2]

    return FaceletState(tuple(stickers))


def facelets_to_cube_state(facelets: FaceletState) -> CubeState:
    stickers = facelets.stickers
    corner_perm = [-1] * 8
    corner_ori = [0] * 8
    edge_perm = [-1] * 12
    edge_ori = [0] * 12

    for position, facelet_indices in enumerate(CORNER_FACELETS):
        colors = tuple(stickers[index] for index in facelet_indices)
        for cubie, target in enumerate(CORNER_COLORS):
            if set(colors) != set(target):
                continue
            orientation = next((idx for idx, color in enumerate(colors) if color in ("U", "D")), None)
            if orientation is None:
                continue
            rotated = tuple(colors[(orientation + offset) % 3] for offset in range(3))
            if rotated == target:
                corner_perm[position] = cubie
                corner_ori[position] = orientation % 3
                break
        if corner_perm[position] == -1:
            raise ValueError(f"角块颜色组合非法: {colors}")

    for position, facelet_indices in enumerate(EDGE_FACELETS):
        colors = tuple(stickers[index] for index in facelet_indices)
        for cubie, target in enumerate(EDGE_COLORS):
            if colors == target:
                edge_perm[position] = cubie
                edge_ori[position] = 0
                break
            if colors == target[::-1]:
                edge_perm[position] = cubie
                edge_ori[position] = 1
                break
        if edge_perm[position] == -1:
            raise ValueError(f"棱块颜色组合非法: {colors}")

    if sorted(corner_perm) != list(range(8)):
        raise ValueError("角块存在重复或缺失。")
    if sorted(edge_perm) != list(range(12)):
        raise ValueError("棱块存在重复或缺失。")

    return CubeState(tuple(corner_perm), tuple(corner_ori), tuple(edge_perm), tuple(edge_ori))
