from __future__ import annotations

from .cube import permutation_parity
from .domain import FACE_DISPLAY, FACE_ORDER, FaceletState, ValidationResult
from .facelets import CORNER_FACELETS, EDGE_FACELETS, facelets_to_cube_state


FIXED_CENTERS = {
    4: "U",
    13: "R",
    22: "F",
    31: "D",
    40: "L",
    49: "B",
}


def _find_corner_highlight(facelets: FaceletState) -> tuple[int, ...]:
    for facelet_group in CORNER_FACELETS:
        colors = tuple(facelets.stickers[index] for index in facelet_group)
        if len(set(colors)) < 3 or sum(color in ("U", "D") for color in colors) != 1:
            return tuple(facelet_group)
    return tuple(CORNER_FACELETS[0])


def _find_edge_highlight(facelets: FaceletState) -> tuple[int, ...]:
    for facelet_group in EDGE_FACELETS:
        colors = tuple(facelets.stickers[index] for index in facelet_group)
        if len(set(colors)) < 2:
            return tuple(facelet_group)
    return tuple(EDGE_FACELETS[0])


def _piece_faces(indices: tuple[int, ...]) -> tuple[str, ...]:
    return tuple(FACE_ORDER[index // 9] for index in indices)


def _piece_face_names(indices: tuple[int, ...]) -> str:
    return " / ".join(f"{face}面{FACE_DISPLAY[face]}" for face in _piece_faces(indices))


def _piece_label(indices: tuple[int, ...]) -> str:
    piece_type = "角块" if len(indices) == 3 else "棱块"
    return f"高亮{piece_type}（{_piece_face_names(indices)}）"


class CubeValidator:
    @staticmethod
    def validate(facelets: FaceletState) -> ValidationResult:
        counts = facelets.color_counts()
        for face in FACE_ORDER:
            if counts.get(face, 0) != 9:
                face_indices = tuple(index for index, sticker in enumerate(facelets.stickers) if sticker == face)
                return ValidationResult(
                    False,
                    f"{face} 面颜色数量必须正好为 9。",
                    error_code="color-count",
                    suggested_fix=f"请检查 {face} 面{FACE_DISPLAY[face]}的录入数量，当前不是 9 块。",
                    highlight_indices=face_indices,
                )

        for index, face in FIXED_CENTERS.items():
            if facelets.stickers[index] != face:
                return ValidationResult(
                    False,
                    "中心块颜色不能修改。",
                    error_code="center-changed",
                    suggested_fix="请把六个中心块恢复为标准配色：U白 R红 F绿 D黄 L橙 B蓝。",
                    highlight_indices=(index,),
                )

        try:
            cube_state = facelets_to_cube_state(facelets)
        except ValueError as exc:
            message = str(exc)
            if "角块" in message:
                highlight = _find_corner_highlight(facelets)
            elif "棱块" in message:
                highlight = _find_edge_highlight(facelets)
            else:
                highlight = ()
            if "颜色组合非法" in message and highlight:
                suggestion = f"{_piece_label(highlight)}的颜色组合不属于真实魔方，优先检查是否把不属于同一块的颜色填到了一起。"
            elif "重复或缺失" in message and highlight:
                suggestion = f"{_piece_label(highlight)}可能录到了错误位置，建议按真实魔方位置重新核对。"
            else:
                suggestion = "请检查高亮块的颜色组合，确认它是否属于真实魔方上的同一块。"
            return ValidationResult(
                False,
                message,
                error_code="piece-combination",
                suggested_fix=suggestion,
                highlight_indices=highlight,
            )

        if sum(cube_state.corner_ori) % 3 != 0:
            twisted = next((index for index, value in enumerate(cube_state.corner_ori) if value != 0), None)
            highlight = tuple(CORNER_FACELETS[twisted]) if twisted is not None else tuple(CORNER_FACELETS[0])
            return ValidationResult(
                False,
                "检测到角块朝向非法，常见原因是某个角块三色顺序录反。",
                error_code="corner-twist",
                suggested_fix=f"{_piece_label(highlight)}更像是颜色顺序录反，请确认 U/D 颜色是否落在正确的面上。",
                highlight_indices=highlight,
            )

        if sum(cube_state.edge_ori) % 2 != 0:
            flipped = next((index for index, value in enumerate(cube_state.edge_ori) if value != 0), None)
            highlight = tuple(EDGE_FACELETS[flipped]) if flipped is not None else tuple(EDGE_FACELETS[0])
            return ValidationResult(
                False,
                "检测到棱块翻转非法，常见原因是某条棱块双色顺序录反。",
                error_code="edge-flip",
                suggested_fix=f"{_piece_label(highlight)}更像是颜色顺序录反，请确认两种颜色是否放在正确的两个面上。",
                highlight_indices=highlight,
            )

        if permutation_parity(cube_state.corner_perm) != permutation_parity(cube_state.edge_perm):
            highlight = tuple(CORNER_FACELETS[0] + EDGE_FACELETS[0])
            return ValidationResult(
                False,
                "检测到置换奇偶性不匹配，常见原因是两块整体位置被互换。",
                error_code="parity",
                suggested_fix="这更像是块位置录错而不是颜色顺序录反，请优先复核最近录入的角块和棱块位置。",
                highlight_indices=highlight,
            )

        return ValidationResult(True, "状态合法，可以求解。", cube_state)
