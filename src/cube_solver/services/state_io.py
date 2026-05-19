from __future__ import annotations

from pathlib import Path

from ..core.domain import FaceletState
from ..core.facelets import facelets_to_string, string_to_facelets


class StateIOError(ValueError):
    pass


def load_facelets_from_file(path: str | Path) -> FaceletState:
    file_path = Path(path)
    try:
        text = file_path.read_text(encoding="utf-8")
    except FileNotFoundError as exc:
        raise StateIOError(f"状态文件不存在: {file_path}") from exc
    except IsADirectoryError as exc:
        raise StateIOError(f"读取失败: {file_path} 不是一个文件。") from exc
    except UnicodeDecodeError as exc:
        raise StateIOError("状态文件不是有效的 UTF-8 编码，请转换为 UTF-8 后重试。") from exc
    except OSError as exc:
        raise StateIOError(f"读取状态文件失败: {exc.strerror or exc}") from exc

    try:
        return string_to_facelets(text)
    except ValueError as exc:
        raise StateIOError(f"状态文件内容无效: {exc}") from exc


def save_facelets_to_file(path: str | Path, facelets: FaceletState) -> None:
    file_path = Path(path)
    try:
        file_path.write_text(facelets_to_string(facelets), encoding="utf-8")
    except IsADirectoryError as exc:
        raise StateIOError(f"导出失败: {file_path} 不是一个文件。") from exc
    except OSError as exc:
        raise StateIOError(f"写入状态文件失败: {exc.strerror or exc}") from exc


def save_text_to_file(path: str | Path, content: str) -> None:
    file_path = Path(path)
    try:
        file_path.write_text(content, encoding="utf-8")
    except IsADirectoryError as exc:
        raise StateIOError(f"导出失败: {file_path} 不是一个文件。") from exc
    except OSError as exc:
        raise StateIOError(f"写入文本文件失败: {exc.strerror or exc}") from exc
