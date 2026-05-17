from __future__ import annotations

from pathlib import Path

from ..domain import FaceletState
from ..facelets import facelets_to_string, string_to_facelets


def load_facelets_from_file(path: str | Path) -> FaceletState:
    file_path = Path(path)
    return string_to_facelets(file_path.read_text(encoding="utf-8"))


def save_facelets_to_file(path: str | Path, facelets: FaceletState) -> None:
    file_path = Path(path)
    file_path.write_text(facelets_to_string(facelets), encoding="utf-8")


def save_text_to_file(path: str | Path, content: str) -> None:
    file_path = Path(path)
    file_path.write_text(content, encoding="utf-8")
