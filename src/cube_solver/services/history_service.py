from __future__ import annotations

from dataclasses import dataclass

from ..core.domain import FaceletState


@dataclass(frozen=True)
class HistoryViewItem:
    text: str
    history_index: int
    is_current: bool


def initialize_state_history(facelets: FaceletState) -> tuple[list, int]:
    from ..app import StateHistoryEntry

    return [StateHistoryEntry(facelets, "初始已解")], 0


def record_state_history(entries: list, history_index: int, facelets: FaceletState, label: str, max_items: int) -> tuple[list, int, bool]:
    if 0 <= history_index < len(entries):
        current = entries[history_index]
        if current.facelets == facelets:
            return entries, history_index, False
    next_entries = entries[: history_index + 1]
    from ..app import StateHistoryEntry

    next_entries.append(StateHistoryEntry(facelets, label))
    if len(next_entries) > max_items:
        overflow = len(next_entries) - max_items
        next_entries = next_entries[overflow:]
    next_index = len(next_entries) - 1
    return next_entries, next_index, True


def build_state_history_view(entries: list, history_index: int) -> list[HistoryViewItem]:
    items: list[HistoryViewItem] = []
    for display_row, item_index in enumerate(range(len(entries) - 1, -1, -1)):
        entry = entries[item_index]
        is_current = item_index == history_index
        prefix = "当前 · " if is_current else ""
        items.append(HistoryViewItem(f"{prefix}{entry.label}", item_index, is_current))
    return items


def can_undo(history_index: int) -> bool:
    return history_index > 0


def can_redo(entries: list, history_index: int) -> bool:
    return 0 <= history_index < len(entries) - 1
