from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SolveHistoryViewItem:
    text: str
    history_index: int


def build_solve_history_view(entries: list) -> list[SolveHistoryViewItem]:
    items: list[SolveHistoryViewItem] = []
    for display_row, history_index in enumerate(range(len(entries) - 1, -1, -1), start=1):
        entry = entries[history_index]
        mode_label = "人类" if str(entry.solver_mode) == "human" else "机器"
        quality_text = ""
        if entry.quality is not None:
            quality_text = f" / HTM {entry.quality.htm}"
        items.append(
            SolveHistoryViewItem(
                text=f"{display_row}. {mode_label} / {entry.move_count} 步 / {entry.elapsed:.3f}s{quality_text}",
                history_index=history_index,
            )
        )
    return items


def has_selected_solve_history(current_item) -> bool:
    return current_item is not None
