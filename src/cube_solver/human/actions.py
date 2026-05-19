from __future__ import annotations

import re

from ..core.playback import is_playback_notation_supported


MOVE_TOKEN_PATTERN = re.compile(r"(?<![A-Za-z])([URFDLBMESxyzurfdlb](?:2'?|'?)?)(?![A-Za-z])")


def normalize_move_notation(token: str) -> str:
    token = token.strip()
    if not token:
        raise ValueError("empty move token")
    base = token[0]
    suffix = token[1:]
    if "2" in suffix:
        return f"{base}2"
    if "'" in suffix:
        return f"{base}'"
    return base


def extract_move_notations(text: str) -> tuple[str, ...]:
    return tuple(normalize_move_notation(token) for token in MOVE_TOKEN_PATTERN.findall(text))


def normalize_algorithm_text(text: str) -> str:
    notations = extract_move_notations(text)
    if not notations:
        return text.strip()
    return " ".join(notations)


def convert_tokens_to_playback_moves(notations: tuple[str, ...] | tuple) -> tuple[tuple[str, ...], tuple[str, ...]]:
    playback_notations: list[str] = []
    unsupported: list[str] = []
    seen_unsupported: set[str] = set()

    for token in notations:
        notation = token.notation if hasattr(token, "notation") else str(token)
        if is_playback_notation_supported(notation):
            playback_notations.append(notation)
            continue
        if notation not in seen_unsupported:
            unsupported.append(notation)
            seen_unsupported.add(notation)
    return tuple(playback_notations), tuple(unsupported)


def convert_notations_to_playback_moves(notations: tuple[str, ...]) -> tuple[tuple[str, ...], tuple[str, ...]]:
    playback_notations: list[str] = []
    unsupported: list[str] = []
    seen_unsupported: set[str] = set()

    for notation in notations:
        if is_playback_notation_supported(notation):
            playback_notations.append(notation)
            continue
        if notation not in seen_unsupported:
            unsupported.append(notation)
            seen_unsupported.add(notation)
    return tuple(playback_notations), tuple(unsupported)
