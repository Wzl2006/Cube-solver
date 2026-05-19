from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from functools import lru_cache

from ..core.cube import BL, BR, DBL, DFR, DLF, DRB, FL, FR
from ..core.domain import CubeState, Move
from ..core.playback import apply_playback_step, build_playback_steps
from .f2l_reference_port import solve_f2l_reference_partial


TOP_CORNER_POSITIONS = (0, 1, 2, 3)
BOTTOM_CORNER_POSITIONS = (4, 5, 6, 7)
TOP_EDGE_POSITIONS = (0, 1, 2, 3)
BOTTOM_EDGE_POSITIONS = (4, 5, 6, 7)
MIDDLE_EDGE_POSITIONS = (8, 9, 10, 11)
F2L_SLOT_ORDER = ("FR", "FL", "BL", "BR")
U_SETUP_SEQUENCES: tuple[tuple[str, ...], ...] = (
    (),
    ("U",),
    ("U2",),
    ("U'",),
)
RESTRICTED_SEARCH_MOVES: tuple[str, ...] = (
    "U",
    "U2",
    "U'",
    "d",
    "d2",
    "d'",
    "R",
    "R2",
    "R'",
    "L",
    "L2",
    "L'",
    "F",
    "F2",
    "F'",
    "B",
    "B2",
    "B'",
)
MOVE_FACE = {move.notation: move.face.value for move in Move}
MOVE_FACE.update({"d": "D", "d2": "D", "d'": "D"})

PAIR_STATUS_ORDER = {
    "inserted-wrong": 0,
    "both-on-top": 1,
    "one-on-top": 2,
    "buried": 3,
    "solved": 4,
    "unclassified": 5,
}

PAIR_STATUS_ZH = {
    "solved": "已完成",
    "inserted-wrong": "已插入但位置不对",
    "both-on-top": "角棱都在顶层",
    "one-on-top": "只有一块在顶层",
    "buried": "被埋在中下层",
    "unclassified": "待判定",
}

PAIR_RECOMMENDATION_ZH = {
    "solved": "这一组已经完成，继续下一组。",
    "inserted-wrong": "先把这对角棱拆出，再重新配对并插入。",
    "both-on-top": "先把角块和棱块配对，再送入目标槽。",
    "one-on-top": "先把散开的那一块提到顶层，再完成配对。",
    "buried": "先把这对中的任意一块解放到顶层，再继续处理。",
    "unclassified": "检查这组角棱是否被错插或翻转。",
}

PAIR_STATUS_CASE_FAMILIES = {
    "solved": "already-solved",
    "inserted-wrong": "pair-in-wrong-slot",
    "both-on-top": "paired-top-after",
    "one-on-top": "loose-corner-top-up",
    "buried": "corner-bottom-oriented",
    "unclassified": "corner-bottom-oriented",
}

REFERENCE_GUIDED_CASES: dict[str, tuple[str, ...]] = {
    "paired-top-misoriented-edge-after": ("case7",),
    "paired-top-misoriented-edge-before": ("case8",),
    "pair-in-wrong-slot-corner-anchored": ("case11",),
    "pair-in-wrong-slot-edge-anchored": ("case4", "case10"),
}


@dataclass(frozen=True)
class F2LSlotSpec:
    slot_key: str
    corner: int
    edge: int
    corner_position: int
    edge_position: int


@dataclass(frozen=True)
class F2LPairState:
    slot_key: str
    corner: int
    edge: int
    corner_position: int
    corner_orientation: int
    edge_position: int
    edge_orientation: int
    corner_location: str
    edge_location: str
    slot_corner_piece: int
    slot_edge_piece: int
    is_solved: bool
    is_inserted_wrong: bool
    status: str
    status_zh: str
    recommendation_zh: str


@dataclass(frozen=True)
class F2LAnalysis:
    pairs: tuple[F2LPairState, ...]
    solved_count: int
    case_id: str
    algorithm_text: str
    focus_slot_key: str = ""
    focus_status: str = ""
    summary_zh: str = ""
    strategy_zh: str = ""
    playback_notations: tuple[str, ...] = ()
    solves: bool = False


@dataclass(frozen=True)
class F2LCaseFamily:
    case_id: str
    strategy_zh: str
    result_type: str
    allow_auf: bool
    candidate_formulas: tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class F2LPairStep:
    slot_key: str
    case_id: str
    description_zh: str
    strategy_zh: str
    playback_notations: tuple[str, ...]
    start_step: int
    end_step: int
    solves_pair: bool


@dataclass(frozen=True)
class F2LAlgorithm:
    playback_notations: tuple[str, ...]
    algorithm_text: str
    strategy_zh: str
    pair_steps: tuple[F2LPairStep, ...]
    solves: bool
    case_id: str
    case_trace: tuple[str, ...]
    used_fallback: bool = False


@dataclass(frozen=True)
class F2LCandidateAction:
    slot_key: str
    case_id: str
    strategy_zh: str
    hint: str
    playback_notations: tuple[str, ...]
    score: tuple[int, int, int, int, int, int, int]
    source: str


@dataclass(frozen=True)
class _F2LReferenceFallback:
    playback_notations: tuple[str, ...]
    pair_steps: tuple[F2LPairStep, ...]
    case_trace: tuple[str, ...]


@dataclass(frozen=True)
class _F2LMacroAction:
    slot_key: str
    case_id: str
    strategy_zh: str
    hint: str
    playback_notations: tuple[str, ...]
    source: str
    score: tuple[int, int, int, int, int]
    result_state: CubeState


@dataclass(frozen=True)
class _F2LLateClosure:
    playback_notations: tuple[str, ...]
    pair_steps: tuple[F2LPairStep, ...]
    case_trace: tuple[str, ...]


F2L_SLOTS = (
    F2LSlotSpec("FR", DFR, FR, DFR, FR),
    F2LSlotSpec("FL", DLF, FL, DLF, FL),
    F2LSlotSpec("BL", DBL, BL, DBL, BL),
    F2LSlotSpec("BR", DRB, BR, DRB, BR),
)

SLOT_BY_CORNER_POSITION = {slot.corner_position: slot.slot_key for slot in F2L_SLOTS}
SLOT_BY_EDGE_POSITION = {slot.edge_position: slot.slot_key for slot in F2L_SLOTS}

CORNER_EXTRACTION_FORMULAS: dict[str, tuple[tuple[str, str], ...]] = {
    "FR": (
        ("R U R'", "从右前槽把底层角块提到顶层。"),
        ("R U' R'", "从右前槽反向提角，保留另一侧观察窗口。"),
    ),
    "FL": (
        ("L' U' L", "从左前槽把底层角块提到顶层。"),
        ("L' U L", "从左前槽反向提角，保留另一侧观察窗口。"),
    ),
    "BL": (
        ("L U L'", "从后左槽把底层角块提到顶层。"),
        ("L U' L'", "从后左槽反向提角，保留另一侧观察窗口。"),
    ),
    "BR": (
        ("R' U' R", "从后右槽把底层角块提到顶层。"),
        ("R' U R", "从后右槽反向提角，保留另一侧观察窗口。"),
    ),
}

EDGE_EXTRACTION_FORMULAS: dict[str, tuple[tuple[str, str], ...]] = {
    "FR": (
        ("R U' R'", "从右前中层释放目标棱块到顶层。"),
        ("F' U F", "从前侧释放右前棱块到顶层。"),
    ),
    "FL": (
        ("L' U L", "从左前中层释放目标棱块到顶层。"),
        ("F U' F'", "从前侧释放左前棱块到顶层。"),
    ),
    "BL": (
        ("L U' L'", "从后左中层释放目标棱块到顶层。"),
        ("B U' B'", "从后侧释放左后棱块到顶层。"),
    ),
    "BR": (
        ("R' U R", "从后右中层释放目标棱块到顶层。"),
        ("B' U B", "从后侧释放右后棱块到顶层。"),
    ),
}

F2L_INSERTION_ALGOS = {
    "FR": {
        "both-on-top": (
            ("R U R'", "右手三步插入。"),
            ("R U' R'", "右手反向三步插入。"),
            ("R U2 R'", "右手半圈调整后插入。"),
            ("U R U' R'", "右槽顶层配对后直插。"),
            ("U' F' U F", "改走前槽插入，减少对右槽干扰。"),
            ("F' U F", "前手三步插入。"),
            ("F' U' F", "前手反向三步插入。"),
            ("F' U2 F", "前手半圈调整后插入。"),
            ("R U R' U' R U R'", "先做完整配对，再顺势送入右前槽。"),
            ("F' U' F U R U' R'", "先从前面整理，再转入右槽。"),
        ),
        "one-on-top": (
            ("U R U' R'", "先把顶层块配到右前槽，再直插。"),
            ("R U R'", "先提角再观察是否能直接并对。"),
            ("R U' R'", "从另一侧提角并整理顶层。"),
            ("F' U F", "用前面触发把散块送到顶层。"),
            ("F' U' F", "用前面反向触发整理散块。"),
            ("R U2 R' U' R U R'", "先集中到顶层，再转成配对插入。"),
            ("F' U2 F U R U' R'", "从前槽解放后转入标准插入。"),
        ),
        "inserted-wrong": (
            ("R U R' U' R U R'", "先拆出，再重新配对。"),
            ("R U' R' U R U R'", "换一侧拆出，尽量少打乱顶层。"),
            ("F' U F U F' U' F", "从前面拆出并尝试重配。"),
            ("F' U' F U' F' U F", "从前面反向拆出并尝试重配。"),
            ("U R U' R' U R U' R'", "先对齐再拆出，适合顶层干扰较小的局面。"),
            ("U' R U R' U' R U R'", "反向对齐后再拆出，适合右槽错插。"),
            ("R U2 R' U' R U R'", "较强拆出，便于把角棱重新送回顶层。"),
            ("R U R' U2 R U' R'", "先抽出再抬棱，适合角棱同槽但朝向不顺。"),
            ("F' U2 F U R U' R'", "前槽强拆并转入右前标准插入。"),
            ("R U' R' U2 F' U F", "右槽先拆角，再改走前槽重建 pair。"),
        ),
        "buried": (
            ("R U R'", "先把埋住的角块提出来。"),
            ("R U' R'", "反向提块，便于下一步配对。"),
            ("U R U' R'", "先解放到顶层，再配对插入。"),
            ("F' U F", "从前面把埋住的块带上来。"),
            ("F' U' F", "从前面反向带块上来。"),
            ("R U2 R' U' R U R'", "直接拆到顶层并顺势进入标准配对。"),
            ("F' U F U R U' R'", "先从前侧解放，再转进目标槽。"),
        ),
    },
    "FL": {
        "both-on-top": (
            ("L' U' L", "左手三步插入。"),
            ("L' U L", "左手反向三步插入。"),
            ("L' U2 L", "左手半圈调整后插入。"),
            ("U' L' U L", "左槽顶层配对后直插。"),
            ("U F U' F'", "改走前槽插入，减少对左槽干扰。"),
            ("F U' F'", "前手三步插入。"),
            ("F U F'", "前手反向三步插入。"),
            ("F U2 F'", "前手半圈调整后插入。"),
            ("L' U' L U L' U' L", "先做完整配对，再顺势送入左前槽。"),
            ("F U F' U' L' U L", "先从前面整理，再转入左槽。"),
        ),
        "one-on-top": (
            ("U' L' U L", "先把顶层块配到左前槽，再直插。"),
            ("L' U' L", "先提角再观察是否能直接并对。"),
            ("L' U L", "从另一侧提角并整理顶层。"),
            ("F U' F'", "用前面触发把散块送到顶层。"),
            ("F U F'", "用前面反向触发整理散块。"),
            ("L' U2 L U L' U' L", "先集中到顶层，再转成配对插入。"),
            ("F U2 F' U' L' U L", "从前槽解放后转入标准插入。"),
        ),
        "inserted-wrong": (
            ("L' U' L U L' U' L", "先拆出，再重新配对。"),
            ("L' U L U' L' U' L", "换一侧拆出，尽量少打乱顶层。"),
            ("F U' F' U' F U F'", "从前面拆出并尝试重配。"),
            ("F U F' U F U' F'", "从前面反向拆出并尝试重配。"),
            ("U' L' U L U' L' U L", "先对齐再拆出，适合顶层干扰较小的局面。"),
            ("U L' U' L U L' U' L", "反向对齐后再拆出，适合左槽错插。"),
            ("L' U2 L U L' U' L", "较强拆出，便于把角棱重新送回顶层。"),
            ("L' U' L U2 L' U L", "先抽出再抬棱，适合角棱同槽但朝向不顺。"),
            ("F U2 F' U' L' U L", "前槽强拆并转入左前标准插入。"),
            ("L' U L U2 F U' F'", "左槽先拆角，再改走前槽重建 pair。"),
        ),
        "buried": (
            ("L' U' L", "先把埋住的角块提出来。"),
            ("L' U L", "反向提块，便于下一步配对。"),
            ("U' L' U L", "先解放到顶层，再配对插入。"),
            ("F U' F'", "从前面把埋住的块带上来。"),
            ("F U F'", "从前面反向带块上来。"),
            ("L' U2 L U L' U' L", "直接拆到顶层并顺势进入标准配对。"),
            ("F U' F' U' L' U L", "先从前侧解放，再转进目标槽。"),
        ),
    },
    "BL": {
        "both-on-top": (
            ("L' U' L", "左手三步插入到左侧槽位。"),
            ("L' U L", "左手反向三步插入到左侧槽位。"),
            ("B U B'", "后手三步插入。"),
            ("B U' B'", "后手反向三步插入。"),
            ("U L' U' L", "后左槽顶层配对后直插。"),
            ("U2 L' U' L", "先对到后左，再尝试直接插入。"),
            ("B U B' U' L' U L", "先配对再转入后左槽。"),
        ),
        "one-on-top": (
            ("U L' U' L", "先把顶层块送到后左槽，再插入。"),
            ("L' U' L", "先提角再整理到后左区域。"),
            ("L' U L", "反向提角并整理到后左区域。"),
            ("B U B'", "用后面触发把散块送到顶层。"),
            ("B U' B'", "用后面反向触发整理散块。"),
            ("U2 L' U' L U B U' B'", "先集中到顶层，再转成配对插入。"),
        ),
        "inserted-wrong": (
            ("L' U' L U L' U' L", "先拆出，再重新配对。"),
            ("L' U L U' L' U' L", "换一侧拆出，尽量少打乱顶层。"),
            ("B U B' U' B U B'", "从后面拆出并尝试重配。"),
            ("B U' B' U B U B'", "从后面反向拆出并尝试重配。"),
            ("U L' U' L U L' U' L", "先对齐再拆出，适合后左槽错插。"),
            ("U' L' U L U' L' U L", "反向对齐后再拆出，适合后左槽错插。"),
            ("B U B' U2 B U' B'", "先抽出再抬棱，适合后左槽角棱同槽错插。"),
            ("L' U2 L U B U' B'", "侧面强拆后转入后槽重配。"),
        ),
        "buried": (
            ("L' U' L", "先把埋住的角块提出来。"),
            ("L' U L", "反向提块，便于下一步配对。"),
            ("U L' U' L", "先解放到顶层，再配对插入。"),
            ("B U B'", "从后面把埋住的块带上来。"),
            ("B U' B'", "从后面反向带块上来。"),
            ("B U2 B' U L' U' L", "先拆到顶层，再转入后左标准对位。"),
        ),
    },
    "BR": {
        "both-on-top": (
            ("R U R'", "右手三步插入到右侧槽位。"),
            ("R U' R'", "右手反向三步插入到右侧槽位。"),
            ("B' U' B", "后手三步插入。"),
            ("B' U B", "后手反向三步插入。"),
            ("U' R U R'", "后右槽顶层配对后直插。"),
            ("U2 R U R'", "先对到后右，再尝试直接插入。"),
            ("B' U' B U R U' R'", "先配对再转入后右槽。"),
        ),
        "one-on-top": (
            ("U' R U R'", "先把顶层块送到后右槽，再插入。"),
            ("R U R'", "先提角再整理到后右区域。"),
            ("R U' R'", "反向提角并整理到后右区域。"),
            ("B' U' B", "用后面触发把散块送到顶层。"),
            ("B' U B", "用后面反向触发整理散块。"),
            ("U2 R U R' U' B' U B", "先集中到顶层，再转成配对插入。"),
        ),
        "inserted-wrong": (
            ("R U R' U' R U R'", "先拆出，再重新配对。"),
            ("R U' R' U R U R'", "换一侧拆出，尽量少打乱顶层。"),
            ("B' U' B U B' U' B", "从后面拆出并尝试重配。"),
            ("B' U B U' B' U' B", "从后面反向拆出并尝试重配。"),
            ("U' R U R' U' R U R'", "先对齐再拆出，适合后右槽错插。"),
            ("U R U' R' U R U' R'", "反向对齐后再拆出，适合后右槽错插。"),
            ("B' U' B U2 B' U B", "先抽出再抬棱，适合后右槽角棱同槽错插。"),
            ("R U2 R' U' B' U B", "侧面强拆后转入后槽重配。"),
        ),
        "buried": (
            ("R U R'", "先把埋住的角块提出来。"),
            ("R U' R'", "反向提块，便于下一步配对。"),
            ("U' R U R'", "先解放到顶层，再配对插入。"),
            ("B' U' B", "从后面把埋住的块带上来。"),
            ("B' U B", "从后面反向带块上来。"),
            ("B' U2 B U' R U R'", "先拆到顶层，再转入后右标准对位。"),
        ),
    },
}

CASE_FAMILIES: dict[str, F2LCaseFamily] = {
    "paired-top-after": F2LCaseFamily(
        case_id="paired-top-after",
        strategy_zh="顶层已形成顺向 pair，优先直接对齐并插入。",
        result_type="solve-pair",
        allow_auf=True,
        candidate_formulas=(),
    ),
    "paired-top-before": F2LCaseFamily(
        case_id="paired-top-before",
        strategy_zh="顶层已形成反向 pair，先用反手型插入。",
        result_type="solve-pair",
        allow_auf=True,
        candidate_formulas=(),
    ),
    "paired-top-misoriented-edge-after": F2LCaseFamily(
        case_id="paired-top-misoriented-edge-after",
        strategy_zh="顶层 pair 已成形但棱朝向不顺，先拆解到更稳定形态。",
        result_type="improve-pair",
        allow_auf=True,
        candidate_formulas=(),
    ),
    "paired-top-misoriented-edge-before": F2LCaseFamily(
        case_id="paired-top-misoriented-edge-before",
        strategy_zh="顶层反向 pair 且棱朝向不顺，先整理再进入标准插入。",
        result_type="improve-pair",
        allow_auf=True,
        candidate_formulas=(),
    ),
    "pair-in-wrong-slot": F2LCaseFamily(
        case_id="pair-in-wrong-slot",
        strategy_zh="目标 pair 被错插，先安全拆出，再重新配对。",
        result_type="extract-pair",
        allow_auf=True,
        candidate_formulas=(),
    ),
    "pair-in-wrong-slot-paired": F2LCaseFamily(
        case_id="pair-in-wrong-slot-paired",
        strategy_zh="角棱已经成对但插在错误槽，先整对抽出到顶层再按目标槽插入。",
        result_type="extract-pair",
        allow_auf=True,
        candidate_formulas=(),
    ),
    "pair-in-wrong-slot-corner-anchored": F2LCaseFamily(
        case_id="pair-in-wrong-slot-corner-anchored",
        strategy_zh="目标角块卡在底层槽位，先保 cross 把角块提到顶层，再重新找棱配对。",
        result_type="extract-pair",
        allow_auf=True,
        candidate_formulas=(),
    ),
    "pair-in-wrong-slot-edge-anchored": F2LCaseFamily(
        case_id="pair-in-wrong-slot-edge-anchored",
        strategy_zh="目标棱块卡在中层槽位，先用邻面触发把棱块释放到顶层。",
        result_type="extract-pair",
        allow_auf=True,
        candidate_formulas=(),
    ),
    "pair-in-wrong-slot-split": F2LCaseFamily(
        case_id="pair-in-wrong-slot-split",
        strategy_zh="角棱分散在底层和中层，先选择不破坏已完成槽的触发把其中一块解放。",
        result_type="extract-pair",
        allow_auf=True,
        candidate_formulas=(),
    ),
    "loose-corner-top-right": F2LCaseFamily(
        case_id="loose-corner-top-right",
        strategy_zh="顶层散角朝右，先把搭档棱送到容易配对的位置。",
        result_type="improve-pair",
        allow_auf=True,
        candidate_formulas=(),
    ),
    "loose-corner-top-left": F2LCaseFamily(
        case_id="loose-corner-top-left",
        strategy_zh="顶层散角朝左，优先转成可直接配对的顶层形态。",
        result_type="improve-pair",
        allow_auf=True,
        candidate_formulas=(),
    ),
    "loose-corner-top-up": F2LCaseFamily(
        case_id="loose-corner-top-up",
        strategy_zh="顶层散角朝上，先把角块翻成侧向后更好处理。",
        result_type="improve-pair",
        allow_auf=True,
        candidate_formulas=(),
    ),
    "corner-bottom-oriented": F2LCaseFamily(
        case_id="corner-bottom-oriented",
        strategy_zh="底层角块朝向正确但未配对，先把相关棱提到可观察位置。",
        result_type="improve-pair",
        allow_auf=True,
        candidate_formulas=(),
    ),
    "corner-bottom-twisted-left": F2LCaseFamily(
        case_id="corner-bottom-twisted-left",
        strategy_zh="底层角块左扭，优先拆到顶层再转成标准插入形态。",
        result_type="extract-pair",
        allow_auf=True,
        candidate_formulas=(),
    ),
    "corner-bottom-twisted-right": F2LCaseFamily(
        case_id="corner-bottom-twisted-right",
        strategy_zh="底层角块右扭，优先拆到顶层再转成标准插入形态。",
        result_type="extract-pair",
        allow_auf=True,
        candidate_formulas=(),
    ),
}


def _position_of(values: tuple[int, ...], target: int) -> int:
    return values.index(target)


def _corner_location(position: int) -> str:
    if position in TOP_CORNER_POSITIONS:
        return "top"
    if position in BOTTOM_CORNER_POSITIONS:
        return "bottom-slot"
    return "unknown"


def _edge_location(position: int) -> str:
    if position in TOP_EDGE_POSITIONS:
        return "top"
    if position in MIDDLE_EDGE_POSITIONS:
        return "middle-slot"
    if position in BOTTOM_EDGE_POSITIONS:
        return "bottom-cross"
    return "unknown"


def _pair_status(*, is_solved: bool, is_inserted_wrong: bool, corner_location: str, edge_location: str) -> str:
    if is_solved:
        return "solved"
    if is_inserted_wrong:
        return "inserted-wrong"
    if corner_location == "top" and edge_location == "top":
        return "both-on-top"
    if corner_location == "top" or edge_location == "top":
        return "one-on-top"
    if corner_location == "bottom-slot" or edge_location == "middle-slot":
        return "buried"
    return "unclassified"


def _status_priority(status: str) -> int:
    return PAIR_STATUS_ORDER.get(status, PAIR_STATUS_ORDER["unclassified"])


def _status_zh(status: str) -> str:
    return PAIR_STATUS_ZH.get(status, PAIR_STATUS_ZH["unclassified"])


def _recommendation_zh(status: str) -> str:
    return PAIR_RECOMMENDATION_ZH.get(status, PAIR_RECOMMENDATION_ZH["unclassified"])


def _build_pair_states(state: CubeState) -> tuple[F2LPairState, ...]:
    pair_states: list[F2LPairState] = []
    for slot in F2L_SLOTS:
        corner_position = _position_of(state.corner_perm, slot.corner)
        edge_position = _position_of(state.edge_perm, slot.edge)
        corner_orientation = state.corner_ori[corner_position]
        edge_orientation = state.edge_ori[edge_position]
        corner_location = _corner_location(corner_position)
        edge_location = _edge_location(edge_position)
        is_solved = (
            corner_position == slot.corner_position
            and corner_orientation == 0
            and edge_position == slot.edge_position
            and edge_orientation == 0
        )
        is_inserted_wrong = (
            not is_solved
            and (
                corner_position == slot.corner_position
                or edge_position == slot.edge_position
                or corner_location == "bottom-slot"
                or edge_location == "middle-slot"
            )
        )
        status = _pair_status(
            is_solved=is_solved,
            is_inserted_wrong=is_inserted_wrong,
            corner_location=corner_location,
            edge_location=edge_location,
        )
        pair_states.append(
            F2LPairState(
                slot_key=slot.slot_key,
                corner=slot.corner,
                edge=slot.edge,
                corner_position=corner_position,
                corner_orientation=corner_orientation,
                edge_position=edge_position,
                edge_orientation=edge_orientation,
                corner_location=corner_location,
                edge_location=edge_location,
                slot_corner_piece=state.corner_perm[slot.corner_position],
                slot_edge_piece=state.edge_perm[slot.edge_position],
                is_solved=is_solved,
                is_inserted_wrong=is_inserted_wrong,
                status=status,
                status_zh="已完成" if is_solved else _status_zh(status),
                recommendation_zh=_recommendation_zh(status),
            )
        )
    return tuple(pair_states)


def _focus_pair(pair_states: tuple[F2LPairState, ...]) -> F2LPairState:
    return next(
        (
            pair
            for pair in sorted(
                pair_states,
                key=lambda pair: (_status_priority(pair.status), F2L_SLOT_ORDER.index(pair.slot_key)),
            )
            if not pair.is_solved
        ),
        pair_states[0],
    )


def _apply_notations(state: CubeState, notations: tuple[str, ...]) -> CubeState:
    current = state
    for step in build_playback_steps(notations):
        current = apply_playback_step(current, step)
    return current


def _status_quality(status: str) -> int:
    quality = {
        "solved": 5,
        "both-on-top": 4,
        "one-on-top": 3,
        "buried": 2,
        "inserted-wrong": 1,
        "unclassified": 0,
    }
    return quality.get(status, 0)


def _pair_progress(before: F2LPairState, after: F2LPairState | None) -> int:
    if after is None:
        return 0
    return _status_quality(after.status) - _status_quality(before.status)


def _preserves_cross(state: CubeState) -> bool:
    return all(state.edge_perm[position] == position and state.edge_ori[position] == 0 for position in BOTTOM_EDGE_POSITIONS)


def _preserves_solved_pairs(
    current_pairs: tuple[F2LPairState, ...],
    next_pairs: tuple[F2LPairState, ...],
    focus_slot_key: str,
) -> bool:
    return all(
        not before.is_solved or before.slot_key == focus_slot_key or after.is_solved
        for before, after in zip(current_pairs, next_pairs)
    )


def _recovery_pair_count(current_pairs: tuple[F2LPairState, ...], next_pairs: tuple[F2LPairState, ...], focus_slot_key: str) -> int:
    return sum(
        1
        for before, after in zip(current_pairs, next_pairs)
        if before.slot_key != focus_slot_key and before.is_solved and not after.is_solved
    )


def _candidate_with_auf(formula: str, hint: str, allow_auf: bool) -> tuple[tuple[tuple[str, ...], str], ...]:
    base = tuple(token for token in formula.split() if token)
    setups = U_SETUP_SEQUENCES if allow_auf else ((),)
    candidates: list[tuple[tuple[str, ...], str]] = []
    seen: set[tuple[str, ...]] = set()
    for setup in setups:
        notations = (*setup, *base)
        if notations in seen:
            continue
        seen.add(notations)
        if setup:
            candidates.append((notations, f"先做 {' '.join(setup)} 对齐顶层，{hint}"))
        else:
            candidates.append((notations, hint))
    return tuple(candidates)


def _pair_signature(pair_state: F2LPairState) -> tuple[int, int, int, int, str]:
    return (
        pair_state.corner_position,
        pair_state.corner_orientation,
        pair_state.edge_position,
        pair_state.edge_orientation,
        pair_state.status,
    )


def _action_chain_limits(case_id: str) -> tuple[int, int]:
    if case_id in {
        "pair-in-wrong-slot-paired",
        "pair-in-wrong-slot-corner-anchored",
        "pair-in-wrong-slot-edge-anchored",
        "pair-in-wrong-slot-split",
        "paired-top-misoriented-edge-after",
        "paired-top-misoriented-edge-before",
        "corner-bottom-twisted-left",
        "corner-bottom-twisted-right",
        "loose-corner-top-right",
        "loose-corner-top-left",
        "loose-corner-top-up",
        "corner-bottom-oriented",
    }:
        return 6, 28
    return 3, 14


def _target_search_depth(case_id: str) -> int:
    if case_id in {
        "pair-in-wrong-slot-paired",
        "pair-in-wrong-slot-corner-anchored",
        "pair-in-wrong-slot-edge-anchored",
        "pair-in-wrong-slot-split",
        "paired-top-misoriented-edge-after",
        "paired-top-misoriented-edge-before",
        "loose-corner-top-right",
        "loose-corner-top-left",
        "loose-corner-top-up",
        "corner-bottom-twisted-left",
        "corner-bottom-twisted-right",
    }:
        return 8
    return 5


TOP_CORNER_TO_EDGES: dict[int, tuple[int, int]] = {
    0: (0, 1),
    1: (1, 2),
    2: (2, 3),
    3: (3, 0),
}


def _is_adjacent_top_pair(pair_state: F2LPairState) -> bool:
    adjacent_edges = TOP_CORNER_TO_EDGES.get(pair_state.corner_position)
    if adjacent_edges is None:
        return False
    return pair_state.edge_position in adjacent_edges


def _dynamic_case_variants(pair_state: F2LPairState) -> tuple[tuple[str, str], ...]:
    case_id = _classify_case_family(pair_state)
    variants: list[tuple[str, str]] = []

    if case_id in {
        "pair-in-wrong-slot-corner-anchored",
        "pair-in-wrong-slot-split",
        "corner-bottom-twisted-left",
        "corner-bottom-twisted-right",
        "corner-bottom-oriented",
    } and pair_state.corner_location == "bottom-slot":
        occupied_slot = SLOT_BY_CORNER_POSITION.get(pair_state.corner_position)
        if occupied_slot is not None:
            variants.extend(CORNER_EXTRACTION_FORMULAS.get(occupied_slot, ()))

    if case_id in {
        "pair-in-wrong-slot-edge-anchored",
        "pair-in-wrong-slot-split",
        "corner-bottom-oriented",
    } and pair_state.edge_location == "middle-slot":
        occupied_slot = SLOT_BY_EDGE_POSITION.get(pair_state.edge_position)
        if occupied_slot is not None:
            variants.extend(EDGE_EXTRACTION_FORMULAS.get(occupied_slot, ()))

    if case_id.startswith("paired-top-misoriented-edge"):
        if pair_state.slot_key in {"FR", "BR"}:
            variants.extend(
                (
                    ("R U' R'", "先把错朝向顶层 pair 拆成更稳定的右手形。"),
                    ("F' U F", "先用前手触发翻出更容易复位的棱朝向。"),
                )
            )
        else:
            variants.extend(
                (
                    ("L' U L", "先把错朝向顶层 pair 拆成更稳定的左手形。"),
                    ("F U' F'", "先用前手触发翻出更容易复位的棱朝向。"),
                )
            )

    if case_id == "loose-corner-top-right":
        if pair_state.slot_key == "FR":
            variants.extend((("R U R' U2 F' U' F", "先把散角带出，再让目标棱进入配对窗口。"),))
        elif pair_state.slot_key == "FL":
            variants.extend((("L' U' L U2 F U F'", "先把散角带出，再让目标棱进入配对窗口。"),))
        elif pair_state.slot_key == "BL":
            variants.extend((("B U B' U2 L' U' L", "先把散角带出，再让目标棱进入配对窗口。"),))
        elif pair_state.slot_key == "BR":
            variants.extend((("R U R' U2 B' U' B", "先把散角带出，再让目标棱进入配对窗口。"),))

    deduped: list[tuple[str, str]] = []
    seen: set[str] = set()
    for formula, hint in variants:
        if formula in seen:
            continue
        seen.add(formula)
        deduped.append((formula, hint))
    return tuple(deduped)


def _classify_case_family(pair_state: F2LPairState) -> str:
    if pair_state.is_solved:
        return "already-solved"
    if pair_state.corner_position == pair_state.corner and pair_state.corner_orientation == 1:
        return "corner-bottom-twisted-right"
    if pair_state.corner_position == pair_state.corner and pair_state.corner_orientation == 2:
        return "corner-bottom-twisted-left"
    if pair_state.status == "inserted-wrong":
        corner_slot = SLOT_BY_CORNER_POSITION.get(pair_state.corner_position)
        edge_slot = SLOT_BY_EDGE_POSITION.get(pair_state.edge_position)
        if (
            corner_slot is not None
            and corner_slot == edge_slot
            and corner_slot != pair_state.slot_key
            and pair_state.corner_orientation == 0
            and pair_state.edge_orientation == 0
        ):
            return "pair-in-wrong-slot-paired"
        if pair_state.corner_position == pair_state.corner:
            return "pair-in-wrong-slot-corner-anchored"
        if pair_state.edge_position == pair_state.edge:
            return "pair-in-wrong-slot-edge-anchored"
        return "pair-in-wrong-slot-split"
    if pair_state.status == "both-on-top":
        if not _is_adjacent_top_pair(pair_state):
            if pair_state.corner_orientation == 1:
                return "loose-corner-top-right"
            if pair_state.corner_orientation == 2:
                return "loose-corner-top-left"
            return "loose-corner-top-up"
        if pair_state.edge_orientation == 0:
            return "paired-top-after" if pair_state.corner_orientation in (1, 2) else "paired-top-before"
        return "paired-top-misoriented-edge-after" if pair_state.corner_orientation in (1, 2) else "paired-top-misoriented-edge-before"
    if pair_state.status == "one-on-top":
        if pair_state.corner_location == "top":
            if pair_state.corner_orientation == 1:
                return "loose-corner-top-right"
            if pair_state.corner_orientation == 2:
                return "loose-corner-top-left"
            return "loose-corner-top-up"
        return "loose-corner-top-up"
    if pair_state.status in {"buried", "unclassified"}:
        if pair_state.corner_location == "bottom-slot":
            if pair_state.corner_orientation == 1:
                return "corner-bottom-twisted-right"
            if pair_state.corner_orientation == 2:
                return "corner-bottom-twisted-left"
            return "corner-bottom-oriented"
        return "corner-bottom-oriented"
    return PAIR_STATUS_CASE_FAMILIES.get(pair_state.status, "corner-bottom-oriented")


def _family_strategy(case_id: str, fallback_recommendation: str) -> str:
    family = CASE_FAMILIES.get(case_id)
    if family is not None and family.strategy_zh:
        return family.strategy_zh
    return fallback_recommendation


def _build_case_family_table() -> dict[tuple[str, str], F2LCaseFamily]:
    families: dict[tuple[str, str], F2LCaseFamily] = {}
    for slot_key, cases in F2L_INSERTION_ALGOS.items():
        for status, formulas in cases.items():
            case_id = PAIR_STATUS_CASE_FAMILIES[status]
            definition = CASE_FAMILIES[case_id]
            families[(slot_key, case_id)] = F2LCaseFamily(
                case_id=case_id,
                strategy_zh=definition.strategy_zh,
                result_type=definition.result_type,
                allow_auf=definition.allow_auf,
                candidate_formulas=formulas,
            )
    for slot_key in F2L_SLOT_ORDER:
        for case_id in (
            "paired-top-before",
            "paired-top-misoriented-edge-after",
            "paired-top-misoriented-edge-before",
            "pair-in-wrong-slot-paired",
            "pair-in-wrong-slot-corner-anchored",
            "pair-in-wrong-slot-edge-anchored",
            "pair-in-wrong-slot-split",
            "loose-corner-top-right",
            "loose-corner-top-left",
            "corner-bottom-twisted-left",
            "corner-bottom-twisted-right",
        ):
            if (slot_key, case_id) in families:
                continue
            source_key = PAIR_STATUS_CASE_FAMILIES["both-on-top"] if "paired-top" in case_id else PAIR_STATUS_CASE_FAMILIES["one-on-top"]
            if "corner-bottom" in case_id:
                source_key = PAIR_STATUS_CASE_FAMILIES["buried"]
            if "pair-in-wrong-slot" in case_id:
                source_key = PAIR_STATUS_CASE_FAMILIES["inserted-wrong"]
            source_family = families[(slot_key, source_key)]
            families[(slot_key, case_id)] = F2LCaseFamily(
                case_id=case_id,
                strategy_zh=CASE_FAMILIES[case_id].strategy_zh,
                result_type=CASE_FAMILIES[case_id].result_type,
                allow_auf=True,
                candidate_formulas=source_family.candidate_formulas,
            )
    return families


F2L_CASE_TABLE = _build_case_family_table()


def _extra_formula_variants(slot_key: str, case_id: str) -> tuple[tuple[str, str], ...]:
    if slot_key == "FR" and case_id == "pair-in-wrong-slot-paired":
        return (
            ("R U R'", "右前槽整对抽出到顶层。"),
            ("F' U' F", "从前侧把错槽 pair 抽出。"),
            ("R U R' U' R U R'", "抽出后顺势重建为可插入 pair。"),
            ("F' U F U R U' R'", "前侧抽出后转入目标右槽。"),
        )
    if slot_key == "FL" and case_id == "pair-in-wrong-slot-paired":
        return (
            ("L' U' L", "左前槽整对抽出到顶层。"),
            ("F U F'", "从前侧把错槽 pair 抽出。"),
            ("L' U' L U L' U' L", "抽出后顺势重建为可插入 pair。"),
            ("F U' F' U' L' U L", "前侧抽出后转入目标左槽。"),
        )
    if slot_key == "BL" and case_id == "pair-in-wrong-slot-paired":
        return (
            ("B U B'", "后左槽整对抽出到顶层。"),
            ("L' U' L", "从左侧把错槽 pair 抽出。"),
            ("B U B' U' B U B'", "抽出后顺势重建为后槽 pair。"),
            ("L' U L U B U' B'", "侧面抽出后转入后左槽。"),
        )
    if slot_key == "BR" and case_id == "pair-in-wrong-slot-paired":
        return (
            ("B' U' B", "后右槽整对抽出到顶层。"),
            ("R U R'", "从右侧把错槽 pair 抽出。"),
            ("B' U' B U B' U' B", "抽出后顺势重建为后槽 pair。"),
            ("R U' R' U' B' U B", "侧面抽出后转入后右槽。"),
        )
    if slot_key == "FR" and case_id == "pair-in-wrong-slot-corner-anchored":
        return (
            ("R U R'", "先把右前底角提到顶层。"),
            ("R U' R'", "反向提角，避开已完成 pair。"),
            ("F' U F", "从前面提角并保留顶层调整空间。"),
            ("R U2 R' U' R U R'", "提角后继续整理为右槽插入形态。"),
            ("U' R U R' U' R y D B U B' D' R' F R", "参考式提角收束：先提角，再连续转入稳定回收链。"),
            ("F' U2 F U R U' R' U R U' R'", "先以前槽提角，再连续压回右槽闭环窗口。"),
        )
    if slot_key == "FL" and case_id == "pair-in-wrong-slot-corner-anchored":
        return (
            ("L' U' L", "先把左前底角提到顶层。"),
            ("L' U L", "反向提角，避开已完成 pair。"),
            ("F U' F'", "从前面提角并保留顶层调整空间。"),
            ("L' U2 L U L' U' L", "提角后继续整理为左槽插入形态。"),
            ("U L' U' L U L' y' D' F' U' F D L B' L'", "参考式提角收束：先提角，再连续转入稳定回收链。"),
            ("F U2 F' U' L' U L U' L' U L", "先以前槽提角，再连续压回左槽闭环窗口。"),
        )
    if slot_key == "BL" and case_id == "pair-in-wrong-slot-corner-anchored":
        return (
            ("L' U' L", "先把后左底角提到顶层。"),
            ("B U B'", "从后面提角并保留顶层调整空间。"),
            ("B U2 B' U L' U' L", "提角后继续整理为后左插入形态。"),
            ("B U2 B' U L' U' L U L' U' L", "先提角，再连续拉回后左可插形态。"),
        )
    if slot_key == "BR" and case_id == "pair-in-wrong-slot-corner-anchored":
        return (
            ("R U R'", "先把后右底角提到顶层。"),
            ("B' U' B", "从后面提角并保留顶层调整空间。"),
            ("B' U2 B U' R U R'", "提角后继续整理为后右插入形态。"),
            ("B' U2 B U' R U R' U' R U R'", "先提角，再连续拉回后右可插形态。"),
        )
    if slot_key == "FR" and case_id == "pair-in-wrong-slot-edge-anchored":
        return (
            ("R U' R'", "先把右前中层棱释放到顶层。"),
            ("F' U F", "从前侧释放棱块。"),
            ("R U' R' U F' U' F", "释放棱后立即转入配对窗口。"),
            ("B U B' U' R B' R' B y2", "参考式释放棱收束：先抽棱，再直接切进后槽闭环。"),
            ("R U' R' U R U' R' U F' U' F", "先抽棱，再连续把局面压回右槽插入窗口。"),
        )
    if slot_key == "FL" and case_id == "pair-in-wrong-slot-edge-anchored":
        return (
            ("L' U L", "先把左前中层棱释放到顶层。"),
            ("F U' F'", "从前侧释放棱块。"),
            ("L' U L U' F U F'", "释放棱后立即转入配对窗口。"),
            ("F U' F' U' L' U L U F U' F'", "先抽棱，再连续把局面压回左槽插入窗口。"),
        )
    if slot_key == "BL" and case_id == "pair-in-wrong-slot-edge-anchored":
        return (
            ("L' U L", "先把后左中层棱释放到顶层。"),
            ("B U' B'", "从后侧释放棱块。"),
            ("B U' B' U L' U' L", "释放棱后立即转入配对窗口。"),
            ("B U' B' U B U' B' U L' U' L", "先抽棱，再连续把局面压回后左插入窗口。"),
        )
    if slot_key == "BR" and case_id == "pair-in-wrong-slot-edge-anchored":
        return (
            ("R U' R'", "先把后右中层棱释放到顶层。"),
            ("B' U B", "从后侧释放棱块。"),
            ("B' U B U' R U R'", "释放棱后立即转入配对窗口。"),
            ("B' U B U' B' U B U' R U R'", "先抽棱，再连续把局面压回后右插入窗口。"),
        )
    if case_id == "pair-in-wrong-slot-split":
        return (
            *_extra_formula_variants(slot_key, "pair-in-wrong-slot-corner-anchored"),
            *_extra_formula_variants(slot_key, "pair-in-wrong-slot-edge-anchored"),
            *_loose_corner_helpers(slot_key, "loose-corner-top-right"),
            *_loose_corner_helpers(slot_key, "loose-corner-top-left"),
            *_loose_corner_helpers(slot_key, "loose-corner-top-up"),
            ("R U R' U' R U R'", "先抽角再抬棱，把分散 pair 拉回顶层可配对形。"),
            ("R U' R' U R U R'", "换另一侧抽角，再把棱带回顶层观察窗口。"),
            ("F' U F U R U' R'", "先从前侧释放，再回右槽收成标准插入准备。"),
            ("F' U' F U' R U R'", "前槽反向释放后，让角棱重新汇合到顶层。"),
            ("L' U' L U L' U' L", "左手触发先拆再抬，适合左侧分散局面。"),
            ("L' U L U' L' U' L", "左手反向拆出，把分散块换回顶层。"),
            ("B U B' U' B U B'", "后槽触发先拆再抬，适合后侧分散局面。"),
            ("B' U' B U B' U' B", "后槽反向拆出，把分散块带回顶层。"),
            ("R U2 R' U' F' U F", "先抬角再改走前槽，让局面更接近 case5/6。"),
            ("L' U2 L U F U' F'", "先抬角再改走前槽，让局面更接近对称闭环。"),
            ("B U2 B' U L' U' L", "后槽抬角后转入左手标准 pair 路线。"),
            ("B' U2 B U' R U R'", "后槽抬角后转入右手标准 pair 路线。"),
            ("U2 R U R'", "先换到更适合拆角的一侧，再把角块带到顶层。"),
            ("U2 F' U F", "先换到更适合拆棱的一侧，再把棱块带到顶层。"),
            ("U R U' R'", "先做轻量换位，再尝试拆出当前分散块。"),
            ("U' R U R'", "反向轻量换位，再尝试拆出当前分散块。"),
            ("U2", "先顶层换位，再选择更安全的拆出路径。"),
            ("U", "先顶层微调，再选择更安全的拆出路径。"),
            ("U'", "先顶层反向微调，再选择更安全的拆出路径。"),
        )
    if slot_key == "FR" and case_id == "paired-top-misoriented-edge-after":
        return (
            ("R U' R' U F' U' F", "先拆散错朝向 pair，再从前侧重建。"),
            ("F' U F U' R U R'", "先把棱翻回易插入方向，再转入右槽。"),
            ("R U2 R' U F' U' F", "顶层对齐后把错朝向 pair 拉回标准形态。"),
            ("U F U R' U' R d' L' U2 L U' L F' L' F", "参考式错朝向收束：先改顶层 pair 方向，再接本地闭环。"),
        )
    if slot_key == "FL" and case_id == "paired-top-misoriented-edge-after":
        return (
            ("L' U L U' F U F'", "先拆散错朝向 pair，再从前侧重建。"),
            ("F U' F' U L' U' L", "先把棱翻回易插入方向，再转入左槽。"),
            ("L' U2 L U' F U F'", "顶层对齐后把错朝向 pair 拉回标准形态。"),
            ("U' F' U' L U L' d R U2 R' U R' F R F'", "参考式错朝向收束镜像：先改顶层 pair 方向，再接本地闭环。"),
        )
    if slot_key == "BL" and case_id == "paired-top-misoriented-edge-after":
        return (
            ("B U' B' U L' U' L", "后左错朝向 pair 先拆散，再转入左手插入。"),
            ("L' U L U' B U B'", "先改正后左棱朝向，再从后槽送入。"),
            ("F' y' U' L' U' L y' U' F' U F U F' L F", "参考式后槽错朝向收束：翻棱后接标准插入。"),
        )
    if slot_key == "BR" and case_id == "paired-top-misoriented-edge-after":
        return (
            ("B' U B U' R U R'", "后右错朝向 pair 先拆散，再转入右手插入。"),
            ("R U' R' U B' U' B", "先改正后右棱朝向，再从后槽送入。"),
            ("U F U R' U' R d' L' U2 L U' L F' L' F", "参考式后槽错朝向收束：翻棱后接标准插入。"),
        )
    if slot_key == "FR" and case_id == "paired-top-misoriented-edge-before":
        return (
            ("R' U2 R2 U R2 U R", "反向错朝向 pair 直接转成右槽可插形态。"),
            ("R' U R U2 F' U' F", "先从右侧拆散，再从前侧复位棱朝向。"),
            ("F' U2 F U R U' R'", "先以前槽翻棱，再回右槽闭环。"),
            ("U F U F' U2 F R' F' R", "参考式反向错朝向收束：先转成标准闭环形态。"),
        )
    if slot_key == "FL" and case_id == "paired-top-misoriented-edge-before":
        return (
            ("L U2 L2 U' L2 U' L'", "反向错朝向 pair 直接转成左槽可插形态。"),
            ("L U' L' U2 F U F'", "先从左侧拆散，再从前侧复位棱朝向。"),
            ("F U2 F' U' L' U L", "先以前槽翻棱，再回左槽闭环。"),
            ("U' F' U' F U2 F' L F L'", "参考式反向错朝向镜像收束：先转成标准闭环形态。"),
        )
    if slot_key == "BL" and case_id == "paired-top-misoriented-edge-before":
        return (
            ("B' U2 B2 U B2 U B", "后左反向错朝向 pair 直接转成后槽可插形态。"),
            ("B' U B U2 L' U' L", "先从后侧拆散，再从左侧修正棱朝向。"),
            ("L' U' L U' R' U R B U2 B'", "参考式后槽反向错朝向收束：镜像整理后送入后槽。"),
        )
    if slot_key == "BR" and case_id == "paired-top-misoriented-edge-before":
        return (
            ("B U2 B2 U' B2 U' B'", "后右反向错朝向 pair 直接转成后槽可插形态。"),
            ("B U' B' U2 R U R'", "先从后侧拆散，再从右侧修正棱朝向。"),
            ("U F U F' U2 F R' F' R", "参考式后槽反向错朝向收束：先转成标准闭环形态。"),
        )
    if slot_key == "FR" and case_id == "corner-bottom-twisted-right":
        return (
            ("R U2 R' U2", "右扭底角先拉到顶层待配对位。"),
            ("R U R' U' R U R'", "右扭底角先拆再顺势重建 pair。"),
            ("F' U' F U R U' R'", "先从前侧提角，再回右槽完成配对。"),
        )
    if slot_key == "FL" and case_id == "corner-bottom-twisted-right":
        return (
            ("F' U2 F U'", "右扭底角先拉到顶层待配对位。"),
            ("L' U' L U L' U' L", "左前槽右扭底角先拆再顺势重建 pair。"),
            ("F U' F' U' L' U L", "先从前侧提角，再回左槽完成配对。"),
        )
    if slot_key == "BL" and case_id == "corner-bottom-twisted-right":
        return (
            ("B U2 B' U'", "后左右扭底角先拉到顶层待配对位。"),
            ("B U B' U' B U B'", "后左槽右扭底角先拆再顺势重建 pair。"),
        )
    if slot_key == "BR" and case_id == "corner-bottom-twisted-right":
        return (
            ("R U2 R' U2", "后右右扭底角先拉到顶层待配对位。"),
            ("B' U' B U B' U' B", "后右槽右扭底角先拆再顺势重建 pair。"),
        )
    if slot_key == "FR" and case_id == "corner-bottom-twisted-left":
        return (
            ("L' U2 L", "左扭底角先拉到顶层待配对位。"),
            ("L' U' L U R U' R'", "先释放底角，再回右槽完成配对。"),
            ("F' U F U' R U R'", "前侧提角并把棱转入右槽窗口。"),
        )
    if slot_key == "FL" and case_id == "corner-bottom-twisted-left":
        return (
            ("L' U2 L", "左前左扭底角先拉到顶层待配对位。"),
            ("R U2 R' U", "先释放底角，再回左槽完成配对。"),
            ("F U F' U L' U' L", "前侧提角并把棱转入左槽窗口。"),
        )
    if slot_key == "BL" and case_id == "corner-bottom-twisted-left":
        return (
            ("B U2 B' U", "后左左扭底角先拉到顶层待配对位。"),
            ("L' U' L U B U' B'", "先释放底角，再回后左槽完成配对。"),
        )
    if slot_key == "BR" and case_id == "corner-bottom-twisted-left":
        return (
            ("B' U2 B", "后右左扭底角先拉到顶层待配对位。"),
            ("R U R' U' B' U B", "先释放底角，再回后右槽完成配对。"),
        )
    if slot_key == "FR" and case_id == "paired-top-before":
        return (
            ("R U' R' U2 R U' R'", "反向顶层 pair 先转正再插入。"),
            ("F' U2 F U' R U R'", "先以前槽抬棱，再回右槽插入。"),
        )
    if slot_key == "FL" and case_id == "paired-top-before":
        return (
            ("L' U L U2 L' U L", "反向顶层 pair 先转正再插入。"),
            ("F U2 F' U L' U' L", "先以前槽抬棱，再回左槽插入。"),
        )
    if slot_key == "FR" and case_id == "loose-corner-top-right":
        return (
            ("R U R' U2 F' U' F", "先把散角带出，再让目标棱进入配对窗口。"),
            ("U R U2 R' U F' U' F", "先顶层调整，再改用前槽完成配对。"),
        )
    if slot_key == "BR" and case_id == "loose-corner-top-right":
        return (
            ("R U R' U2 B' U' B", "先把散角带出，再让后右目标棱进入配对窗口。"),
            ("U' R U2 R' U B' U' B", "先顶层调整，再从后槽完成配对。"),
        )
    return ()


@lru_cache(maxsize=4096)
def _reference_guided_first_steps(state: CubeState) -> tuple[tuple[str, tuple[str, ...]], ...]:
    reference = solve_f2l_reference_partial(state, normalize_orientation=False)
    if not reference.case_steps:
        return ()
    return tuple((case_name, notations) for case_name, notations in zip(reference.case_trace, reference.case_steps, strict=False))


def _reference_guided_variants(state: CubeState, pair_state: F2LPairState) -> tuple[tuple[str, str], ...]:
    case_id = _classify_case_family(pair_state)
    target_reference_cases = REFERENCE_GUIDED_CASES.get(case_id)
    if not target_reference_cases:
        return ()

    variants: list[tuple[str, str]] = []
    for case_name, notations in _reference_guided_first_steps(state):
        if case_name not in target_reference_cases or not notations:
            continue
        formula = " ".join(notations)
        variants.append((formula, f"参考移植首段：{case_id} 直接转入本地闭环。"))
        break

    seen: set[str] = set()
    deduped: list[tuple[str, str]] = []
    for formula, hint in variants:
        if formula in seen:
            continue
        seen.add(formula)
        deduped.append((formula, hint))
    return tuple(deduped)


def _evaluate_candidate(
    state: CubeState,
    focus_pair: F2LPairState,
    current_pairs: tuple[F2LPairState, ...],
    current_solved_count: int,
    notations: tuple[str, ...],
    hint: str,
    case_id: str,
    source: str,
) -> tuple[tuple[int, int, int, int, int, int], tuple[str, ...], str, F2LPairState | None, tuple[F2LPairState, ...], str]:
    next_state = _apply_notations(state, notations)
    next_pairs = _build_pair_states(next_state)
    next_solved_count = sum(1 for pair in next_pairs if pair.is_solved)
    next_focus = next((pair for pair in next_pairs if pair.slot_key == focus_pair.slot_key), None)
    preserves_solved = _preserves_solved_pairs(current_pairs, next_pairs, focus_pair.slot_key)
    preserves_cross = _preserves_cross(next_state)
    unchanged_solved_pairs = sum(
        1
        for before, after in zip(current_pairs, next_pairs)
        if before.is_solved and after.is_solved
    )
    result_type = F2L_CASE_TABLE.get((focus_pair.slot_key, case_id), F2LCaseFamily(case_id, "", "", True, ())).result_type
    pair_progress = _pair_progress(focus_pair, next_focus)
    focus_improves = next_focus is not None and _status_quality(next_focus.status) >= _status_quality(focus_pair.status)
    recovery_pairs = _recovery_pair_count(current_pairs, next_pairs, focus_pair.slot_key)
    allow_recovery = result_type in {"solve-pair", "extract-pair"} and recovery_pairs > 0 and next_solved_count >= current_solved_count
    score = (
        1 if preserves_cross and (preserves_solved or allow_recovery) else 0,
        1 if next_focus is not None and next_focus.is_solved else 0,
        next_solved_count,
        pair_progress if result_type == "solve-pair" or focus_improves else pair_progress - 1,
        unchanged_solved_pairs,
        _status_quality(next_focus.status if next_focus is not None else "unclassified"),
        -len(notations),
    )
    return score, notations, hint, next_focus, next_pairs, f"{case_id}:{source}"


def _choose_action_for_pair(
    state: CubeState,
    focus_pair: F2LPairState,
    current_pairs: tuple[F2LPairState, ...],
) -> F2LCandidateAction | None:
    candidate = _best_case_candidate(state, focus_pair, current_pairs)
    if candidate is None:
        candidate = _restricted_search(state, focus_pair, current_pairs)
    return candidate


def _best_case_candidate(
    state: CubeState,
    focus_pair: F2LPairState,
    current_pairs: tuple[F2LPairState, ...],
) -> F2LCandidateAction | None:
    current_solved_count = sum(1 for pair in current_pairs if pair.is_solved)
    case_id = _classify_case_family(focus_pair)
    family = F2L_CASE_TABLE.get((focus_pair.slot_key, case_id))
    if family is None or not family.candidate_formulas:
        return None
    best: tuple[tuple[int, int, int, int, int, int, int], tuple[str, ...], str, F2LPairState | None, tuple[F2LPairState, ...], str] | None = None
    all_formulas = (
        *_dynamic_case_variants(focus_pair),
        *family.candidate_formulas,
        *_extra_formula_variants(focus_pair.slot_key, case_id),
        *_reference_guided_variants(state, focus_pair),
    )
    for formula, hint in all_formulas:
        for notations, expanded_hint in _candidate_with_auf(formula, hint, family.allow_auf):
            candidate = _evaluate_candidate(
                state,
                focus_pair,
                current_pairs,
                current_solved_count,
                notations,
                expanded_hint,
                case_id,
                "table",
            )
            if best is None or candidate[0] > best[0]:
                best = candidate
    if best is None:
        return None
    score, notations, hint, next_focus, next_pairs, _trace = best
    next_solved_count = sum(1 for pair in next_pairs if pair.is_solved)
    if score[0] and (
        score[1]
        or next_solved_count > current_solved_count
        or _pair_progress(focus_pair, next_focus) > 0
        or (
            next_focus is not None
            and _status_quality(next_focus.status) >= _status_quality(focus_pair.status)
            and next_solved_count >= current_solved_count
        )
    ):
        return F2LCandidateAction(
            slot_key=focus_pair.slot_key,
            case_id=case_id,
            strategy_zh=_family_strategy(case_id, focus_pair.recommendation_zh),
            hint=hint,
            playback_notations=notations,
            score=score,
            source="table",
        )
    return None


def _search_score(
    state: CubeState,
    focus_pair: F2LPairState,
    current_pairs: tuple[F2LPairState, ...],
    current_solved_count: int,
) -> tuple[int, int, int, int, int]:
    next_pairs = _build_pair_states(state)
    next_focus = next((pair for pair in next_pairs if pair.slot_key == focus_pair.slot_key), None)
    unchanged_solved_pairs = sum(
        1
        for before, after in zip(current_pairs, next_pairs)
        if before.is_solved and after.is_solved
    )
    next_solved_count = sum(1 for pair in next_pairs if pair.is_solved)
    return (
        1 if next_focus is not None and next_focus.is_solved else 0,
        next_solved_count,
        _pair_progress(focus_pair, next_focus),
        unchanged_solved_pairs,
        _status_quality(next_focus.status if next_focus is not None else "unclassified"),
    )


def _restricted_search(
    state: CubeState,
    focus_pair: F2LPairState,
    current_pairs: tuple[F2LPairState, ...],
) -> F2LCandidateAction | None:
    current_solved_count = sum(1 for pair in current_pairs if pair.is_solved)
    allow_disruption = _can_disrupt_solved_pairs(_classify_case_family(focus_pair))
    seen: dict[CubeState, int] = {state: 0}
    queue: deque[tuple[CubeState, tuple[str, ...]]] = deque([(state, ())])
    best_sequence: tuple[str, ...] | None = None
    best_score: tuple[int, int, int, int, int, int] | None = None
    while queue:
        current_state, sequence = queue.popleft()
        if len(sequence) >= 5:
            continue
        last_face = MOVE_FACE.get(sequence[-1]) if sequence else None
        for move in RESTRICTED_SEARCH_MOVES:
            face = MOVE_FACE[move]
            if face == last_face:
                continue
            next_sequence = (*sequence, move)
            next_state = _apply_notations(current_state, (move,))
            depth = len(next_sequence)
            previous_depth = seen.get(next_state)
            if previous_depth is not None and previous_depth <= depth:
                continue
            if not _preserves_cross(next_state):
                continue
            next_pairs = _build_pair_states(next_state)
            if not allow_disruption and not _preserves_solved_pairs(current_pairs, next_pairs, focus_pair.slot_key):
                continue
            seen[next_state] = depth
            score_base = _search_score(next_state, focus_pair, current_pairs, current_solved_count)
            score = (*score_base, -depth)
            if best_score is None or score > best_score:
                best_score = score
                best_sequence = next_sequence
            if score_base[0] or score_base[1] > current_solved_count:
                case_id = _classify_case_family(focus_pair)
                return F2LCandidateAction(
                    slot_key=focus_pair.slot_key,
                    case_id=case_id,
                    strategy_zh=_family_strategy(case_id, focus_pair.recommendation_zh),
                    hint="受限搜索找到可推进局面。",
                    playback_notations=next_sequence,
                    score=score,
                    source="search",
                )
            if depth < 5:
                queue.append((next_state, next_sequence))
    if best_sequence is None or best_score is None:
        return None
    if best_score[1] > current_solved_count or best_score[2] > 0:
        case_id = _classify_case_family(focus_pair)
        return F2LCandidateAction(
            slot_key=focus_pair.slot_key,
            case_id=case_id,
            strategy_zh=_family_strategy(case_id, focus_pair.recommendation_zh),
            hint="受限搜索未直接闭环，但已把目标 pair 拉回更好形态。",
            playback_notations=best_sequence,
            score=best_score,
            source="search",
        )
    return None


def _targeted_pair_search(
    state: CubeState,
    focus_pair: F2LPairState,
    current_pairs: tuple[F2LPairState, ...],
) -> F2LCandidateAction | None:
    current_solved_count = sum(1 for pair in current_pairs if pair.is_solved)
    case_id = _classify_case_family(focus_pair)
    max_depth = _target_search_depth(case_id)
    allow_disruption = _can_disrupt_solved_pairs(case_id)
    seen: dict[CubeState, int] = {state: 0}
    queue: deque[tuple[CubeState, tuple[str, ...]]] = deque([(state, ())])

    while queue:
        current_state, sequence = queue.popleft()
        depth = len(sequence)
        if depth >= max_depth:
            continue
        last_face = MOVE_FACE.get(sequence[-1]) if sequence else None
        for move in RESTRICTED_SEARCH_MOVES:
            face = MOVE_FACE[move]
            if face == last_face:
                continue
            next_sequence = (*sequence, move)
            next_state = _apply_notations(current_state, (move,))
            next_depth = len(next_sequence)
            previous_depth = seen.get(next_state)
            if previous_depth is not None and previous_depth <= next_depth:
                continue
            if not _preserves_cross(next_state):
                continue
            next_pairs = _build_pair_states(next_state)
            if not allow_disruption and not _preserves_solved_pairs(current_pairs, next_pairs, focus_pair.slot_key):
                continue
            next_solved_count = sum(1 for pair in next_pairs if pair.is_solved)
            if next_solved_count < current_solved_count:
                continue
            next_focus = _pair_by_slot(next_pairs, focus_pair.slot_key)
            seen[next_state] = next_depth
            if next_focus.is_solved:
                score = (
                    1,
                    next_solved_count,
                    _pair_progress(focus_pair, next_focus),
                    next_solved_count,
                    _status_quality(next_focus.status),
                    -next_depth,
                )
                return F2LCandidateAction(
                    slot_key=focus_pair.slot_key,
                    case_id=case_id,
                    strategy_zh=_family_strategy(case_id, focus_pair.recommendation_zh),
                    hint="定向搜索已将当前 pair 闭环完成。",
                    playback_notations=next_sequence,
                    score=score,
                    source="search",
                )
            queue.append((next_state, next_sequence))
    return None


def _pair_description(step_index: int, slot_key: str, case_id: str, solves_pair: bool) -> str:
    outcome = "完成该组 pair" if solves_pair else "推进该组 pair"
    return f"Pair {step_index} · {slot_key} · {case_id} · {outcome}"


def _choose_best_action(state: CubeState, current_pairs: tuple[F2LPairState, ...]) -> F2LCandidateAction | None:
    best_action: F2LCandidateAction | None = None
    best_rank: tuple[int, int, int, int, int, int, int, int] | None = None
    for order, pair in enumerate(
        sorted(current_pairs, key=lambda item: (_status_priority(item.status), F2L_SLOT_ORDER.index(item.slot_key)))
    ):
        if pair.is_solved:
            continue
        candidate = _choose_action_for_pair(state, pair, current_pairs)
        if candidate is None:
            continue
        candidate = _maybe_chain_pair_action(state, pair, current_pairs, candidate)
        rank = (*candidate.score, -order)
        if best_action is None or best_rank is None or rank > best_rank:
            best_action = candidate
            best_rank = rank
    return best_action


def _pair_by_slot(pair_states: tuple[F2LPairState, ...], slot_key: str) -> F2LPairState:
    return next(pair for pair in pair_states if pair.slot_key == slot_key)


def _balanced_reference_chunks(
    playback_notations: tuple[str, ...],
    case_trace: tuple[str, ...],
    max_segments: int,
) -> tuple[tuple[str, tuple[str, ...]], ...]:
    if not playback_notations:
        return ()
    segment_count = max(1, min(max_segments, len(playback_notations)))
    case_names = [tag for tag in case_trace if not tag.startswith("REF:")] or ["reference"]
    total_moves = len(playback_notations)
    base_size, extra = divmod(total_moves, segment_count)
    chunks: list[tuple[str, tuple[str, ...]]] = []
    offset = 0
    case_count = len(case_names)
    for chunk_index in range(segment_count):
        chunk_size = base_size + (1 if chunk_index < extra else 0)
        next_offset = offset + chunk_size
        notations = playback_notations[offset:next_offset]
        start_case = case_names[min(case_count - 1, offset * case_count // total_moves)]
        end_case = case_names[min(case_count - 1, max(offset, next_offset - 1) * case_count // total_moves)]
        case_id = start_case if start_case == end_case else f"{start_case}->{end_case}"
        chunks.append((case_id, notations))
        offset = next_offset
    return tuple(chunks)


def _port_case_family(case_name: str) -> str:
    mapping = {
        "case1": "paired-top-before",
        "case2": "paired-top-after",
        "case3": "pair-in-wrong-slot-paired",
        "case4": "pair-in-wrong-slot-edge-anchored",
        "case5": "loose-corner-top-left",
        "case6": "loose-corner-top-right",
        "case7": "paired-top-misoriented-edge-after",
        "case8": "paired-top-misoriented-edge-before",
        "case9": "corner-bottom-twisted-left",
        "case10": "pair-in-wrong-slot-edge-anchored",
        "case11": "pair-in-wrong-slot-corner-anchored",
        "skip": "skip",
        "cross-not-solved": "cross-not-solved",
        "no-match": "no-match",
    }
    return mapping.get(case_name, case_name)


def _translate_port_case_label(case_label: str) -> str:
    if "->" not in case_label:
        return _port_case_family(case_label)
    parts = tuple(_port_case_family(part.strip()) for part in case_label.split("->"))
    return "->".join(parts)


def _normalize_case_chain(case_label: str) -> str:
    parts = [part.strip() for part in case_label.split("->") if part.strip()]
    if not parts:
        return case_label
    normalized: list[str] = []
    for part in parts:
        if not normalized or normalized[-1] != part:
            normalized.append(part)
    return "->".join(normalized)


def _port_case_strategy(case_label: str) -> str:
    normalized = _normalize_case_chain(case_label)
    if "->" not in normalized:
        return _family_strategy(normalized, "当前残局沿用移植端口做本地闭环。")

    parts = normalized.split("->")
    first = parts[0]
    last = parts[-1]
    if first == last:
        return _family_strategy(first, "当前残局沿用移植端口做本地闭环。")

    first_family = CASE_FAMILIES.get(first)
    last_family = CASE_FAMILIES.get(last)
    first_result = first_family.result_type if first_family is not None else ""
    last_result = last_family.result_type if last_family is not None else ""

    phase_zh = {
        "extract-pair": "先拆解",
        "improve-pair": "先整理",
        "solve-pair": "直接插入",
    }
    first_phase = phase_zh.get(first_result, "先处理")
    last_phase = phase_zh.get(last_result, "再收尾")
    return f"{first_phase}，再转入 {last_phase}，按端口 case 链完成这一组 F2L。"


def _port_case_description(step_index: int, slot_key: str, case_label: str) -> str:
    normalized = _normalize_case_chain(case_label)
    if "->" not in normalized:
        return f"Pair {step_index} · {slot_key} · {normalized} · 本地移植闭环"
    return f"Pair {step_index} · {slot_key} · {normalized} · 端口链收尾"


def _merge_port_case_steps(
    case_trace: tuple[str, ...],
    case_steps: tuple[tuple[str, ...], ...],
    max_segments: int,
) -> tuple[tuple[str, tuple[str, ...]], ...]:
    grouped = [(case_name, notations) for case_name, notations in zip(case_trace, case_steps, strict=False) if notations]
    if not grouped:
        return ()
    if len(grouped) <= max_segments:
        return tuple(grouped)

    segment_count = max(1, max_segments)
    merged: list[tuple[str, tuple[str, ...]]] = []
    total = len(grouped)
    base_size, extra = divmod(total, segment_count)
    offset = 0
    for segment_index in range(segment_count):
        group_size = base_size + (1 if segment_index < extra else 0)
        chunk = grouped[offset:offset + group_size]
        offset += group_size
        labels = _normalize_case_chain("->".join(case_name for case_name, _ in chunk))
        notations = tuple(move for _, step_notations in chunk for move in step_notations)
        merged.append((labels, notations))
    return tuple(merged)


def _reference_partial_fallback(
    state: CubeState,
    step_cursor: int,
    max_segments: int,
) -> _F2LReferenceFallback | None:
    reference = solve_f2l_reference_partial(state, normalize_orientation=True)
    if not reference.solves or not reference.playback_notations:
        return None
    case_steps = _balanced_reference_chunks(reference.playback_notations, reference.case_trace, max_segments)
    pair_steps: list[F2LPairStep] = []
    running_cursor = step_cursor
    for index, (case_name, notations) in enumerate(case_steps, start=1):
        pair_steps.append(
            F2LPairStep(
                slot_key="REF",
                case_id=case_name,
                description_zh=f"参考式 F2L 兜底步骤 {index}。",
                strategy_zh="复杂 wrong-slot 局面切换到已移植的参考 F2L 流程，按参考 case 链逐步闭环当前前两层。",
                playback_notations=notations,
                start_step=running_cursor,
                end_step=running_cursor + len(notations),
                solves_pair=index == len(case_steps),
            )
        )
        running_cursor += len(notations)
    return _F2LReferenceFallback(
        playback_notations=reference.playback_notations,
        pair_steps=tuple(pair_steps),
        case_trace=reference.case_trace,
    )


def _local_port_closure(
    state: CubeState,
    step_cursor: int,
    max_segments: int,
) -> _F2LReferenceFallback | None:
    reference = solve_f2l_reference_partial(state, normalize_orientation=True)
    if not reference.solves or not reference.playback_notations:
        return None

    current_pairs = _build_pair_states(state)
    remaining_slots = [
        pair.slot_key
        for pair in sorted(current_pairs, key=lambda item: F2L_SLOT_ORDER.index(item.slot_key))
        if not pair.is_solved
    ]
    raw_case_steps = reference.case_steps
    if not raw_case_steps:
        balanced = _balanced_reference_chunks(reference.playback_notations, reference.case_trace, max_segments)
        grouped_case_steps = [(case_name, notations) for case_name, notations in balanced]
    else:
        grouped_case_steps = list(_merge_port_case_steps(reference.case_trace, raw_case_steps, max_segments))

    pair_steps: list[F2LPairStep] = []
    case_trace: list[str] = []
    running_cursor = step_cursor

    step_count = len(grouped_case_steps)
    for index, (case_name, notations) in enumerate(grouped_case_steps, start=1):
        slot_key = remaining_slots[min(index - 1, len(remaining_slots) - 1)] if remaining_slots else "F2L"
        local_case_id = _normalize_case_chain(_translate_port_case_label(case_name))
        pair_steps.append(
            F2LPairStep(
                slot_key=slot_key,
                case_id=local_case_id,
                description_zh=_port_case_description(index, slot_key, local_case_id),
                strategy_zh=_port_case_strategy(local_case_id),
                playback_notations=notations,
                start_step=running_cursor,
                end_step=running_cursor + len(notations),
                solves_pair=index == step_count,
            )
        )
        case_trace.append(f"{slot_key}:{local_case_id}:port")
        running_cursor += len(notations)

    return _F2LReferenceFallback(
        playback_notations=reference.playback_notations,
        pair_steps=tuple(pair_steps),
        case_trace=tuple(case_trace),
    )


def _macro_case_candidates(
    state: CubeState,
    focus_pair: F2LPairState,
    current_pairs: tuple[F2LPairState, ...],
    limit: int = 10,
) -> tuple[_F2LMacroAction, ...]:
    case_id = _classify_case_family(focus_pair)
    family = F2L_CASE_TABLE.get((focus_pair.slot_key, case_id))
    if family is None:
        return ()
    current_solved_count = sum(1 for pair in current_pairs if pair.is_solved)
    candidates: dict[tuple[str, ...], _F2LMacroAction] = {}
    all_formulas: list[tuple[str, str, bool]] = [
        *( (formula, hint, family.allow_auf) for formula, hint in _dynamic_case_variants(focus_pair) ),
        *( (formula, hint, family.allow_auf) for formula, hint in family.candidate_formulas ),
        *( (formula, hint, family.allow_auf) for formula, hint in _extra_formula_variants(focus_pair.slot_key, case_id) ),
        *( (formula, hint, False) for formula, hint in _reference_style_macro_variants(case_id) ),
    ]
    for formula, hint, allow_auf in all_formulas:
        for notations, expanded_hint in _candidate_with_auf(formula, hint, allow_auf):
            next_state = _apply_notations(state, notations)
            if not _preserves_cross(next_state):
                continue
            next_pairs = _build_pair_states(next_state)
            next_focus = _pair_by_slot(next_pairs, focus_pair.slot_key)
            next_solved_count = sum(1 for pair in next_pairs if pair.is_solved)
            if next_solved_count < current_solved_count - 1:
                continue
            score = (
                1 if next_focus.is_solved else 0,
                next_solved_count,
                _status_quality(next_focus.status),
                _pair_progress(focus_pair, next_focus),
                -len(notations),
            )
            action = _F2LMacroAction(
                slot_key=focus_pair.slot_key,
                case_id=case_id,
                strategy_zh=_family_strategy(case_id, focus_pair.recommendation_zh),
                hint=expanded_hint,
                playback_notations=notations,
                source="macro-search",
                score=score,
                result_state=next_state,
            )
            best = candidates.get(notations)
            if best is None or action.score > best.score:
                candidates[notations] = action
    ranked = sorted(candidates.values(), key=lambda item: item.score, reverse=True)
    return tuple(ranked[:limit])


def _reference_style_macro_variants(case_id: str) -> tuple[tuple[str, str], ...]:
    if case_id == "paired-top-before":
        return (
            ("y U R U' R' U d2 B' U' B U' B L' B' L y", "参考链式收束：先转成易观察朝向，再连续闭环最后一组顶层 pair。"),
            ("L' U2 F' U F U R U2 R' U R' F R F' y", "参考链式收束：先拆成 case9 风格，再用标准顶层配对一路收完。"),
        )
    if case_id == "paired-top-misoriented-edge-after":
        return (
            ("U F U R' U' R d' L' U2 L U' L F' L' F", "参考错朝向收束：先改顶层 pair 方向，再接 case7 闭环。"),
            ("F' y' U' L' U' L y' U' F' U F U F' L F", "参考错朝向收束：后槽镜像翻棱后接标准插入。"),
            ("d2 B' U2 B U' B L' B' L y'", "参考错朝向收束：转入 case9 风格后一口气闭完。"),
        )
    if case_id == "paired-top-misoriented-edge-before":
        return (
            ("U F U F' U2 F R' F' R", "参考反向错朝向收束：先转成 case10 风格再闭环。"),
            ("L' U' L U' R' U R B U2 B'", "参考反向错朝向收束：镜像整理后送入后槽。"),
        )
    if case_id == "pair-in-wrong-slot-split":
        return (
            ("B' U' B F' L F L' R' U2", "参考 split 收束：先抽出分散角棱，再转入顶层可配对形。"),
            ("F U F' U2 L' U L L U' L'", "参考 split 收束：先整理底角，再转成 case11 风格。"),
            ("L' U' L U L' U' L U R U' R' F R' F' R R'", "参考 split 收束：复杂 split 直接切入长链闭环。"),
            ("B' U' B F' L F L' R' U2 R2 U R2 U R y U2 F' U F U R' U' R d' L' U2 L U' L F' L' F y2", "参考 split 全链：对应 case11 -> case6 -> case9 -> case7 的完整残局闭环。"),
            ("F U F' U2 L' U L L U' L' U F U F' U2 F R' F' R d2 L U2 L2 U' L2 U' L' U' B U B' U' R B' R' B y2", "参考 split 全链：对应 case11 -> case10 -> case5 -> case10 的完整残局闭环。"),
            ("L' U' L U L' U' L U R U' R' F R' F' R R' U' R U R' U' R y D B U B' D' R' F R F' y' U' L' U' L y' U' F' U F U F' L F L' U2 F' U F U R U2 R' U R' F R F' y", "参考 split 全链：对应 case11 -> case11 -> case8 -> case9 的复杂残局闭环。"),
        )
    if case_id == "pair-in-wrong-slot-corner-anchored":
        return (
            ("U' R U R' U' R y D B U B' D' R' F R", "参考 anchored 收束：先提角，再借整球视角连续回收。"),
        )
    if case_id == "pair-in-wrong-slot-edge-anchored":
        return (
            ("B U B' U' R B' R' B y2", "参考 anchored 收束：先释放中层棱，再接后槽闭环。"),
            ("L' B L B' y' U2 R U' R' U", "参考 anchored 收束：释放棱后转成标准 case1 插入。"),
        )
    if case_id == "loose-corner-top-right":
        return (
            ("R2 U R2 U R y U2 F'", "参考散角收束：先把右手散角转成 case6，再接顶层闭环。"),
        )
    if case_id == "loose-corner-top-left":
        return (
            ("d2 L U2 L2 U' L2 U' L' U'", "参考散角收束：先做目标槽 d 对位，再接 case5 闭环。"),
        )
    if case_id == "corner-bottom-twisted-right":
        return (
            ("L' U' L y' U' F' U F R' F R F' d' B' U B d2 R U2 R' U R' F R F'", "参考扭角全链：先翻出底角，再接 case8 -> case8 闭环。"),
        )
    if case_id == "pair-in-wrong-slot-edge-anchored":
        return (
            ("L' U' L U' R' U R B U2 B' L' B L B' y' U2 R U' R' U d2 B' U2 B U' B L' B' L y'", "参考 edge-anchored 全链：对应 case10 -> case1 -> case9 的完整残局闭环。"),
        )
    return ()


def _late_local_f2l_closure(
    state: CubeState,
    step_cursor: int,
    max_segments: int,
) -> _F2LLateClosure | None:
    initial_pairs = _build_pair_states(state)
    unsolved_count = sum(1 for pair in initial_pairs if not pair.is_solved)
    if unsolved_count == 0:
        return _F2LLateClosure((), (), ("skip",))
    if unsolved_count > max_segments:
        return None

    queue: deque[tuple[CubeState, tuple[_F2LMacroAction, ...]]] = deque([(state, ())])
    seen: dict[CubeState, int] = {state: 0}
    max_total_moves = 72

    while queue:
        current_state, actions = queue.popleft()
        if is_f2l_solved(current_state):
            running_cursor = step_cursor
            pair_steps: list[F2LPairStep] = []
            case_trace: list[str] = []
            for index, action in enumerate(actions, start=1):
                solved_pairs = _build_pair_states(action.result_state)
                solved_here = _pair_by_slot(solved_pairs, action.slot_key).is_solved
                pair_steps.append(
                    F2LPairStep(
                        slot_key=action.slot_key,
                        case_id=action.case_id,
                        description_zh=f"Pair {index} · {action.slot_key} · {action.case_id} · 本地残局闭环",
                        strategy_zh=action.strategy_zh,
                        playback_notations=action.playback_notations,
                        start_step=running_cursor,
                        end_step=running_cursor + len(action.playback_notations),
                        solves_pair=solved_here or index == len(actions),
                    )
                )
                case_trace.append(f"{action.slot_key}:{action.case_id}:{action.source}")
                running_cursor += len(action.playback_notations)
            playback_notations = tuple(move for action in actions for move in action.playback_notations)
            return _F2LLateClosure(
                playback_notations=playback_notations,
                pair_steps=tuple(pair_steps),
                case_trace=tuple(case_trace),
            )
        if len(actions) >= max_segments:
            continue
        if sum(len(action.playback_notations) for action in actions) >= max_total_moves:
            continue

        current_pairs = _build_pair_states(current_state)
        unsolved_pairs = [
            pair
            for pair in sorted(
                current_pairs,
                key=lambda item: (_status_priority(item.status), F2L_SLOT_ORDER.index(item.slot_key)),
            )
            if not pair.is_solved
        ]
        macro_candidates: list[_F2LMacroAction] = []
        for pair in unsolved_pairs:
            macro_candidates.extend(_macro_case_candidates(current_state, pair, current_pairs))
        macro_candidates.sort(key=lambda item: item.score, reverse=True)

        for action in macro_candidates[:32]:
            next_depth = len(actions) + 1
            if sum(len(existing.playback_notations) for existing in actions) + len(action.playback_notations) > max_total_moves:
                continue
            previous_depth = seen.get(action.result_state)
            if previous_depth is not None and previous_depth <= next_depth:
                continue
            seen[action.result_state] = next_depth
            queue.append((action.result_state, (*actions, action)))
    return None


def _can_use_reference_fallback(case_id: str) -> bool:
    return case_id.startswith(
        (
            "pair-in-wrong-slot",
            "corner-bottom",
            "loose-corner-top",
            "paired-top",
        )
    )


def _can_disrupt_solved_pairs(case_id: str) -> bool:
    return case_id.startswith("pair-in-wrong-slot") or case_id.startswith("paired-top") or case_id.startswith("loose-corner-top") or case_id.startswith("corner-bottom")


def _loose_corner_helpers(slot_key: str, case_id: str) -> tuple[tuple[str, str], ...]:
    if case_id == "loose-corner-top-right":
        if slot_key == "FR":
            return (("R U R' U2 F' U' F", "先把散角带出，再让目标棱进入配对窗口。"), ("U R U2 R' U F' U' F", "先顶层调整，再改用前槽完成配对。"))
        if slot_key == "FL":
            return (("L' U' L U2 F U F'", "先把散角带出，再让目标棱进入配对窗口。"), ("U' L' U2 L U F U' F'", "先顶层调整，再改用前槽完成配对。"))
        if slot_key == "BL":
            return (("B U B' U2 L' U' L", "先把散角带出，再让目标棱进入配对窗口。"), ("U B U2 B' U L' U' L", "先顶层调整，再改用后槽完成配对。"))
        if slot_key == "BR":
            return (("R U R' U2 B' U' B", "先把散角带出，再让目标棱进入配对窗口。"), ("U' R U2 R' U B' U' B", "先顶层调整，再改用后槽完成配对。"))
    if case_id == "loose-corner-top-left":
        if slot_key == "FR":
            return (("F' U' F U2 R U R'", "先把散角带出，再让目标棱进入配对窗口。"), ("U' F' U2 F U R U' R'", "先顶层调整，再改用右槽完成配对。"))
        if slot_key == "FL":
            return (("F U F' U2 L' U' L", "先把散角带出，再让目标棱进入配对窗口。"), ("U F U2 F' U L' U L", "先顶层调整，再改用左槽完成配对。"))
        if slot_key == "BL":
            return (("B U' B' U2 B U B'", "先把散角带出，再让目标棱进入配对窗口。"), ("U B U2 B' U B U' B'", "先顶层调整，再改用后槽完成配对。"))
        if slot_key == "BR":
            return (("R U' R' U2 B' U B", "先把散角带出，再让目标棱进入配对窗口。"), ("U' R U2 R' U B' U' B", "先顶层调整，再改用后槽完成配对。"))
    if case_id == "loose-corner-top-up":
        if slot_key == "FR":
            return (("U R U' R' U' F' U F", "先把顶层角块翻到可配对方向。"), ("F' U F", "先把散角送入前槽并整理。"))
        if slot_key == "FL":
            return (("U' L' U L U F U' F'", "先把顶层角块翻到可配对方向。"), ("F U' F'", "先把散角送入前槽并整理。"))
        if slot_key == "BL":
            return (("U B U' B' U L' U L", "先把顶层角块翻到可配对方向。"), ("B U' B'", "先把散角送入后槽并整理。"))
        if slot_key == "BR":
            return (("U' R U R' U B' U B", "先把顶层角块翻到可配对方向。"), ("B' U B", "先把散角送入后槽并整理。"))
    return ()


def _maybe_chain_pair_action(
    state: CubeState,
    focus_pair: F2LPairState,
    current_pairs: tuple[F2LPairState, ...],
    initial_action: F2LCandidateAction,
) -> F2LCandidateAction:
    combined_notations = list(initial_action.playback_notations)
    combined_source = initial_action.source
    current_state = _apply_notations(state, initial_action.playback_notations)
    latest_pairs = _build_pair_states(current_state)
    latest_focus = _pair_by_slot(latest_pairs, focus_pair.slot_key)
    previous_solved_count = sum(1 for pair in latest_pairs if pair.is_solved)
    max_segments, max_length = _action_chain_limits(initial_action.case_id)
    seen_signatures = {
        _pair_signature(focus_pair),
        _pair_signature(latest_focus),
    }
    segments = 1
    allow_disruption = _can_disrupt_solved_pairs(initial_action.case_id)

    while not latest_focus.is_solved and segments < max_segments and len(combined_notations) <= max_length:
        follow_up = _choose_action_for_pair(current_state, latest_focus, latest_pairs)
        if follow_up is None:
            break
        if not follow_up.playback_notations:
            break
        if len(combined_notations) + len(follow_up.playback_notations) > max_length:
            break
        trial_state = _apply_notations(current_state, follow_up.playback_notations)
        trial_pairs = _build_pair_states(trial_state)
        trial_focus = _pair_by_slot(trial_pairs, focus_pair.slot_key)
        trial_solved_count = sum(1 for pair in trial_pairs if pair.is_solved)
        trial_signature = _pair_signature(trial_focus)
        if not _preserves_cross(trial_state):
            break
        if not allow_disruption and not _preserves_solved_pairs(latest_pairs, trial_pairs, focus_pair.slot_key):
            break
        if trial_signature in seen_signatures:
            break
        if (
            not trial_focus.is_solved
            and trial_solved_count <= previous_solved_count
            and _pair_progress(latest_focus, trial_focus) <= 0
        ):
            break
        if trial_solved_count < previous_solved_count:
            break
        combined_notations.extend(follow_up.playback_notations)
        current_state = trial_state
        latest_pairs = trial_pairs
        latest_focus = trial_focus
        previous_solved_count = trial_solved_count
        combined_source = "search" if "search" in {combined_source, follow_up.source} else "table"
        seen_signatures.add(trial_signature)
        segments += 1

    if not latest_focus.is_solved:
        targeted = _targeted_pair_search(current_state, latest_focus, latest_pairs)
        if targeted is not None and len(combined_notations) + len(targeted.playback_notations) <= max_length:
            combined_notations.extend(targeted.playback_notations)
            combined_source = "search"

    final_score = _evaluate_candidate(
        state,
        focus_pair,
        current_pairs,
        sum(1 for pair in current_pairs if pair.is_solved),
        tuple(combined_notations),
        initial_action.hint,
        initial_action.case_id,
        combined_source,
    )[0]
    return F2LCandidateAction(
        slot_key=initial_action.slot_key,
        case_id=initial_action.case_id,
        strategy_zh=initial_action.strategy_zh,
        hint=initial_action.hint,
        playback_notations=tuple(combined_notations),
        score=final_score,
        source=combined_source,
    )


def analyze_f2l(state: CubeState) -> F2LAnalysis:
    pair_states = _build_pair_states(state)
    solved_count = sum(1 for pair in pair_states if pair.is_solved)
    focus_pair = _focus_pair(pair_states)
    family_id = _classify_case_family(focus_pair)
    candidate = _choose_best_action(state, pair_states)
    playback_notations = candidate.playback_notations if candidate is not None else ()
    if candidate is not None:
        focus_pair = next(pair for pair in pair_states if pair.slot_key == candidate.slot_key)
        family_id = candidate.case_id
    lines = [f"{pair.slot_key}: {pair.status_zh}；{pair.recommendation_zh}" for pair in pair_states]
    if playback_notations:
        lines.append(f"{focus_pair.slot_key} 公式: {' '.join(playback_notations)}")
    summary_lines = [
        f"重点观察: {focus_pair.slot_key}（{focus_pair.status_zh}）",
        f"已完成 {solved_count}/4 组角棱对。",
    ]
    if focus_pair.is_solved:
        summary_lines.append("四组 F2L 已完成。")
    strategy_lines = [
        f"本地策略: 优先处理 {focus_pair.slot_key}。",
        f"Case: {family_id}",
        f"建议: {_family_strategy(family_id, focus_pair.recommendation_zh)}",
    ]
    if playback_notations:
        strategy_lines.append(f"基础公式: {' '.join(playback_notations)}")
    if solved_count == 4:
        strategy_lines = ["本地策略: F2L 已完成，进入 OLL。"]
    return F2LAnalysis(
        pairs=tuple(pair_states),
        solved_count=solved_count,
        case_id=f"F2L 4/4" if solved_count == 4 else f"{family_id} · {focus_pair.slot_key}",
        algorithm_text="\n".join((*summary_lines, "", *lines)),
        focus_slot_key=focus_pair.slot_key,
        focus_status=focus_pair.status,
        summary_zh="\n".join(summary_lines),
        strategy_zh="\n".join(strategy_lines),
        playback_notations=playback_notations,
        solves=solved_count == 4,
    )


def is_f2l_solved(state: CubeState) -> bool:
    corners_solved = all(
        state.corner_perm[position] == position and state.corner_ori[position] == 0
        for position in BOTTOM_CORNER_POSITIONS
    )
    edges_solved = all(
        state.edge_perm[position] == position and state.edge_ori[position] == 0
        for position in (*BOTTOM_EDGE_POSITIONS, *MIDDLE_EDGE_POSITIONS)
    )
    return corners_solved and edges_solved


def is_cross_solved(state: CubeState) -> bool:
    return all(state.edge_perm[position] == position and state.edge_ori[position] == 0 for position in BOTTOM_EDGE_POSITIONS)


def solve_f2l(state: CubeState) -> F2LAlgorithm:
    if not is_cross_solved(state):
        return F2LAlgorithm(
            playback_notations=(),
            algorithm_text="Cross 尚未完成，本地 F2L 不启动。",
            strategy_zh="先完成 Cross，再进入 F2L。",
            pair_steps=(),
            solves=False,
            case_id="F2L local failed",
            case_trace=("cross-not-solved",),
            used_fallback=True,
        )

    if is_f2l_solved(state):
        return F2LAlgorithm(
            playback_notations=(),
            algorithm_text="F2L 已完成。",
            strategy_zh="前两层已闭环，无需额外动作。",
            pair_steps=(),
            solves=True,
            case_id="F2L 4-step local",
            case_trace=("skip",),
            used_fallback=False,
        )

    current_state = state
    all_notations: list[str] = []
    pair_steps: list[F2LPairStep] = []
    case_trace: list[str] = []
    used_search = False
    step_cursor = 0

    for pair_index in range(1, 5):
        current_pairs = _build_pair_states(current_state)
        if all(pair.is_solved for pair in current_pairs):
            break
        decision = _choose_best_action(current_state, current_pairs)
        if decision is None:
            focus_pair = _focus_pair(current_pairs)
            case_id = _classify_case_family(focus_pair)
            late_closure = _late_local_f2l_closure(current_state, step_cursor, 5 - pair_index)
            if late_closure is not None and late_closure.playback_notations:
                pair_steps.extend(late_closure.pair_steps)
                all_notations.extend(late_closure.playback_notations)
                case_trace.extend(late_closure.case_trace)
                used_search = used_search or any("macro-search" in tag for tag in late_closure.case_trace)
                step_cursor = late_closure.pair_steps[-1].end_step
                current_state = _apply_notations(current_state, late_closure.playback_notations)
                break
            if _can_use_reference_fallback(case_id):
                port_closure = _local_port_closure(current_state, step_cursor, 5 - pair_index)
                if port_closure is not None:
                    pair_steps.extend(port_closure.pair_steps)
                    all_notations.extend(port_closure.playback_notations)
                    case_trace.extend(port_closure.case_trace)
                    step_cursor = port_closure.pair_steps[-1].end_step
                    current_state = _apply_notations(current_state, port_closure.playback_notations)
                    break
            return F2LAlgorithm(
                playback_notations=tuple(all_notations),
                algorithm_text="\n".join(
                    [
                        "本地 F2L 在受限搜索范围内未能继续推进。",
                        *(f"{step.slot_key}: {' '.join(step.playback_notations)}" for step in pair_steps),
                    ]
                ),
                strategy_zh="本地 case 表与受限搜索都无法推进，回退参考库。",
                pair_steps=tuple(pair_steps),
                solves=False,
                case_id="F2L local failed",
                case_trace=tuple((*case_trace, f"{focus_pair.slot_key}:{case_id}:failed")),
                used_fallback=True,
            )
        focus_pair = next(pair for pair in current_pairs if pair.slot_key == decision.slot_key)
        decision = _maybe_chain_pair_action(current_state, focus_pair, current_pairs, decision)
        notations = decision.playback_notations
        resolved_case_id = decision.case_id
        strategy = decision.strategy_zh
        used_search = used_search or decision.source == "search"
        next_state = _apply_notations(current_state, notations)
        next_pairs = _build_pair_states(next_state)
        next_focus = next(pair for pair in next_pairs if pair.slot_key == focus_pair.slot_key)
        if not next_focus.is_solved:
            late_closure = _late_local_f2l_closure(next_state, step_cursor + len(notations), 4 - pair_index)
            if late_closure is not None and late_closure.playback_notations:
                pair_step = F2LPairStep(
                    slot_key=focus_pair.slot_key,
                    case_id=resolved_case_id,
                    description_zh=_pair_description(pair_index, focus_pair.slot_key, resolved_case_id, False),
                    strategy_zh=strategy,
                    playback_notations=notations,
                    start_step=step_cursor,
                    end_step=step_cursor + len(notations),
                    solves_pair=False,
                )
                pair_steps.append(pair_step)
                all_notations.extend(notations)
                case_trace.append(f"{focus_pair.slot_key}:{resolved_case_id}:{decision.source}")
                pair_steps.extend(late_closure.pair_steps)
                all_notations.extend(late_closure.playback_notations)
                case_trace.extend(late_closure.case_trace)
                used_search = used_search or decision.source == "search" or any(
                    "macro-search" in tag for tag in late_closure.case_trace
                )
                step_cursor = late_closure.pair_steps[-1].end_step
                current_state = _apply_notations(next_state, late_closure.playback_notations)
                break
            if _can_use_reference_fallback(resolved_case_id):
                pair_step = F2LPairStep(
                    slot_key=focus_pair.slot_key,
                    case_id=resolved_case_id,
                    description_zh=_pair_description(pair_index, focus_pair.slot_key, resolved_case_id, False),
                    strategy_zh=strategy,
                    playback_notations=notations,
                    start_step=step_cursor,
                    end_step=step_cursor + len(notations),
                    solves_pair=False,
                )
                port_closure = _local_port_closure(next_state, step_cursor + len(notations), 4 - pair_index)
                if port_closure is not None:
                    pair_steps.append(pair_step)
                    all_notations.extend(notations)
                    case_trace.append(f"{focus_pair.slot_key}:{resolved_case_id}:{decision.source}")
                    pair_steps.extend(port_closure.pair_steps)
                    all_notations.extend(port_closure.playback_notations)
                    case_trace.extend(port_closure.case_trace)
                    step_cursor = port_closure.pair_steps[-1].end_step
                    current_state = _apply_notations(next_state, port_closure.playback_notations)
                    break
            return F2LAlgorithm(
                playback_notations=tuple(all_notations),
                algorithm_text="\n".join(
                    [
                        "本地 F2L 能识别目标 pair，但未能在本地链路中完成闭环。",
                        *(f"{step.slot_key}: {' '.join(step.playback_notations)}" for step in pair_steps),
                        f"{focus_pair.slot_key}: {' '.join(notations)}",
                    ]
                ),
                strategy_zh="当前 pair 仍未解掉，本地 F2L 回退参考库。",
                pair_steps=tuple(pair_steps),
                solves=False,
                case_id="F2L local failed",
                case_trace=tuple((*case_trace, f"{focus_pair.slot_key}:{resolved_case_id}:{decision.source}:unsolved")),
                used_fallback=True,
            )
        pair_step = F2LPairStep(
            slot_key=focus_pair.slot_key,
            case_id=resolved_case_id,
            description_zh=_pair_description(pair_index, focus_pair.slot_key, resolved_case_id, next_focus.is_solved),
            strategy_zh=strategy,
            playback_notations=notations,
            start_step=step_cursor,
            end_step=step_cursor + len(notations),
            solves_pair=next_focus.is_solved,
        )
        pair_steps.append(pair_step)
        all_notations.extend(notations)
        case_trace.append(f"{focus_pair.slot_key}:{resolved_case_id}:{decision.source}")
        step_cursor += len(notations)
        current_state = next_state

    solved = is_f2l_solved(current_state)
    if not solved:
        remaining_pairs = sum(1 for pair in _build_pair_states(current_state) if not pair.is_solved)
        late_closure = _late_local_f2l_closure(current_state, step_cursor, remaining_pairs)
        if late_closure is not None and late_closure.playback_notations:
            pair_steps.extend(late_closure.pair_steps)
            all_notations.extend(late_closure.playback_notations)
            case_trace.extend(late_closure.case_trace)
            current_state = _apply_notations(current_state, late_closure.playback_notations)
            solved = is_f2l_solved(current_state)

    algorithm_lines = []
    for index, step in enumerate(pair_steps, start=1):
        move_text = " ".join(step.playback_notations) or "-"
        algorithm_lines.append(f"Pair {index} · {step.slot_key}: {move_text}")
    return F2LAlgorithm(
        playback_notations=tuple(all_notations),
        algorithm_text="\n".join(algorithm_lines) if algorithm_lines else "F2L 已完成。",
        strategy_zh="本地 F2L 采用 case 表优先，必要时用受限搜索或仓库内移植端口完成残局闭环。",
        pair_steps=tuple(pair_steps),
        solves=solved,
        case_id="F2L 4-step local",
        case_trace=tuple(case_trace) if case_trace else ("skip",),
        used_fallback=not solved,
    )
