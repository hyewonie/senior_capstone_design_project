"""
Sorry!-style board helpers on the 16x16 grid used by vision_utils.get_grid_components().

Prototype rules (deliberately minimal — expanded later as the demo grows):
    * Movement is **always clockwise** along the outer perimeter.
    * Drawing N advances the chosen pawn N squares. That's it — no
      11-backwards, no 4-backwards.
    * A pawn currently inside start requires a **1 or 2** to exit the
      pocket onto the track (any other draw leaves it stuck).
    * Slides are **disabled** for now. ``SLIDE_DEST`` is still built so
      the visualization / future rules can see where slides would land,
      but ``legal_destinations`` does not apply them.
    * Sorry! cards are disabled. ``needs_sorry_resolution`` still returns
      ``True`` for the string ``"sorry"`` so the FSM can fall back to WAIT,
      but the card never produces a legal destination here.
    * Bumping an opponent on arrival is still honoured (see ``apply_move``).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set, Tuple

from vision_utils import get_grid_components

Cell = Tuple[int, int]


def _rect_perimeter_order() -> List[Cell]:
    """Clockwise walk of the outer 16x16 ring (62 cells including corners once)."""
    cells: List[Cell] = []
    for c in range(16):
        cells.append((0, c))
    for r in range(1, 16):
        cells.append((r, 15))
    for c in range(14, -1, -1):
        cells.append((15, c))
    for r in range(14, 0, -1):
        cells.append((r, 0))
    return cells


def _build_slide_map() -> Dict[Cell, Cell]:
    comp = get_grid_components()
    slides = (
        comp["slides_top_red"]
        + comp["slides_right_blue"]
        + comp["slides_bottom_yellow"]
        + comp["slides_left_green"]
    )
    slide_set = set(slides)
    mapping: Dict[Cell, Cell] = {}
    for group in (
        comp["slides_top_red"],
        comp["slides_right_blue"],
        comp["slides_bottom_yellow"],
        comp["slides_left_green"],
    ):
        for i in range(0, len(group) - 1):
            a, b = group[i], group[i + 1]
            if a in slide_set:
                mapping[a] = b
    return mapping


TRACK_ORDER: List[Cell] = _rect_perimeter_order()
TRACK_INDEX: Dict[Cell, int] = {c: i for i, c in enumerate(TRACK_ORDER)}
SLIDE_DEST: Dict[Cell, Cell] = _build_slide_map()

# Green start / home from grid (prototype user color = green)
START_CELLS_GREEN: Set[Cell] = set(get_grid_components()["start_green"])
HOME_CELLS_GREEN: Set[Cell] = set(get_grid_components()["home_green"])
# Approximate perimeter entry leaving green start pocket (top edge near green)
GREEN_ENTRY: Cell = (0, 4)

# Per-color home zones for the three opponents — used to detect a *loss*
# (an opponent landing all four of their pawns in their own home zone
# during their turn). The same vision pawn-stabilizer that tracks green
# slot positions also tracks red / blue / yellow, so we just need the
# sets of cells that count as "home" for each color.
HOME_CELLS_RED: Set[Cell] = set(get_grid_components()["home_red"])
HOME_CELLS_BLUE: Set[Cell] = set(get_grid_components()["home_blue"])
HOME_CELLS_YELLOW: Set[Cell] = set(get_grid_components()["home_yellow"])
HOME_CELLS_BY_COLOR: Dict[str, Set[Cell]] = {
    "green": HOME_CELLS_GREEN,
    "red": HOME_CELLS_RED,
    "blue": HOME_CELLS_BLUE,
    "yellow": HOME_CELLS_YELLOW,
}


def opponent_won_color(
    layout: Sequence[Dict[str, object]],
) -> Optional[str]:
    """Inspect the stabilized pawn layout and return the color of any
    opponent (red, blue, yellow) that has all four of its pawns in its
    own home zone. Returns ``None`` if no opponent has won yet.

    ``layout`` is the list produced by
    ``CombinedPawnStabilizer.snapshot_layout()`` — each item carries
    ``color``, ``slot``, and ``actual_coord``.
    """
    counts: Dict[str, int] = {"red": 0, "blue": 0, "yellow": 0}
    for item in layout:
        color = item.get("color")
        cell = item.get("actual_coord")
        if color not in counts or not isinstance(cell, tuple):
            continue
        if cell in HOME_CELLS_BY_COLOR[color]:
            counts[color] += 1
    for color, n in counts.items():
        if n >= 4:
            return color
    return None


@dataclass
class BoardState:
    """Four pawns for user (green); opponent pawns optional for bump."""

    user_pawns: List[Cell] = field(
        default_factory=lambda: [(1, 3), (1, 4), (2, 3), (2, 4)]
    )
    opponent_by_cell: Dict[Cell, str] = field(default_factory=dict)

    def pawns_in_home(self) -> int:
        return sum(1 for c in self.user_pawns if c in HOME_CELLS_GREEN)

    def user_won(self) -> bool:
        return self.pawns_in_home() >= 4


def _on_track(cell: Cell) -> bool:
    return cell in TRACK_INDEX


def _step_from(cell: Cell, steps: int) -> Cell:
    """Move forward along TRACK_ORDER (wrap); leave green start pocket onto GREEN_ENTRY."""
    if cell in HOME_CELLS_GREEN:
        return cell
    if cell in START_CELLS_GREEN:
        if steps <= 0:
            return cell
        if GREEN_ENTRY not in TRACK_INDEX:
            return cell
        idx = TRACK_INDEX[GREEN_ENTRY]
        idx = (idx + steps - 1) % len(TRACK_ORDER)
        return TRACK_ORDER[idx]
    if not _on_track(cell):
        return nearest_track_cell(cell)
    idx = TRACK_INDEX[cell]
    idx = (idx + steps) % len(TRACK_ORDER)
    return TRACK_ORDER[idx]


def _apply_slide_chain(cell: Cell) -> Cell:
    while cell in SLIDE_DEST:
        cell = SLIDE_DEST[cell]
    return cell


def needs_sorry_resolution(card_value: int | str) -> bool:
    return card_value == "sorry"


def legal_destinations(board: BoardState, pawn_index: int, card_value: int | str) -> List[Cell]:
    """Return reachable cells for one pawn given a card.

    Current rules (``sorry`` + slides intentionally disabled):
        * ``"sorry"`` → no moves.
        * Non-int card value → no moves.
        * Pawn already in home → no moves.
        * Pawn in start pocket → only cards 1 or 2 are legal; anything
          else returns ``[]``. On 1 the pawn lands on the green entry
          cell; on 2 the pawn lands on entry+1 along the track.
        * Otherwise advance ``card_value`` squares clockwise along
          ``TRACK_ORDER``.
        * If the destination is already occupied by another of the
          player's own pawns, the move is illegal.
    """
    if not (0 <= pawn_index < len(board.user_pawns)):
        return []
    start = board.user_pawns[pawn_index]

    # Sorry! card: disabled in the prototype — no legal destination.
    if card_value == "sorry":
        return []
    if not isinstance(card_value, int):
        return []

    # Pawn already in home: frozen.
    if start in HOME_CELLS_GREEN:
        return []

    # Start pocket: only 1 or 2 let the pawn out.
    if start in START_CELLS_GREEN and card_value not in (1, 2):
        return []

    # Straight clockwise advance. No modulo-13 quirk: every legal card
    # value fits within one lap, and disabling slides means we don't need
    # the wrap-then-slide interaction either.
    n = card_value
    dest = _step_from(start, n)

    # NOTE: Slides intentionally not applied here (``_apply_slide_chain``).
    # Re-enable by calling it once slide rules are part of the demo.

    others = [board.user_pawns[j] for j in range(len(board.user_pawns)) if j != pawn_index]
    if dest in others:
        return []
    return [dest]


def enumerate_legal_green_moves(
    board: BoardState, card_value: int | str
) -> List[Tuple[int, Cell]]:
    """All (pawn_index, destination) pairs for the current green player."""
    out: List[Tuple[int, Cell]] = []
    if card_value == "sorry":
        return []
    if not isinstance(card_value, int):
        return out
    for i in range(len(board.user_pawns)):
        for d in legal_destinations(board, i, card_value):
            out.append((i, d))
    return out


def has_any_legal_move(board: BoardState, card_value: int | str) -> bool:
    if card_value == "sorry":
        return True
    if not isinstance(card_value, int):
        return False
    for i in range(len(board.user_pawns)):
        opts = legal_destinations(board, i, card_value)
        if opts:
            return True
    return False


def apply_move(
    board: BoardState,
    pawn_index: int,
    card_value: int | str,
    *,
    resolve_bump: bool = True,
) -> None:
    """Mutate board: move user pawn; optionally bump opponent from destination."""
    dests = legal_destinations(board, pawn_index, card_value)
    if not dests:
        return
    dest = dests[0]
    old = board.user_pawns[pawn_index]
    if dest in board.opponent_by_cell and resolve_bump:
        del board.opponent_by_cell[dest]
    board.user_pawns[pawn_index] = dest
    if old in board.opponent_by_cell:
        pass


def nearest_track_cell(pos: Cell) -> Cell:
    """Snap noisy grid coords to closest perimeter cell."""
    pr, pc = pos
    best = TRACK_ORDER[0]
    best_d = 10**9
    for c in TRACK_ORDER:
        d = (c[0] - pr) ** 2 + (c[1] - pc) ** 2
        if d < best_d:
            best_d = d
            best = c
    return best
