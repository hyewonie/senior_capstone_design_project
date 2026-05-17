"""Routes ``HardwareEvent`` streams to tactile grid, haptic wristband, and speaker.

Stage A: adds ``BoardSnapshot`` — a frozen per-tick view of world state — and
routes it to ``TactileGrid.ingest()`` and ``HapticWristband.ingest()`` on every
downsampled camera tick. Speaker remains discrete-event only.

Every call into this module prints a ``[HardwareController.method]`` line so
the stub-driven bring-up can be verified end-to-end from the console.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

from hardware_devices import (
    HapticWristband,
    HapticWristbandStub,
    PawnLayoutItem,
    Speaker,
    SpeakerStub,
    TactileGrid,
    TactileGridStub,
)

__all__ = [
    "BoardSnapshot",
    "HardwareEvent",
    "HardwareController",
    "PawnLayoutItem",
    "TactileGrid",
    "TactileGridStub",
    "HapticWristband",
    "HapticWristbandStub",
    "Speaker",
    "SpeakerStub",
]

Cell = Tuple[int, int]
PawnsByColor = Dict[str, Tuple[Optional[Cell], Optional[Cell], Optional[Cell], Optional[Cell]]]

_PAWN_COLORS: Tuple[str, ...] = ("green", "red", "yellow", "blue")


# --------------------------------------------------------------------------- #
# BoardSnapshot — the single per-tick object streamed to tactile + wristband
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class BoardSnapshot:
    """Immutable per-tick view of world state streamed to tactile + wristband.

    Built inside ``HardwareController.push_frame`` from ``vision_data`` +
    stabilized ``pawn_layout`` + a small ``fsm_hint`` dict from ``DemoFSM``.
    """

    phase: str
    """Current FSM phase name, e.g. ``WAIT`` / ``HAND_GUIDE``. ``UNKNOWN`` if the
    FSM forgot to supply an ``fsm_hint``."""

    tick_monotonic: float
    """``time.monotonic()`` when the snapshot was built."""

    pawns: PawnsByColor
    """Per-color 4-tuple of stabilized grid cells; missing slots are ``None``."""

    hand_px: Optional[Tuple[float, float]]
    """Pixel center of the player_hand nearest the wristband (for motor distance modulation)."""

    wristband_px: Optional[Tuple[float, float]]
    """Pixel center of the detected wristband, or ``None``."""

    deck_px: Optional[Tuple[float, float]]
    """Pixel center of the card_deck, or ``None``."""

    deck_guidance_px: Optional[float]
    """Pixel distance hand→deck (from vision_utils). ``None`` when either is missing."""

    hand_guide_target_cell: Optional[Cell]
    """Destination grid cell during HAND_GUIDE, else ``None``."""

    hand_guide_target_pawn: Optional[int]
    """Chosen green pawn index during HAND_GUIDE, else ``None``."""

    card_name: Optional[str]
    """Stabilized YOLO class name of the flipped card, e.g. ``card_5``."""

    card_value: Any
    """Normalized card value — int 1..12 or ``"sorry"`` or ``None``."""

    hand_on_board: bool
    """Hand bbox center lies inside the SIFT-detected board quad."""

    hand_covers_deck: bool
    """Either the deck disappeared or hand bbox IoU with deck bbox ≥ 5 %."""


@dataclass
class HardwareEvent:
    kind: str
    """haptic | tts | tactile"""
    payload: Any = None


# --------------------------------------------------------------------------- #
# Snapshot builder helpers
# --------------------------------------------------------------------------- #
def _pawns_from_layout(
    layout: Sequence[PawnLayoutItem],
) -> PawnsByColor:
    """Project the flat ``snapshot_layout`` list into a per-color 4-slot tuple."""
    buckets: Dict[str, List[Optional[Cell]]] = {c: [None, None, None, None] for c in _PAWN_COLORS}
    for item in layout:
        color = item.get("color")
        slot = item.get("slot")
        cell = item.get("actual_coord")
        if color in buckets and isinstance(slot, int) and 0 <= slot < 4:
            if isinstance(cell, (tuple, list)) and len(cell) == 2:
                buckets[color][slot] = (int(cell[0]), int(cell[1]))
    return {c: tuple(v) for c, v in buckets.items()}  # type: ignore[return-value]


def _as_xy(p: Any) -> Optional[Tuple[float, float]]:
    if p is None:
        return None
    try:
        return (float(p[0]), float(p[1]))
    except (TypeError, ValueError, IndexError):
        return None


def _as_cell(c: Any) -> Optional[Cell]:
    if c is None:
        return None
    if isinstance(c, (tuple, list)) and len(c) == 2:
        try:
            return (int(c[0]), int(c[1]))
        except (TypeError, ValueError):
            return None
    return None


def _as_float(v: Any) -> Optional[float]:
    if v is None:
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


# --------------------------------------------------------------------------- #
# HardwareController — the only thing the FSM/main loop touches
# --------------------------------------------------------------------------- #
class HardwareController:
    """
    Dispatches events to device layers. Pass custom ``TactileGrid`` /
    ``HapticWristband`` / ``Speaker`` implementations for Pi hardware.

    Stage A: ``push_frame`` now builds a ``BoardSnapshot`` from per-tick
    ``vision_data`` + ``pawn_layout`` + ``fsm_hint`` and fans it out to
    ``tactile.ingest(snap)`` and ``wristband.ingest(snap)``.
    """

    def __init__(
        self,
        *,
        tactile: Optional[TactileGrid] = None,
        wristband: Optional[HapticWristband] = None,
        speaker: Optional[Speaker] = None,
    ) -> None:
        print("[HardwareController.__init__]")
        self.tactile: TactileGrid = tactile or TactileGridStub()
        self.wristband: HapticWristband = wristband or HapticWristbandStub()
        self.speaker: Speaker = speaker or SpeakerStub()

    def execute(self, events: List[HardwareEvent]) -> None:
        for ev in events:
            print(
                f"[HardwareController.execute] kind={ev.kind!r} "
                f"payload={ev.payload!r}"
            )
            if ev.kind == "tts":
                self.speaker.process_event(ev.payload)
            elif ev.kind == "haptic":
                self.wristband.process_event(ev.payload)
            elif ev.kind == "tactile":
                self.tactile.process_event(ev.payload)
            else:
                print(
                    f"[HardwareController.execute] unknown kind={ev.kind!r} "
                    f"payload={ev.payload!r}"
                )

    def push_frame(
        self,
        vision_data: Dict[str, Any],
        pawn_layout: Sequence[PawnLayoutItem],
        *,
        fsm_hint: Optional[Dict[str, Any]] = None,
    ) -> BoardSnapshot:
        """Per downsampled tick: build a ``BoardSnapshot`` and stream it to the
        tactile grid and wristband.

        The speaker receives only discrete events (``announce_*`` / ``speak``),
        not per-tick snapshots — it has nothing to render continuously.

        Returns the snapshot so callers (tests, debug overlay) can inspect it.
        """
        snap = self._build_snapshot(vision_data, pawn_layout, fsm_hint)
        self.tactile.ingest(snap)
        self.wristband.ingest(snap)
        return snap

    def _build_snapshot(
        self,
        vision_data: Dict[str, Any],
        pawn_layout: Sequence[PawnLayoutItem],
        fsm_hint: Optional[Dict[str, Any]],
    ) -> BoardSnapshot:
        hint = fsm_hint or {}
        return BoardSnapshot(
            phase=str(hint.get("phase") or "UNKNOWN"),
            tick_monotonic=time.monotonic(),
            pawns=_pawns_from_layout(pawn_layout),
            hand_px=_as_xy(vision_data.get("hand")),
            wristband_px=_as_xy(vision_data.get("wristband_px")),
            deck_px=_as_xy(vision_data.get("deck_guidance_deck_px")),
            deck_guidance_px=_as_float(vision_data.get("deck_guidance_distance_px")),
            hand_guide_target_cell=_as_cell(hint.get("hand_guide_target_cell")),
            hand_guide_target_pawn=hint.get("hand_guide_target_pawn"),
            card_name=vision_data.get("stable_card_name"),
            card_value=vision_data.get("card_value"),
            hand_on_board=bool(vision_data.get("hand_on_board")),
            hand_covers_deck=bool(vision_data.get("hand_covers_deck")),
        )

    def cleanup(self) -> None:
        print("[HardwareController.cleanup]")
        self.wristband.stop()
        self.speaker.stop()
        self.tactile.clear()
