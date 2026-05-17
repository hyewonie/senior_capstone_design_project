"""
Physical output devices for Envisioning Play.

This module defines the abstract device layer (``TactileGrid``, ``HapticWristband``,
``Speaker``) plus stub implementations that just print every call. Real drivers
— whether they bit-bang GPIO on a Raspberry Pi, talk to an Arduino over serial,
or push BLE characteristics from a Mac — subclass the abstract bases and pass
instances into ``HardwareController(...)``.

Plan
----
**TactileGrid** — Matrix of actuators (e.g. solenoids, braille cells, or
vibration motors) aligned to the Sorry! board grid. Responsibilities: represent
pawn/safe/home/slide highlights, refresh layout on turn changes. Transport may be
GPIO bit-bang, I2C/SPI expanders, or a dedicated driver board.

**HapticWristband** — Wearable vibrotactile feedback (PWM motor(s) or ERM/LRA).
Responsibilities: discrete pulses for "your turn", ``set_deck_guidance_distance`` during
``START_TURN`` (hand→deck px for intensity mapping), proximity during MOVE_EXEC (future),
distinct patterns per ``HardwareEvent`` payload.

**Speaker** — Speech or earcons for card values, opponent moves, game over.
Responsibilities: queue or block on short phrases; optional espeak/piper subprocess
or pygame mixer on Pi.

Stage A wiring
--------------
Every per-tick stream now flows through ``ingest(snap: BoardSnapshot)`` on the
tactile grid and wristband. Speaker remains discrete-event only (no per-tick
ingest). All stub methods print ``[Class.method] key=value`` lines so an operator
can watch the complete hardware-API trace during headless testing.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, TYPE_CHECKING

if TYPE_CHECKING:
    from hardware import BoardSnapshot  # noqa: F401 — forward reference for typing

Cell = Tuple[int, int]
PawnLayoutItem = Dict[str, Any]

INGEST_HEARTBEAT_TICKS = 40  # ≈ every 5 s at 8 fps even when nothing changes


# --------------------------------------------------------------------------- #
# Tactile grid
# --------------------------------------------------------------------------- #
class TactileGrid(ABC):
    """Abstract tactile display over the board grid (typically 16×16 logical cells)."""

    def __init__(self, rows: int = 16, cols: int = 16) -> None:
        self.rows = rows
        self.cols = cols

    @abstractmethod
    def reset(self) -> None:
        """Power-on / session reset: all cells off."""

    @abstractmethod
    def clear(self) -> None:
        """Clear active feedback without full hardware re-init."""

    @abstractmethod
    def set_cell(self, row: int, col: int, active: bool) -> None:
        """Drive a single cell (within ``rows`` × ``cols``)."""

    @abstractmethod
    def set_cells(self, cells: Iterable[Cell], active: bool = True) -> None:
        """Activate or deactivate a set of grid coordinates."""

    @abstractmethod
    def show_pawn_positions(
        self,
        green: Sequence[Cell],
        *,
        opponents: Optional[dict[str, Sequence[Cell]]] = None,
    ) -> None:
        """Update tactile map to reflect pawn positions (user + optional colors)."""

    @abstractmethod
    def update_grid(self, full_layout: Sequence[PawnLayoutItem]) -> None:
        """Full board: each item has color, actual_coord (row,col), property (START/HOME/...)."""

    @abstractmethod
    def display_valid_pawns(
        self,
        valid_indices: Sequence[int],
        destinations: Sequence[Cell],
    ) -> None:
        """Highlight green pawns that have at least one legal move and optional destinations."""

    def ingest(self, snap: "BoardSnapshot") -> None:
        """Per-tick streamed snapshot. Real drivers diff against previous state and
        rewrite only changed solenoids. Default no-op."""
        pass

    def process_event(self, payload: Any) -> None:
        """Handle FSM tactile payloads: e.g. ``\"pawns_update\"``."""
        if payload == "pawns_update":
            self.on_pawns_changed()
        else:
            self.on_unknown_tactile(payload)

    def on_pawns_changed(self) -> None:
        """Override for structured updates when vision provides new positions."""
        pass

    def on_unknown_tactile(self, payload: Any) -> None:
        pass


class TactileGridStub(TactileGrid):
    """Default stub: prints every API call; ingest prints on change + heartbeat."""

    def __init__(self) -> None:
        super().__init__()
        self._ingest_tick: int = 0
        self._last_ingest_key: Any = None

    def reset(self) -> None:
        print("[TactileGrid.reset]")

    def clear(self) -> None:
        print("[TactileGrid.clear]")

    def set_cell(self, row: int, col: int, active: bool) -> None:
        print(f"[TactileGrid.set_cell] row={row} col={col} active={active}")

    def set_cells(self, cells: Iterable[Cell], active: bool = True) -> None:
        cells_list = list(cells)
        print(f"[TactileGrid.set_cells] n={len(cells_list)} active={active} cells={cells_list}")

    def show_pawn_positions(
        self,
        green: Sequence[Cell],
        *,
        opponents: Optional[dict[str, Sequence[Cell]]] = None,
    ) -> None:
        print(
            f"[TactileGrid.show_pawn_positions] green={list(green)} opponents={opponents}"
        )

    def update_grid(self, full_layout: Sequence[PawnLayoutItem]) -> None:
        layout = list(full_layout)
        print(f"[TactileGrid.update_grid] n={len(layout)} layout={layout}")

    def display_valid_pawns(
        self,
        valid_indices: Sequence[int],
        destinations: Sequence[Cell],
    ) -> None:
        print(
            f"[TactileGrid.display_valid_pawns] "
            f"indices={list(valid_indices)} destinations={list(destinations)}"
        )

    def ingest(self, snap: "BoardSnapshot") -> None:
        self._ingest_tick += 1
        key = _snapshot_render_key(snap)
        heartbeat = (self._ingest_tick % INGEST_HEARTBEAT_TICKS) == 0
        if key != self._last_ingest_key or heartbeat:
            tag = "change" if key != self._last_ingest_key else "heartbeat"
            print(
                f"[TactileGrid.ingest] ({tag} tick={self._ingest_tick}) "
                f"phase={snap.phase} "
                f"pawns_g={list(snap.pawns.get('green', ()))} "
                f"pawns_r={list(snap.pawns.get('red', ()))} "
                f"pawns_y={list(snap.pawns.get('yellow', ()))} "
                f"pawns_b={list(snap.pawns.get('blue', ()))} "
                f"hand_target={snap.hand_guide_target_cell}"
            )
            self._last_ingest_key = key

    def on_pawns_changed(self) -> None:
        print("[TactileGrid.on_pawns_changed]")


# --------------------------------------------------------------------------- #
# Haptic wristband
# --------------------------------------------------------------------------- #
class HapticWristband(ABC):
    """Abstract haptic motor(s) on the user wristband."""

    @abstractmethod
    def stop(self) -> None:
        """Stop all ongoing vibration."""

    @abstractmethod
    def pulse(self, duration_ms: int = 120, intensity: float = 0.6) -> None:
        """Single pulse; ``intensity`` in ``[0, 1]`` (driver-defined)."""

    @abstractmethod
    def play_pattern(self, name: str) -> None:
        """
        Named patterns for FSM cues: ``your_turn``, ``hand_center``, ``game_over``,
        ``proximity`` (future), etc.
        """

    @abstractmethod
    def set_proximity_intensity(self, level: float) -> None:
        """Continuous guidance during MOVE_EXEC / slide (0 = off, 1 = max)."""

    @abstractmethod
    def set_deck_guidance_distance(self, distance_px: Optional[float]) -> None:
        """
        During ``START_TURN``: distance in pixels from ``player_hand`` (the instance
        nearest ``wristband``) to ``card_deck``. A Pi driver maps this to motor PWM
        intensity (closer → stronger). Use ``None`` when either hand, wristband, or
        deck is not detected, or when guidance should stop.
        """

    @abstractmethod
    def guide_card_deck(self, active: bool) -> None:
        """Vibration pattern nudging the user toward the draw pile."""

    @abstractmethod
    def resolve_sorry(self) -> None:
        """Cue for Sorry! card resolution flow."""

    @abstractmethod
    def hand_guide(
        self,
        pawn_index: int,
        dest_cell: Cell,
        *,
        active: bool = True,
    ) -> None:
        """Guide hand toward a pawn / destination square."""

    def ingest(self, snap: "BoardSnapshot") -> None:
        """Per-tick streamed snapshot. Real BLE driver encodes a POSE frame and
        writes it (or drops it, latest-wins) to the wristband. Default no-op."""
        pass

    def set_haptic_state(self, state: Any) -> None:
        """Per-tick haptic state push (``HapticState`` from guide_hand). The
        real BLE driver maps ``state.duty`` / ``state.stage`` to a single-byte
        wire value and writes it to the GATT characteristic. Default no-op
        so stubs and headless tests don't have to care."""
        pass

    def process_event(self, payload: Any) -> None:
        if isinstance(payload, str):
            self.play_pattern(payload)
        else:
            self.play_pattern(str(payload))


class HapticWristbandStub(HapticWristband):
    """Default stub: prints every call; deck guidance and ingest are change-based to reduce spam."""

    def __init__(self) -> None:
        self._last_deck_guidance_px: Optional[float] = None
        self._guide_deck: bool = False
        self._last_ingest_key: Any = None
        self._ingest_tick: int = 0

    def stop(self) -> None:
        print("[HapticWristband.stop]")
        self._last_deck_guidance_px = None
        self._guide_deck = False

    def pulse(self, duration_ms: int = 120, intensity: float = 0.6) -> None:
        print(
            f"[HapticWristband.pulse] duration_ms={duration_ms} "
            f"intensity={intensity:.2f}"
        )

    def play_pattern(self, name: str) -> None:
        print(f"[HapticWristband.play_pattern] name={name!r}")

    def set_proximity_intensity(self, level: float) -> None:
        print(f"[HapticWristband.set_proximity_intensity] level={level:.2f}")

    def guide_card_deck(self, active: bool) -> None:
        if active != self._guide_deck:
            print(f"[HapticWristband.guide_card_deck] active={active}")
        self._guide_deck = active

    def resolve_sorry(self) -> None:
        print("[HapticWristband.resolve_sorry]")

    def hand_guide(
        self,
        pawn_index: int,
        dest_cell: Cell,
        *,
        active: bool = True,
    ) -> None:
        print(
            f"[HapticWristband.hand_guide] pawn={pawn_index} "
            f"dest={dest_cell} active={active}"
        )

    def set_deck_guidance_distance(self, distance_px: Optional[float]) -> None:
        if distance_px is None:
            if self._last_deck_guidance_px is not None:
                print("[HapticWristband.set_deck_guidance_distance] distance=None (off)")
            self._last_deck_guidance_px = None
            return
        prev = self._last_deck_guidance_px
        if prev is None or abs(distance_px - prev) >= 5.0:
            print(
                f"[HapticWristband.set_deck_guidance_distance] "
                f"distance={distance_px:.1f}px"
            )
        self._last_deck_guidance_px = distance_px

    def ingest(self, snap: "BoardSnapshot") -> None:
        self._ingest_tick += 1
        key = _snapshot_pose_key(snap)
        heartbeat = (self._ingest_tick % INGEST_HEARTBEAT_TICKS) == 0
        if key != self._last_ingest_key or heartbeat:
            tag = "change" if key != self._last_ingest_key else "heartbeat"
            hand = _fmt_xy(snap.hand_px)
            wrist = _fmt_xy(snap.wristband_px)
            deck = _fmt_xy(snap.deck_px)
            dist = "None" if snap.deck_guidance_px is None else f"{snap.deck_guidance_px:.0f}px"
            print(
                f"[HapticWristband.ingest] ({tag} tick={self._ingest_tick}) "
                f"phase={snap.phase} hand={hand} wrist={wrist} "
                f"deck={deck} deck_dist={dist} "
                f"target_pawn={snap.hand_guide_target_pawn} "
                f"target_cell={snap.hand_guide_target_cell}"
            )
            self._last_ingest_key = key


# --------------------------------------------------------------------------- #
# Speaker
# --------------------------------------------------------------------------- #
class Speaker(ABC):
    """Abstract speech / audio output. Discrete-event only; no per-tick ingest."""

    @abstractmethod
    def speak(self, text: str, *, block: bool = True) -> None:
        """Speak a phrase (TTS or prerecorded)."""

    @abstractmethod
    def stop(self) -> None:
        """Interrupt current playback."""

    @abstractmethod
    def announce_start_turn(self) -> None:
        """User's turn begins."""

    @abstractmethod
    def announce_turn_complete(self) -> None:
        """Move committed; return to waiting."""

    @abstractmethod
    def announce_card(self, card_name: Optional[str], card_value: Any) -> None:
        """Face-up card name (e.g. card_5) and/or numeric/sorry value."""

    @abstractmethod
    def announce_legal_moves(self, count: int) -> None:
        """How many legal moves the player has this turn (0..4)."""

    @abstractmethod
    def announce_guiding_pawn(self, slot: int) -> None:
        """Selection has committed to pawn slot ``slot`` (0..3); start guiding to it."""

    @abstractmethod
    def announce_game_won(self) -> None:
        """All four green pawns are home; the player has won."""

    @abstractmethod
    def announce_game_lost(self, winner_color: str) -> None:
        """An opponent landed all four of their pawns home — the player
        has lost. ``winner_color`` is one of ``red`` / ``blue`` / ``yellow``."""

    def process_event(self, payload: Any) -> None:
        if isinstance(payload, str):
            self.speak(payload)
        else:
            self.speak(str(payload))


class SpeakerStub(Speaker):
    """Default stub: prints every call."""

    def speak(self, text: str, *, block: bool = True) -> None:
        print(f"[Speaker.speak] text={text!r} block={block}")

    def announce_start_turn(self) -> None:
        print("[Speaker.announce_start_turn]")

    def announce_turn_complete(self) -> None:
        print("[Speaker.announce_turn_complete]")

    def announce_card(self, card_name: Optional[str], card_value: Any) -> None:
        print(
            f"[Speaker.announce_card] name={card_name!r} value={card_value!r}"
        )

    def announce_legal_moves(self, count: int) -> None:
        print(f"[Speaker.announce_legal_moves] count={count}")

    def announce_guiding_pawn(self, slot: int) -> None:
        print(f"[Speaker.announce_guiding_pawn] slot={slot}")

    def announce_game_won(self) -> None:
        print("[Speaker.announce_game_won]")

    def announce_game_lost(self, winner_color: str) -> None:
        print(f"[Speaker.announce_game_lost] winner={winner_color}")

    def stop(self) -> None:
        print("[Speaker.stop]")


# --------------------------------------------------------------------------- #
# Snapshot diff keys (internal)
# --------------------------------------------------------------------------- #
def _fmt_xy(pt: Optional[Tuple[float, float]]) -> str:
    if pt is None:
        return "None"
    return f"({pt[0]:.0f},{pt[1]:.0f})"


def _snapshot_render_key(snap: "BoardSnapshot") -> Tuple[Any, ...]:
    """What the tactile grid cares about: phase + all pawn cells + active target."""
    return (
        snap.phase,
        snap.pawns.get("green"),
        snap.pawns.get("red"),
        snap.pawns.get("yellow"),
        snap.pawns.get("blue"),
        snap.hand_guide_target_cell,
    )


def _snapshot_pose_key(snap: "BoardSnapshot") -> Tuple[Any, ...]:
    """What the wristband cares about: quantized hand/wrist/deck pose + phase + target.

    Quantization keeps the stub from printing on every sub-pixel jitter while
    still emitting lines when the hand actually moves ≥ 10 px.
    """

    def _q(p: Optional[Tuple[float, float]]) -> Optional[Tuple[int, int]]:
        if p is None:
            return None
        return (int(p[0] // 10) * 10, int(p[1] // 10) * 10)

    dq = None if snap.deck_guidance_px is None else int(snap.deck_guidance_px // 10) * 10
    return (
        snap.phase,
        _q(snap.hand_px),
        _q(snap.wristband_px),
        _q(snap.deck_px),
        dq,
        snap.hand_guide_target_cell,
        snap.hand_guide_target_pawn,
    )
