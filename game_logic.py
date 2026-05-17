"""Sorry! demo FSM: Wait → Turn → Find deck → Draw → Move (Pi vision + hardware APIs)."""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Set, Tuple

from guide_hand import (
    GuideHandFSM,
    GuideSubPhase,
    HapticState,
    ProximityHapticGuide,
    cell_center_to_live_px,
    compute_board_radius_px,
)
from hardware import HardwareController
from sorry_rules import (
    BoardState,
    Cell,
    apply_move,
    enumerate_legal_green_moves,
    needs_sorry_resolution,
    opponent_won_color,
)
from temporal_pawn import CombinedPawnStabilizer, PAWN_COLOR_ORDER
from vision_utils import VisionModels, classify_pawn_cell

WRISTBAND_LOST_SEC = 10.0
PAWN_LAYOUT_CHECK_SEC = 3.0
DECK_COVER_FRAMES = 60
NO_CARD_FRAMES = 60

# --- Interactive pawn selection / pickup tunables ---
# Hand must travel > this fraction of the board radius from the center
# before a chosen pawn is committed. Anything inside this is "still
# choosing" — no haptic, no commitment.
SELECT_DEADBAND_RATIO = 0.25
# Number of consecutive frames the hand must be outside the deadband
# before the system locks onto the closest legal pawn (debounces the
# threshold crossing).
SELECT_COMMIT_FRAMES = 3
# Pickup detection is a two-stage state machine. Stage 1 (ARM): hand
# has dwelled at the chosen pawn's origin cell for this many frames,
# confirming the player has reached it. Stage 2 (LIFT): after arming,
# the hand must move *away* from the origin cell AND no green pawn
# can be detected at the origin cell, both for ``PICKUP_LIFT_FRAMES``
# consecutive frames, before pickup is committed and we advance to
# MOVE_TO_DESTINATION. Combining "hand left" + "pawn missing" filters
# out a hover that doesn't lift, an occlusion that isn't a grab, and
# a quick put-down-and-grab-again wobble.
PICKUP_HOVER_FRAMES = 5      # legacy; the arm gate has been removed
PICKUP_LIFT_FRAMES = 12      # ≈480ms at 25 FPS — long enough to filter
                              # typical 1–2 frame YOLO flicker without
                              # any arm gate, short enough to feel
                              # responsive on a real pickup
# Pixel threshold for "hand is at this grid cell": fraction of the
# board radius from the cell's projected center.
HAND_NEAR_CELL_RATIO = 0.15
# Drop-off is declared once a green pawn has been detected at exactly
# the destination cell for this many consecutive frames. This is a
# direct YOLO observation, independent of the pawn stabilizer's
# slot-rebinding heuristics — so it doesn't matter whether the
# stabilizer thinks the pawn at the destination is "slot pi" or a new
# detection; if green is there for long enough, the move is done.
DROP_OFF_FRAMES = 8
# --- Wrong-destination recovery ---
# After the pickup is confirmed, the player has this many seconds to
# place the pawn at the destination before a stall warning fires. The
# 8-stage haptic continues to guide them, the FSM stays in
# MOVE_TO_DESTINATION, and ``_pickup_time`` is reset so the next stall
# is measured from the warning, not from pickup.
STALL_TIMEOUT_SEC = 8.0
# Repeat warnings (stall or wrong-cell) no more often than this so the
# speaker doesn't spam the player while they're already correcting.
WARNING_REPEAT_SEC = 5.0
# How long a green pawn must remain at a single unexpected cell (i.e.
# not the destination and not any other stationary pawn's locked cell)
# before we declare a wrong-cell drop. The previous frame-count gate
# (~240ms) fired while the player was still in motion, so we require
# real settling time. Resets if the unexpected cell changes (player is
# still moving) or disappears (pawn is back in their hand).
WRONG_DROP_SEC = 7.0


class DemoPhase(Enum):
    WAIT = 0
    TURN_START = 1
    FIND_DECK = 2
    AFTER_DRAW = 3
    HAND_GUIDE = 4


def _hand_in_bbox(
    hand: Optional[Tuple[float, float]],
    bbox: Optional[Tuple[float, float, float, float]],
    margin: float = 12.0,
) -> bool:
    if hand is None or bbox is None:
        return False
    x1, y1, x2, y2 = bbox
    x1, y1, x2, y2 = x1 - margin, y1 - margin, x2 + margin, y2 + margin
    hx, hy = hand
    return x1 <= hx <= x2 and y1 <= hy <= y2


def _green_pawn_at_cell(vision_data: Dict[str, Any], cell: Optional[Cell]) -> bool:
    """Return True iff a green pawn detection has actual_coord == cell
    in the current frame's raw observations. Strict cell match — no
    fallback to other green pawns. Used to detect (a) pickup (the chosen
    pawn no longer present at its origin cell) and (b) drop-off (a green
    pawn appearing at the destination cell), independently of the pawn
    stabilizer's per-slot commit logic."""
    if cell is None:
        return False
    raw = vision_data.get("pawn_observations_raw") or []
    for item in raw:
        if item.get("color") == "green" and item.get("actual_coord") == cell:
            return True
    return False


def _hand_near_cell_px(
    hand: Optional[Tuple[float, float]],
    cell: Optional[Cell],
    homography: Any,
    ref_w: int,
    ref_h: int,
    threshold_px: float,
) -> bool:
    """Return True iff the hand is within threshold_px of the cell's
    projected center. Uses the homography (stable across frames), not
    YOLO bboxes, so the check works during occlusion."""
    if hand is None or cell is None or homography is None:
        return False
    cell_px = cell_center_to_live_px(cell, homography, ref_w, ref_h)
    if cell_px is None:
        return False
    return math.hypot(hand[0] - cell_px[0], hand[1] - cell_px[1]) < threshold_px


def _strict_green_bbox_at_cell(
    vision_data: Dict[str, Any],
    committed: Optional[Cell],
) -> Optional[Tuple[float, float, float, float]]:
    """Return the bbox of the green pawn whose actual_coord is
    exactly committed this frame, or None if no such detection
    exists.
    """
    if committed is None:
        return None
    raw = vision_data.get("pawn_observations_raw") or []
    for item in raw:
        if item.get("color") != "green":
            continue
        if item.get("actual_coord") != committed:
            continue
        bb = item.get("bbox")
        if isinstance(bb, tuple) and len(bb) == 4:
            return bb
    return None


def _projected_cell_bbox(
    cell: Optional[Cell],
    homography: Any,
    ref_w: int,
    ref_h: int,
    half_size_px: float,
) -> Optional[Tuple[float, float, float, float]]:
    """Synthesize a square bbox centered on the projected cell: used
    by the legal-moves halo renderer to draw a placeholder around an
    occluded pawn so the player still sees its highlight in the debug
    view."""
    if cell is None or homography is None:
        return None
    px = cell_center_to_live_px(cell, homography, ref_w, ref_h)
    if px is None:
        return None
    half = max(half_size_px, 4.0)
    cx, cy = px
    return (cx - half, cy - half, cx + half, cy + half)


@dataclass
class DemoFSM:
    phase: DemoPhase = DemoPhase.WAIT
    board: BoardState = field(default_factory=BoardState)
    pawn_stab: CombinedPawnStabilizer = field(default_factory=CombinedPawnStabilizer)
    _models: Optional[Any] = None

    _wrist_absent_since: Optional[float] = None
    _last_layout_check_time: float = 0.0
    _last_pawn_sig: Optional[Tuple[Any, ...]] = None
    _deck_cover_streak: int = 0
    _post_deck_no_card_frames: int = 0
    _deck_found: bool = False
    # True the moment the player first obscures the card deck (covers
    # with hand or causes the deck detection to disappear). Used to
    # gate the "accept new card" path so we don't treat a stale card
    # already on the table as a fresh draw — but the gate releases
    # after a single frame of contact, not the 60-frame dwell that
    # _deck_found requires. Cleared by reset_session and at TURN_START.
    _deck_was_obscured: bool = False
    _turn_announced: bool = False
    _active_card: Any = None
    _legal_moves: List[Tuple[int, Cell]] = field(default_factory=list)
    _chosen_pawn: int = 0
    _chosen_dest: Optional[Cell] = None
    _hand_guide_paused: bool = False
    _dest_stable_frames: int = 0
    # Interactive pawn selection state. ``_selection_committed`` flips
    # to True once the player's hand has moved outside the deadband
    # and the system has latched onto the closest legal pawn.
    _selection_committed: bool = False
    _select_outside_frames: int = 0
    # Pickup is a two-stage detector. Stage 1 (ARM): increment
    # ``_acquire_hover_frames`` while the hand is at the chosen pawn's
    # origin cell. After ``PICKUP_HOVER_FRAMES`` flips ``_pickup_armed``
    # to True. Stage 2 (LIFT): once armed, increment
    # ``_pickup_lift_frames`` while the hand has moved away AND no
    # green pawn is detected at the origin cell. After
    # ``PICKUP_LIFT_FRAMES`` we declare pickup. If the pawn reappears
    # at origin while armed, the detector disarms (player put it back).
    _acquire_hover_frames: int = 0
    _pickup_armed: bool = False
    _pickup_lift_frames: int = 0
    # Wrong-destination recovery state. ``_pickup_time`` is set to
    # ``time.monotonic()`` when pickup is confirmed; the stall timer
    # ticks against it. ``_wrong_drop_cell`` + ``_wrong_drop_started``
    # gate the "green pawn at unexpected cell" detector by *time*: a
    # warning fires only after the same wrong cell has been seen
    # continuously for ``WRONG_DROP_SEC`` seconds (i.e., the pawn has
    # actually settled there, not just passed through during transit).
    # ``_last_wrong_warning_time`` throttles repeated speaker warnings.
    _pickup_time: Optional[float] = None
    _wrong_drop_cell: Optional[Cell] = None
    _wrong_drop_started: Optional[float] = None
    _last_wrong_warning_time: Optional[float] = None
    # Opponent-win detection: once an opponent (red/blue/yellow) lands
    # all four of their pawns home, ``_loss_announced`` flips True so
    # the announcement plays exactly once and the FSM refuses to start
    # a new turn (TURN_START is gated). Cleared by ``reset_session``,
    # which fires either on the wristband-lost watchdog or on a fresh
    # game start.
    _loss_announced: bool = False
    # After "no valid moves" resets the session, block the next
    # WAIT→TURN_START transition until the player physically lifts
    # their hand off the board. Without this, the same physical card
    # still face-up + the same hand still on the board re-trigger
    # FIND_DECK → AFTER_DRAW → "no valid moves" in a tight loop, which
    # the speaker queue then plays out repeatedly.
    _require_hand_off: bool = False
    # ``announce_start_turn`` ("It's your turn. Move toward the deck...")
    # plays once per *session*, not once per turn. After the first turn
    # the player is engaged and re-narrating the prompt every WAIT →
    # TURN_START transition is just noise. The flag stays True through
    # ``reset_session`` (turn completion / no-valid-moves) and only
    # clears on the wristband-lost full-reset path, which is the
    # natural "new game" signal.
    _intro_announced: bool = False
    # Snapshot of whatever card name the stabilizer had committed at
    # the moment we entered TURN_START. FIND_DECK only accepts a
    # draw whose name *differs* from this snapshot — that way a
    # face-up card left on the table from the previous turn (or one
    # accidentally flipped during WAIT) is rejected, and only a card
    # the player physically flips during *this* turn becomes the
    # active card. Cleared on reset_session.
    _card_at_turn_start: Optional[str] = None
    # Frozen snapshot of the four green pawns' committed cells, taken
    # at HAND_GUIDE entry. Throughout HAND_GUIDE the haptic guide,
    # pickup detector, legal-moves halo, and wrong-drop detector all
    # consult this dict instead of the live ``pawn_stab`` commits — so
    # the chosen pawn's projected target stays stable even when the
    # stabilizer drops the slot during occlusion. Cleared by
    # ``reset_session``; no in-turn transitions (the chosen pawn's
    # actual movement is irrelevant once we're in MOVE_TO_DESTINATION,
    # since the haptic targets the destination cell).
    _locked_green_cells: Dict[int, Cell] = field(default_factory=dict)
    _guide: GuideHandFSM = field(default_factory=GuideHandFSM)
    _deck_guide: ProximityHapticGuide = field(
        default_factory=lambda: ProximityHapticGuide(label="FIND_DECK")
    )

    def reset_session(
        self,
        models: VisionModels,
        hw: Optional[HardwareController] = None,
    ) -> None:
        """Return to WAIT. When hw is supplied, also silences the wristband
        (stops guide_card_deck / hand_guide / deck-distance intensity)."""
        self.phase = DemoPhase.WAIT
        self.board = BoardState()
        self.pawn_stab.reset()
        # NOTE: do NOT reset ``models.stabilizer`` here. The card
        # stabilizer's commit must persist across turn boundaries so
        # ``_run_turn_start`` can snapshot it into
        # ``_card_at_turn_start`` and reject a stale leftover card as
        # this turn's draw. The full reset only happens in the
        # wristband-lost watchdog path (long player absence).
        self._wrist_absent_since = None
        self._last_layout_check_time = 0.0
        self._last_pawn_sig = None
        self._deck_cover_streak = 0
        self._post_deck_no_card_frames = 0
        self._deck_found = False
        self._deck_was_obscured = False
        self._turn_announced = False
        self._active_card = None
        self._legal_moves = []
        self._chosen_pawn = 0
        self._chosen_dest = None
        self._hand_guide_paused = False
        self._dest_stable_frames = 0
        self._selection_committed = False
        self._select_outside_frames = 0
        self._acquire_hover_frames = 0
        self._pickup_armed = False
        self._pickup_lift_frames = 0
        self._pickup_time = None
        self._wrong_drop_cell = None
        self._wrong_drop_started = None
        self._last_wrong_warning_time = None
        self._loss_announced = False
        self._require_hand_off = False
        self._card_at_turn_start = None
        self._locked_green_cells = {}
        self._guide.reset()
        self._deck_guide.reset()
        if hw is not None:
            hw.wristband.guide_card_deck(False)
            hw.wristband.hand_guide(0, (0, 0), active=False)
            hw.wristband.set_deck_guidance_distance(None)

    def _green_slot_cells(self) -> List[Optional[Cell]]:
        """Return the 4 green-pawn cells used by HAND_GUIDE-time logic.

        During HAND_GUIDE we read from _locked_green_cells (a
        snapshot taken at phase entry) so transient stabilizer drops
        during pickup occlusion don't blank out the haptic target. In
        every other phase we use the live pawn_stab commits so
        WAIT-time pawn movement is tracked normally.
        """
        if (
            self.phase == DemoPhase.HAND_GUIDE
            and self._locked_green_cells
        ):
            return [self._locked_green_cells.get(i) for i in range(4)]
        committed = list(self.pawn_stab.green.committed_cells())
        # Pad to 4 entries so callers can index 0..3 unconditionally.
        while len(committed) < 4:
            committed.append(None)
        return committed

    def _sync_board_from_green(self, layout: List[Dict[str, Any]]) -> None:
        cells: List[Cell] = []
        for it in layout:
            if it.get("color") != "green":
                continue
            ac = it.get("actual_coord")
            if isinstance(ac, (list, tuple)) and len(ac) == 2:
                cells.append((int(ac[0]), int(ac[1])))
        cells.sort()
        if len(cells) >= 4:
            self.board.user_pawns = cells[:4]

    def _sync_board_from_committed(self) -> None:
        """Refresh ``self.board.user_pawns`` from the pawn stabilizer's
        currently committed cells, slot-aligned. Slots that are
        uncommitted (``None``) keep their previous ``user_pawns`` value.

        Called at the top of ``_run_after_draw`` so the rules engine
        always enumerates legal moves against the *current* physical
        position. The WAIT-phase ``_sync_board_from_green`` only fires
        every ``PAWN_LAYOUT_CHECK_SEC`` (3 s) and only on a pawn-
        signature change, so a player who puts their hand on the board
        immediately after launch can race into AFTER_DRAW with the
        default ``BoardState`` start cells still in place — at which
        point a non-1/non-2 card looks like "no valid moves" even
        though the physical pawns are nowhere near start.
        """
        committed = list(self.pawn_stab.green.committed_cells())
        while len(committed) < 4:
            committed.append(None)
        new_cells = list(self.board.user_pawns)
        while len(new_cells) < 4:
            new_cells.append((1, 3))   # safe default in start zone
        committed_count = 0
        for i in range(4):
            c = committed[i]
            if c is not None:
                new_cells[i] = (int(c[0]), int(c[1]))
                committed_count += 1
        self.board.user_pawns = new_cells[:4]
        print(
            f"[GameFSM.sync] board.user_pawns = {self.board.user_pawns}  "
            f"(committed {committed_count}/4 from stabilizer)"
        )

    def _build_legal_moves_highlight(
        self, vision_data: Dict[str, Any]
    ) -> List[Dict[str, Any]]:
        """Resolve each ``(slot, dest_cell)`` legal move into a render-ready
        entry: ``{"slot", "pawn_bbox", "dest_cell"}``. The bbox is looked up
        from current-frame detections via ``_strict_green_bbox_at_cell``
        (with a homography-projected fallback when occluded) so a
        moving pawn is tracked across frames. Returns ``[]`` when we're
        not in a phase where legal moves apply (everything outside
        AFTER_DRAW / HAND_GUIDE), or when the FSM hasn't populated
        ``_legal_moves`` yet.
        """
        if self.phase not in (DemoPhase.AFTER_DRAW, DemoPhase.HAND_GUIDE):
            return []
        if not self._legal_moves:
            return []
        # During HAND_GUIDE, the legal-pawn halos render against the
        # locked snapshot so they don't drift with stabilizer flicker.
        # During AFTER_DRAW (one-tick transition) we use the live commits
        # since the lock hasn't been taken yet.
        committed = self._green_slot_cells()
        H = vision_data.get("homography")
        ref_w, ref_h = vision_data.get("ref_board_size") or (1, 1)
        ref_w_i, ref_h_i = int(ref_w), int(ref_h)
        board_quad = vision_data.get("board_quad_live")
        board_center_px = vision_data.get("board_center_px")
        board_radius_px = compute_board_radius_px(board_quad, board_center_px)
        # Half-cell-ish synthetic bbox size for the occluded fallback.
        half_size = board_radius_px * 0.045

        out: List[Dict[str, Any]] = []
        for slot, dest_cell in self._legal_moves:
            cell = committed[slot] if 0 <= slot < len(committed) else None
            bbox = _strict_green_bbox_at_cell(vision_data, cell)
            if bbox is None:
                # Pawn occluded — synthesize a placeholder bbox centered
                # on the projected cell so the halo still shows, just
                # in a stable spot rather than jumping to a different
                # green pawn.
                bbox = _projected_cell_bbox(cell, H, ref_w_i, ref_h_i, half_size)
                if bbox is None:
                    continue
            out.append(
                {
                    "slot": slot,
                    "pawn_bbox": tuple(float(v) for v in bbox),
                    "dest_cell": tuple(int(v) for v in dest_cell),
                }
            )
        return out

    def update(
        self,
        vision_data: Dict[str, Any],
        models: VisionModels,
        hw: HardwareController,
        now: float,
    ) -> None:
        self._models = models
        obs = vision_data.get("pawn_observations") or {}
        ig: Optional[Set[int]] = None
        if (
            self.phase == DemoPhase.HAND_GUIDE
            and not self._hand_guide_paused
            and self._selection_committed
        ):
            # Use the locked snapshot so an occluded chosen pawn keeps
            # producing a valid cell for the projected fallback below.
            committed = self._green_slot_cells()
            cell = (
                committed[self._chosen_pawn]
                if 0 <= self._chosen_pawn < len(committed)
                else None
            )
            # Strict bbox lookup: if the chosen pawn is occluded by the
            # hand, this returns None and we fall back to a
            # projected-cell distance check. The previous fallback to
            # "first green pawn" caused ``ig`` to be set based on a
            # *different* pawn's bbox, which could leak the chosen
            # slot's commitment to the wrong pawn.
            bbox = _strict_green_bbox_at_cell(vision_data, cell)
            hand = vision_data.get("hand")
            hand_at_chosen = False
            if bbox is not None:
                hand_at_chosen = _hand_in_bbox(hand, bbox)
            elif cell is not None and isinstance(hand, tuple):
                H = vision_data.get("homography")
                ref_w, ref_h = vision_data.get("ref_board_size") or (1, 1)
                board_quad = vision_data.get("board_quad_live")
                board_center_px = vision_data.get("board_center_px")
                board_radius_px = compute_board_radius_px(
                    board_quad, board_center_px
                )
                threshold = max(
                    board_radius_px * HAND_NEAR_CELL_RATIO, 1.0
                )
                hand_at_chosen = _hand_near_cell_px(
                    hand, cell, H, int(ref_w), int(ref_h), threshold
                )
            if hand_at_chosen:
                ig = {self._chosen_pawn}

        self.pawn_stab.update(obs, ignore_green_absence_slots=ig)
        layout = self.pawn_stab.snapshot_layout(classify_pawn_cell)
        vision_data["stabilized_pawn_layout"] = layout

        # Stream current snapshot to tactile + wristband every tick.
        # hand_guide_* are only meaningful during HAND_GUIDE; omit otherwise.
        hint: Dict[str, Any] = {
            "phase": self.phase.name,
            "hand_guide_target_pawn": (
                self._chosen_pawn if self.phase == DemoPhase.HAND_GUIDE else None
            ),
            "hand_guide_target_cell": (
                self._chosen_dest if self.phase == DemoPhase.HAND_GUIDE else None
            ),
            "active_card": self._active_card,
        }
        hw.push_frame(vision_data, layout, fsm_hint=hint)

        if not vision_data.get("wristband_present"):
            if self._wrist_absent_since is None:
                self._wrist_absent_since = now
            elif now - self._wrist_absent_since >= WRISTBAND_LOST_SEC:
                # Plan §7.4: clear the tactile grid so leftover pawn solenoids
                # don't stay energized while no one is wearing the wristband.
                hw.tactile.clear()
                self.reset_session(models, hw)
                # The watchdog firing means the player has actually
                # disengaged — this is a real "new game" boundary, so
                # re-arm the intro announcement for the next session.
                self._intro_announced = False
                # Card stabilizer is normally NOT reset by reset_session
                # (so its commit can carry across turn boundaries for the
                # leftover-card-rejection logic). On a real disengagement
                # though, drop everything and start fresh.
                if hasattr(models, "stabilizer"):
                    models.stabilizer.reset()
                # Also drop any cached wristband position so a fresh
                # re-engagement picks the hand based on the *new*
                # wristband detection, not the stale last-known one.
                if hasattr(models, "wrist_stab"):
                    models.wrist_stab.reset()
                if hasattr(models, "hand_stab"):
                    models.hand_stab.reset()
                return
        else:
            self._wrist_absent_since = None

        if self.phase == DemoPhase.WAIT:
            self._run_wait(vision_data, models, hw, now, layout)
        elif self.phase == DemoPhase.TURN_START:
            self._run_turn_start(vision_data, models, hw)
        elif self.phase == DemoPhase.FIND_DECK:
            self._run_find_deck(vision_data, models, hw)
        elif self.phase == DemoPhase.AFTER_DRAW:
            self._run_after_draw(vision_data, models, hw)
        elif self.phase == DemoPhase.HAND_GUIDE:
            self._run_hand_guide(vision_data, models, hw, layout)

        if self.phase in (DemoPhase.TURN_START, DemoPhase.FIND_DECK):
            hw.wristband.set_deck_guidance_distance(vision_data.get("deck_guidance_distance_px"))
        elif self.phase != DemoPhase.HAND_GUIDE:
            hw.wristband.set_deck_guidance_distance(None)

        # Push the latest haptic state to the wristband. ``_run_find_deck``
        # and ``_run_hand_guide`` write a HapticState into vision_data
        # whenever they want the motor pulsing; outside those phases we
        # send a default (off) state so the motor goes silent. The BLE
        # driver dedups + watchdog-refreshes on the background thread,
        # so calling this every tick is cheap.
        haptic = vision_data.get("guide_haptic")
        if haptic is None:
            haptic = HapticState()  # duty=0 → STAGE_BYTE_OFF
        hw.wristband.set_haptic_state(haptic)

        # Debug-overlay state (published *after* phase dispatch so it
        # reflects the phase/card/legal-move state committed by this
        # tick). ``active_card`` persists through AFTER_DRAW + HAND_GUIDE
        # so the drawn-card banner stays up for the whole turn;
        # ``legal_moves_highlight`` resolves each legal slot to a
        # current-frame bbox + destination cell so the renderer can draw
        # halos around all pawns that can legally move.
        vision_data["active_card"] = (
            self._active_card
            if self.phase in (DemoPhase.AFTER_DRAW, DemoPhase.HAND_GUIDE)
            else None
        )
        vision_data["legal_moves_highlight"] = self._build_legal_moves_highlight(
            vision_data
        )
        vision_data["chosen_pawn_slot"] = (
            self._chosen_pawn
            if self.phase == DemoPhase.HAND_GUIDE and self._selection_committed
            else None
        )
        # Surface the locked-cell snapshot for the debug overlay so the
        # operator can see that the FSM is still tracking each green
        # pawn through occlusion. Empty outside HAND_GUIDE.
        vision_data["locked_green_cells"] = dict(self._locked_green_cells)

    def _run_wait(
        self,
        vision_data: Dict[str, Any],
        models: VisionModels,
        hw: HardwareController,
        now: float,
        layout: List[Dict[str, Any]],
    ) -> None:
        if self._last_layout_check_time == 0.0:
            self._last_layout_check_time = now
        sig = self.pawn_stab.snapshot_signature()
        if now - self._last_layout_check_time >= PAWN_LAYOUT_CHECK_SEC:
            if self._last_pawn_sig is not None and sig != self._last_pawn_sig:
                hw.tactile.update_grid(layout)
                self._sync_board_from_green(layout)
            self._last_pawn_sig = sig
            self._last_layout_check_time = now
        elif self._last_pawn_sig is None:
            self._last_pawn_sig = sig

        if vision_data.get("stable_card_changed") and vision_data.get("stable_card_name"):
            cn = vision_data.get("stable_card_name")
            cv = vision_data.get("card_value")
            hw.speaker.announce_card(cn, cv)

        # Opponent-win detection. The pawn stabilizer tracks every color,
        # not just green, so the layout snapshot already contains any
        # opponent's home-zone pawns. ``opponent_won_color`` returns the
        # winning opponent's color (or None). We announce exactly once
        # per session via the ``_loss_announced`` flag, which is cleared
        # by ``reset_session`` (e.g. when the wristband is removed and
        # a new game starts).
        if not self._loss_announced:
            winner = opponent_won_color(layout)
            if winner is not None:
                print(f"[GameFSM.loss] opponent={winner} won")
                hw.speaker.announce_game_lost(winner)
                self._loss_announced = True

        # Block TURN_START while a loss is in effect so we don't start a
        # new turn on the same finished game. The session has to be
        # reset (wristband-lost watchdog or fresh session start) before
        # play can resume.
        if self._loss_announced:
            return

        # Cooldown after a "no valid moves" rejection: don't auto-fire
        # the next turn until the player has physically lifted their
        # hand off the board. Otherwise the same face-up card + hand-
        # still-on-board re-triggers FIND_DECK → AFTER_DRAW immediately
        # and the speaker queue fills with repeated "no valid moves".
        if self._require_hand_off:
            if not vision_data.get("hand_on_board", False):
                self._require_hand_off = False
                print("[GameFSM.cooldown] hand left board — re-arming TURN_START")
            else:
                return

        if (
            vision_data.get("wristband_present")
            and vision_data.get("hand_on_board")
            and vision_data.get("hand")
        ):
            self.phase = DemoPhase.TURN_START
            self._turn_announced = False
            self._deck_cover_streak = 0
            self._deck_found = False
            self._deck_was_obscured = False
            self._post_deck_no_card_frames = 0

    def _run_turn_start(
        self,
        vision_data: Dict[str, Any],
        models: VisionModels,
        hw: HardwareController,
    ) -> None:
        if not self._turn_announced:
            # ``_intro_announced`` survives reset_session and only
            # clears on the wristband-lost full reset, so the spoken
            # intro plays exactly once per game session.
            if not self._intro_announced:
                hw.speaker.announce_start_turn()
                self._intro_announced = True
            hw.wristband.guide_card_deck(True)
            self._turn_announced = True
            # Snapshot the stable card name *before* the player has
            # done anything this turn. A face-up card left on the
            # table from the previous turn (or one accidentally
            # exposed during WAIT) will be whatever the stabilizer is
            # currently committed to. FIND_DECK below only accepts a
            # draw whose name differs from this snapshot — so a
            # leftover card can't masquerade as a fresh draw, and the
            # player has to actually flip something new.
            self._card_at_turn_start = vision_data.get("stable_card_name")
            print(
                f"[GameFSM.turn_start] _card_at_turn_start="
                f"{self._card_at_turn_start!r}"
            )
        self.phase = DemoPhase.FIND_DECK
        self._run_find_deck(vision_data, models, hw)

    def _run_find_deck(
        self,
        vision_data: Dict[str, Any],
        models: VisionModels,
        hw: HardwareController,
    ) -> None:
        # ------------------------------------------------------------------
        # Proximity haptic cue toward the card deck. Mirrors HAND_GUIDE's
        # intensity-varying pulse: sparse buzzing when the hand is far,
        # continuous when it's on top of the deck. Driven every tick so the
        # user gets continuous feedback until they cover the deck. We only
        # emit a cue while the deck hasn't been "found" yet; once covered
        # (``_deck_found``) the wristband should be quiet so the user can
        # flip the card without distraction.
        # ------------------------------------------------------------------
        if not self._deck_found:
            hand_px = vision_data.get("deck_guidance_hand_px") or vision_data.get("hand")
            deck_px = vision_data.get("deck_guidance_deck_px")
            board_center_px = vision_data.get("board_center_px")
            board_quad = vision_data.get("board_quad_live")
            board_radius_px = compute_board_radius_px(board_quad, board_center_px)
            deck_state = self._deck_guide.tick(
                hand_px=hand_px if isinstance(hand_px, tuple) else None,
                target_px=deck_px if isinstance(deck_px, tuple) else None,
                max_distance_px=board_radius_px,
            )
            vision_data["guide_haptic"] = deck_state
        else:
            # Deck located; silence the proximity guide so a stale duty isn't
            # held between ticks.
            self._deck_guide.reset()

        if vision_data.get("hand_covers_deck"):
            self._deck_cover_streak += 1
            # ``_deck_was_obscured`` flips True on the very first frame
            # of contact (single-frame trigger) — this is the gate for
            # accepting a fresh card detection below. The 60-frame
            # dwell into ``_deck_found`` is now only used to silence
            # the wristband cue + run the no-card-frames timeout.
            self._deck_was_obscured = True
        else:
            self._deck_cover_streak = 0

        if not self._deck_found and self._deck_cover_streak >= DECK_COVER_FRAMES:
            self._deck_found = True
            hw.wristband.guide_card_deck(False)
            self._deck_guide.reset()
            self._post_deck_no_card_frames = 0

        # PRIMARY card-draw acceptance. Three gates:
        #   (1) deck was obscured at least once this turn (player
        #       physically engaged with the deck — guards against
        #       random cards already on the table being treated as
        #       draws),
        #   (2) the stabilizer just transitioned (stable_card_changed),
        #   (3) the new card name differs from
        #       ``_card_at_turn_start`` (the snapshot taken at the
        #       start of this turn) — so a face-up *leftover* card
        #       from a previous turn that re-stabilizes during FIND_
        #       DECK is rejected, and only an actual flip-to-new
        #       counts.
        new_name = vision_data.get("stable_card_name")
        if (
            self._deck_was_obscured
            and vision_data.get("stable_card_changed")
            and vision_data.get("card_value") is not None
            and new_name != self._card_at_turn_start
        ):
            self._active_card = vision_data.get("card_value")
            print(
                f"[GameFSM.find_deck] card drawn: "
                f"{new_name!r} = {self._active_card}  "
                f"(was {self._card_at_turn_start!r} at turn start)"
            )
            self.phase = DemoPhase.AFTER_DRAW
            self._post_deck_no_card_frames = 0
            return

        # No-card-frames re-prompt: only meaningful after the dwell has
        # silenced the wristband cue, so still gated on ``_deck_found``.
        if not self._deck_found:
            return

        self._post_deck_no_card_frames += 1
        if self._post_deck_no_card_frames >= NO_CARD_FRAMES:
            # Re-prompt the wristband "find the deck" cue and roll back
            # the dwell counters so a renewed cover gesture can still
            # silence the cue. Crucially, leave ``_deck_was_obscured``
            # alone — the player has already engaged with the deck
            # this turn, and resetting that flag here would block any
            # subsequent card-draw acceptance even if they're literally
            # mid-flip. The flag now only clears on reset_session() and
            # the WAIT→TURN_START transition.
            hw.wristband.guide_card_deck(True)
            self._deck_found = False
            self._deck_cover_streak = 0
            self._post_deck_no_card_frames = 0

    def _run_after_draw(
        self, vision_data: Dict[str, Any], models: VisionModels, hw: HardwareController
    ) -> None:
        card = self._active_card
        if card is None:
            self.phase = DemoPhase.FIND_DECK
            return

        # Force a sync from the live pawn stabilizer. The WAIT-phase
        # sync is gated on a 3 s cadence, so a player who hits TURN_START
        # quickly can land here with stale default-start-cell positions
        # in ``self.board.user_pawns`` — which makes a card like 4 look
        # like "no valid moves" even when the physical pawns are
        # nowhere near start.
        self._sync_board_from_committed()

        # Announce the card the player drew. Previously this only fired
        # for opponent draws (in _run_wait); the player's own card was
        # silent, leaving them to infer their card from the haptic /
        # tactile cues alone.
        hw.speaker.announce_card(vision_data.get("stable_card_name"), card)

        if needs_sorry_resolution(card):
            # TODO(Stage B+): replace with full Sorry! sub-FSM
            # (SORRY_PICK_SRC → SORRY_PICK_DST → HAND_GUIDE). For now we fire
            # the wristband cue once and fall back to WAIT.
            hw.wristband.resolve_sorry()
            self.reset_session(models, hw)
            self._require_hand_off = True
            return

        self._legal_moves = enumerate_legal_green_moves(self.board, card)
        print(
            f"[GameFSM.after_draw] card={card} "
            f"legal_moves={self._legal_moves}"
        )
        idxs = [m[0] for m in self._legal_moves]
        dests = [m[1] for m in self._legal_moves]
        hw.tactile.display_valid_pawns(idxs, dests)

        # Surface the legal-move count over audio so the player knows
        # how much choice they have before the tactile grid pulses.
        hw.speaker.announce_legal_moves(len(self._legal_moves))

        if not self._legal_moves:
            # ``announce_legal_moves(0)`` already plays "no valid moves"
            # in OpenAITTSSpeaker, so the redundant ``speak`` call is
            # gone. The stub still prints the same line.
            hw.tactile.clear()
            self.reset_session(models, hw)
            # Set the cooldown AFTER reset_session (which clears every
            # other flag): require a hand-off-board observation before
            # the next WAIT→TURN_START transition fires. Without this
            # the same physical card stays face-up + hand stays on the
            # board → FIND_DECK → AFTER_DRAW → here → loop.
            self._require_hand_off = True
            return

        # Don't pre-commit a chosen pawn — selection is now interactive.
        # The player gets guided to the board center first; once their
        # hand has moved outward from the center, ``_run_hand_guide``
        # latches onto the closest legal pawn (see SELECT_PIECE logic).
        self._chosen_pawn = -1
        self._chosen_dest = None
        self._selection_committed = False
        self._select_outside_frames = 0
        self._acquire_hover_frames = 0
        self._pickup_armed = False
        self._pickup_lift_frames = 0
        self._pickup_time = None
        self._wrong_drop_cell = None
        self._wrong_drop_started = None
        self._last_wrong_warning_time = None
        # Lock the four green pawns' positions as we enter HAND_GUIDE.
        # From now until ``reset_session`` fires (drop-off, no-valid
        # moves, wristband-lost watchdog), every code path that needs a
        # green slot's cell reads from this dict — never from the live
        # stabilizer commits — so a brief pickup-time occlusion can't
        # null out the haptic target.
        self._locked_green_cells = {}
        committed = self.pawn_stab.green.committed_cells()
        for slot in range(4):
            if 0 <= slot < len(committed) and committed[slot] is not None:
                self._locked_green_cells[slot] = committed[slot]
        print(
            f"[GameFSM.lock] HAND_GUIDE entry — locked green cells: "
            f"{dict(sorted(self._locked_green_cells.items()))}"
        )
        self.phase = DemoPhase.HAND_GUIDE
        self._dest_stable_frames = 0
        self._guide.reset()
        # ``hw.wristband.hand_guide(active=True)`` is now deferred until
        # the selection is actually committed (see SELECT_PIECE).

    def _detect_wrong_drop_cell(
        self,
        vision_data: Dict[str, Any],
        committed_cells: List[Cell],
    ) -> Optional[Cell]:
        """Return the cell where the chosen pawn appears to have been
        wrongly dropped, or ``None`` if no such evidence this frame.

        Heuristic: enumerate green-pawn detections and return the first
        whose ``actual_coord`` is *not* in the expected set, where
        expected = {destination} ∪ {committed cells of the other three
        green slots}. A green pawn at any other cell can only be the
        chosen pawn placed somewhere it shouldn't be.
        """
        if self._chosen_dest is None:
            return None
        expected: Set[Cell] = {self._chosen_dest}
        for slot in range(4):
            if slot == self._chosen_pawn:
                continue
            if 0 <= slot < len(committed_cells):
                cell = committed_cells[slot]
                if cell is not None:
                    expected.add(cell)

        raw = vision_data.get("pawn_observations_raw") or []
        for item in raw:
            if item.get("color") != "green":
                continue
            cell = item.get("actual_coord")
            if cell is None:
                continue
            if isinstance(cell, list):
                cell = tuple(cell)
            if cell not in expected:
                return cell  # type: ignore[return-value]
        return None

    def _pick_closest_legal_pawn(
        self,
        hand: Tuple[float, float],
        vision_data: Dict[str, Any],
        committed_cells: List[Cell],
    ) -> Optional[Tuple[int, Cell]]:
        """Among the enumerated legal moves, return the ``(slot, dest)``
        whose pawn is closest in pixel space to the player's hand. Each
        candidate slot's pixel position is taken from its current YOLO
        bbox if visible, otherwise reconstructed from its committed grid
        cell via the homography."""
        if not self._legal_moves:
            return None
        H = vision_data.get("homography")
        ref_w, ref_h = vision_data.get("ref_board_size") or (1, 1)
        ref_w_i, ref_h_i = int(ref_w), int(ref_h)

        best: Optional[Tuple[float, int, Cell]] = None
        for slot, dest in self._legal_moves:
            cell = (
                committed_cells[slot]
                if 0 <= slot < len(committed_cells)
                else None
            )
            # Strict: never let the closest-legal calc pick a different
            # pawn just because the chosen one is occluded by the hand.
            bbox = _strict_green_bbox_at_cell(vision_data, cell)
            px: Optional[Tuple[float, float]] = None
            if bbox is not None:
                x1, y1, x2, y2 = bbox
                px = ((x1 + x2) / 2.0, (y1 + y2) / 2.0)
            elif cell is not None and H is not None:
                px = cell_center_to_live_px(cell, H, ref_w_i, ref_h_i)
            if px is None:
                continue
            d = math.hypot(hand[0] - px[0], hand[1] - px[1])
            if best is None or d < best[0]:
                best = (d, slot, dest)

        if best is None:
            return None
        return (best[1], best[2])

    def _run_hand_guide(
        self,
        vision_data: Dict[str, Any],
        models: VisionModels,
        hw: HardwareController,
        layout: List[Dict[str, Any]],
    ) -> None:
        hand = vision_data.get("hand")
        on_board = vision_data.get("hand_on_board", False)
        wb_near = vision_data.get("wristband_near_board", False)

        # ``vision_data`` is rebuilt fresh each frame, so every HAND_GUIDE
        # tick must publish a haptic state — including the paused early-
        # returns below — otherwise the HUD panel disappears whenever the
        # hand or wristband briefly leaves the board quad (common right
        # after flipping the card).
        current_sub = self._guide.sub_phase.name

        if not on_board or not wb_near:
            self._hand_guide_paused = True
            vision_data["guide_haptic"] = HapticState(
                label=f"{current_sub} (paused)",
            )
            return

        self._hand_guide_paused = False

        H = vision_data.get("homography")
        ref_w, ref_h = vision_data.get("ref_board_size") or (1, 1)
        ref_w_i, ref_h_i = int(ref_w), int(ref_h)
        board_center_px = vision_data.get("board_center_px")
        board_quad = vision_data.get("board_quad_live")
        board_radius_px = compute_board_radius_px(board_quad, board_center_px)
        # Locked-at-HAND_GUIDE-entry cells. The chosen pawn's projected
        # target stays put for the rest of the turn even if the
        # stabilizer drops or shuffles slot indices during occlusion.
        committed_cells = self._green_slot_cells()

        # ------------------------------------------------------------------
        # SELECT_PIECE: while the hand is inside a deadband around the
        # board center, the system gives no haptic guidance — the player
        # is free to choose. As soon as their hand has consistently moved
        # outside the deadband, latch onto the closest legal pawn and
        # commit ``_chosen_pawn`` / ``_chosen_dest``. From there the FSM
        # advances to ACQUIRE_PIECE on its own (because pawn_px becomes
        # non-None below).
        # ------------------------------------------------------------------
        if (
            self._guide.sub_phase == GuideSubPhase.SELECT_PIECE
            and not self._selection_committed
            and isinstance(hand, tuple)
            and isinstance(board_center_px, tuple)
        ):
            deadband = max(board_radius_px * SELECT_DEADBAND_RATIO, 1.0)
            d_to_center = math.hypot(
                hand[0] - board_center_px[0], hand[1] - board_center_px[1]
            )
            if d_to_center > deadband:
                self._select_outside_frames += 1
            else:
                self._select_outside_frames = 0

            if self._select_outside_frames >= SELECT_COMMIT_FRAMES:
                choice = self._pick_closest_legal_pawn(
                    hand, vision_data, committed_cells
                )
                if choice is not None:
                    self._chosen_pawn, self._chosen_dest = choice
                    self._selection_committed = True
                    self._select_outside_frames = 0
                    self._acquire_hover_frames = 0
                    self._pickup_armed = False
                    self._pickup_lift_frames = 0
                    self._pickup_time = None
                    self._wrong_drop_cell = None
                    self._wrong_drop_started = None
                    self._last_wrong_warning_time = None
                    print(
                        f"[GameFSM.select] committed slot={self._chosen_pawn} "
                        f"dest={self._chosen_dest}"
                    )
                    hw.wristband.hand_guide(
                        self._chosen_pawn, self._chosen_dest, active=True
                    )
                    hw.speaker.announce_guiding_pawn(self._chosen_pawn)

        # ------------------------------------------------------------------
        # Resolve pixel positions for the chosen pawn + destination.
        # Both stay None until selection is committed, which keeps the
        # FSM in SELECT_PIECE (target=None → motor silent).
        # ------------------------------------------------------------------
        pawn_px: Optional[Tuple[float, float]] = None
        pawn_bbox: Optional[Tuple[float, float, float, float]] = None
        dest_px: Optional[Tuple[float, float]] = None

        if self._selection_committed:
            pi = self._chosen_pawn
            committed_cell = (
                committed_cells[pi] if 0 <= pi < len(committed_cells) else None
            )
            # Strict: only the chosen pawn's bbox at its committed cell.
            # Never fall back to "first detected green pawn" here — that
            # was the bug that caused the haptic guide to suddenly aim
            # at a different pawn whenever the chosen one was occluded
            # by the player's approaching hand.
            pawn_bbox = _strict_green_bbox_at_cell(vision_data, committed_cell)
            if pawn_bbox is not None:
                x1, y1, x2, y2 = pawn_bbox
                pawn_px = ((x1 + x2) / 2.0, (y1 + y2) / 2.0)
            # Fall back to the homography-projected cell center when
            # YOLO doesn't see the pawn at its committed cell (e.g. the
            # hand is on top of it). The projection is stable across
            # frames, so the haptic target stays put exactly where the
            # pawn actually is — not pulled toward a sibling pawn.
            if pawn_px is None and committed_cell is not None and H is not None:
                pawn_px = cell_center_to_live_px(
                    committed_cell, H, ref_w_i, ref_h_i
                )
            if self._chosen_dest is not None and H is not None:
                dest_px = cell_center_to_live_px(
                    self._chosen_dest, H, ref_w_i, ref_h_i
                )

        # ------------------------------------------------------------------
        # ACQUIRE_PIECE pickup detector — single test:
        #   "the chosen pawn is no longer detected at its origin cell
        #    for ``PICKUP_LIFT_FRAMES`` consecutive frames."
        #
        # The previous version used a two-stage arm/lift state machine
        # where Stage 1 required the player's hand bbox center to dwell
        # within 0.15 × board_radius of the projected cell. In practice
        # the player_hand bbox wraps forearm + palm + fingers so the
        # centroid sits mid-palm, which is often 2–3 cells away from
        # the pawn the player's fingers are actually touching. As a
        # result the arm flag rarely tripped, Stage 2 never ran, and
        # pickup was never confirmed. The simpler "pawn missing"
        # signal works because the only thing that occludes the chosen
        # pawn during a turn is the player's own hand, and we trust
        # the strict-cell-match ``_green_pawn_at_cell`` to ignore the
        # rest of the green pawns. A reasonably long threshold
        # (~480ms) absorbs occasional 1–2 frame YOLO flicker.
        # ------------------------------------------------------------------
        pawn_picked_up = False
        origin_cell: Optional[Cell] = None
        if self._selection_committed:
            pi = self._chosen_pawn
            if 0 <= pi < len(committed_cells):
                origin_cell = committed_cells[pi]

        if (
            self._guide.sub_phase == GuideSubPhase.ACQUIRE_PIECE
            and self._selection_committed
            and origin_cell is not None
        ):
            pawn_at_origin = _green_pawn_at_cell(vision_data, origin_cell)
            prev_lift = self._pickup_lift_frames
            if not pawn_at_origin:
                self._pickup_lift_frames += 1
            else:
                self._pickup_lift_frames = 0

            # Diagnostics on edge transitions only — keep the per-tick
            # log volume bounded.
            if prev_lift == 0 and self._pickup_lift_frames == 1:
                print(
                    f"[GameFSM.pickup] pawn missing at origin "
                    f"{origin_cell} — counting…"
                )
            elif prev_lift > 0 and self._pickup_lift_frames == 0:
                print(
                    f"[GameFSM.pickup] pawn back at origin "
                    f"{origin_cell} — counter reset"
                )

            if self._pickup_lift_frames >= PICKUP_LIFT_FRAMES:
                pawn_picked_up = True
                self._pickup_lift_frames = 0
                self._acquire_hover_frames = 0
                self._pickup_armed = False
                # Kick off the wrong-destination stall timer. From
                # this moment the player has STALL_TIMEOUT_SEC to
                # place the pawn at _chosen_dest before the speaker
                # nudges them to try again.
                self._pickup_time = time.monotonic()
                self._wrong_drop_cell = None
                self._wrong_drop_started = None
                self._last_wrong_warning_time = None
                print(
                    f"[GameFSM.pickup] confirmed slot={self._chosen_pawn}"
                )
                hw.speaker.speak("Move to destination")

        # ------------------------------------------------------------------
        # Drive the 4-sub-phase GuideHand FSM + 8-stage haptic engine.
        # ------------------------------------------------------------------
        guide_state = self._guide.tick(
            hand_px=hand if isinstance(hand, tuple) else None,
            board_center_px=(
                board_center_px
                if isinstance(board_center_px, tuple)
                else None
            ),
            pawn_px=pawn_px,
            destination_px=dest_px,
            board_radius_px=board_radius_px,
            pawn_picked_up=pawn_picked_up,
        )
        vision_data["guide_haptic"] = guide_state

        # ------------------------------------------------------------------
        # Wrong-destination recovery: while the FSM is in
        # MOVE_TO_DESTINATION, watch for two failure modes that would
        # otherwise stall the demo silently:
        #
        #   (a) The player drops the pawn at a cell that isn't the
        #       destination. Detected by ``_detect_wrong_drop_cell``,
        #       only fires after ``WRONG_DROP_SEC`` of continuous time
        #       at the same unexpected cell (real settling, not transit).
        #
        #   (b) The player has been holding the pawn for longer than
        #       ``STALL_TIMEOUT_SEC`` without placing it anywhere.
        #
        # Either case fires a speaker nudge ("wrong square" or "try
        # again") throttled by ``WARNING_REPEAT_SEC``. The FSM stays in
        # MOVE_TO_DESTINATION, the haptic keeps guiding the hand to
        # ``_chosen_dest``, and the stall timer resets so the player
        # gets a fresh window after each warning.
        # ------------------------------------------------------------------
        if (
            self._selection_committed
            and self._chosen_dest is not None
            and self._guide.sub_phase == GuideSubPhase.MOVE_TO_DESTINATION
            and self._pickup_time is not None
        ):
            now_t = time.monotonic()

            # Wrong-cell *time* gate. The previous frame-count gate
            # (~240ms) fired while the pawn was still in the player's
            # hand, mid-transit. Now we require the pawn to have been
            # detected at the *same* unexpected cell continuously for
            # ``WRONG_DROP_SEC`` seconds — i.e., it has settled there
            # rather than just passed through. Any change of cell, or
            # the cell going away (pawn back in hand), restarts the
            # timer.
            wrong_cell = self._detect_wrong_drop_cell(
                vision_data, committed_cells
            )
            if wrong_cell is not None:
                if wrong_cell != self._wrong_drop_cell:
                    self._wrong_drop_cell = wrong_cell
                    self._wrong_drop_started = now_t
                # else: same cell, just keep waiting — leave _started alone
            else:
                self._wrong_drop_cell = None
                self._wrong_drop_started = None

            stall_elapsed = now_t - self._pickup_time
            wrong_drop_elapsed = (
                (now_t - self._wrong_drop_started)
                if self._wrong_drop_started is not None
                else 0.0
            )
            wrong_drop_confirmed = wrong_drop_elapsed >= WRONG_DROP_SEC
            stall_exceeded = stall_elapsed > STALL_TIMEOUT_SEC

            if wrong_drop_confirmed or stall_exceeded:
                throttled = (
                    self._last_wrong_warning_time is not None
                    and (now_t - self._last_wrong_warning_time) < WARNING_REPEAT_SEC
                )
                if not throttled:
                    if wrong_drop_confirmed:
                        msg = "Wrong square. Pick the pawn back up and try again."
                        print(
                            f"[GameFSM.wrong_drop] cell={self._wrong_drop_cell} "
                            f"settled for {wrong_drop_elapsed:.1f}s "
                            f"(expected {self._chosen_dest})"
                        )
                    else:
                        msg = "Try again. Move the pawn to the destination, following the wristband's guidance."
                        print(
                            f"[GameFSM.stall] elapsed={stall_elapsed:.1f}s "
                            f"(expected dest {self._chosen_dest})"
                        )
                    hw.speaker.speak(msg)
                    self._last_wrong_warning_time = now_t
                    # Reset both timers so the next warning is measured
                    # from this nudge, not from the original pickup.
                    self._pickup_time = now_t
                    self._wrong_drop_cell = None
                    self._wrong_drop_started = None

        # ------------------------------------------------------------------
        # Drop-off detection: gated on MOVE_TO_DESTINATION so we don't
        # falsely fire while the pawn is still at its origin cell.
        # Counts consecutive frames where YOLO observes a green pawn at
        # exactly ``_chosen_dest`` — a direct observation that does NOT
        # depend on the pawn stabilizer rebinding slot ``pi`` to the
        # new cell. Once the count crosses ``DROP_OFF_FRAMES`` we apply
        # the move to the rules engine, silence the wristband, refresh
        # the tactile grid, and reset the session.
        # ------------------------------------------------------------------
        if (
            self._selection_committed
            and self._chosen_dest is not None
            and self._guide.sub_phase == GuideSubPhase.MOVE_TO_DESTINATION
        ):
            pawn_at_dest = _green_pawn_at_cell(vision_data, self._chosen_dest)
            if pawn_at_dest:
                self._dest_stable_frames += 1
            else:
                self._dest_stable_frames = 0

            if self._dest_stable_frames >= DROP_OFF_FRAMES:
                pi = self._chosen_pawn
                print(
                    f"[GameFSM.dropoff] confirmed slot={pi} "
                    f"cell={self._chosen_dest}"
                )
                hw.speaker.announce_turn_complete()
                if (
                    self._active_card is not None
                    and not needs_sorry_resolution(self._active_card)
                ):
                    apply_move(self.board, pi, self._active_card)
                # Game-end check: if all four green pawns are home,
                # announce the win after the per-turn-complete cue.
                # ``reset_session`` still runs below so the FSM goes back
                # to WAIT — a new game starts whenever the player puts
                # their hand on the board again.
                if self.board.user_won():
                    print(f"[GameFSM.win] all four pawns home")
                    hw.speaker.announce_game_won()
                hw.wristband.hand_guide(pi, self._chosen_dest, active=False)
                # Refresh tactile to final pawn positions BEFORE reset_session
                # so the user can still feel where their pawns are during
                # the next WAIT phase (WAIT only redraws on diff).
                hw.tactile.update_grid(layout)
                self.reset_session(models, hw)


State = DemoPhase
SorryGameFSM = DemoFSM
