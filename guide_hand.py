"""
Haptic hand-guidance engine for the HAND_GUIDE phase.

Implements a 4-sub-phase FSM that routes the user's hand from the board
center → selected pawn → destination cell, and renders a time-based
on/off pulse pattern whose duty cycle scales with hand→target distance.

Motor intensity envelope (BLE duty_cycle, 0–255):
    * Closest band  (stage 7): duty=230  → ≈90% on, feels near-continuous
    * Farthest band (stage 0): duty=60   → ≈24% on, brief buzzes w/ gaps

A fixed pulse period (``PULSE_PERIOD_SEC``) is subdivided by ``duty/255``
so a higher duty value = longer on-fraction per cycle = the motor reads
as continuous. When the hand lands inside ``latch_radius/2`` of the
target the duty saturates at 255 (true continuous on) so the user gets
an unmistakable "you're on it" cue.

Hysteresis: stage changes only commit after ``HYSTERESIS_COUNT``
consecutive same-stage readings, mirroring the original pseudocode —
keeps the motor from stuttering when the hand hovers on a stage
boundary.

Until the real BLE is hooked up, ``GuideHandFSM`` just writes its
current state to ``vision_data["guide_haptic"]`` (for the debug overlay)
and prints a single line whenever the duty value changes.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional, Sequence, Tuple

import cv2
import numpy as np

# ------------------------------------------------------------------------ #
# Tunables (pixel-space equivalents of 221 mm board radius / 70 mm latch)
# ------------------------------------------------------------------------ #
DUTY_CYCLES: Tuple[int, ...] = (60, 80, 100, 120, 145, 170, 200, 230)
"""Index 0 → farthest band (sparse buzz), index 7 → closest band (dense buzz).

Source of truth: pseudocode from the design doc.
"""

HYSTERESIS_COUNT = 2
PULSE_PERIOD_SEC = 0.6
CONTINUOUS_DUTY = 255   # saturates to solid ON when hand is on top of target
DEFAULT_MAX_DISTANCE_PX = 400.0
DEFAULT_LATCH_RADIUS_PX = 128.0
PSEUDO_LATCH_RATIO = 70.0 / 221.0   # maintain pseudocode's 70mm / 221mm ratio

# Minimum number of ticks MOVE_TO_CENTER must remain active before it
# can transition to SELECT_PIECE. At ~25 FPS, 8 ticks ≈ 320 ms — long
# enough for the player to perceive the "you're at center" buzz when
# their hand happened to start near the center already. Without this
# gate, MOVE_TO_CENTER could end on the very first tick and the guide
# would feel like it never engaged at all.
MIN_MOVE_TO_CENTER_FRAMES = 8


# ------------------------------------------------------------------------ #
# Sub-phases (from the design pseudocode)
# ------------------------------------------------------------------------ #
class GuideSubPhase(Enum):
    MOVE_TO_CENTER = 0
    SELECT_PIECE = 1
    ACQUIRE_PIECE = 2
    MOVE_TO_DESTINATION = 3


# ------------------------------------------------------------------------ #
# Per-tick state exported for HUD / logging
# ------------------------------------------------------------------------ #
@dataclass
class HapticState:
    label: str = "IDLE"             # Short human-readable tag for the HUD.
    sub_phase: Optional[GuideSubPhase] = None  # only populated by GuideHandFSM
    target_px: Optional[Tuple[float, float]] = None
    distance_px: Optional[float] = None
    stage: int = 0                  # 0 = farthest, 7 = closest (after inversion)
    duty: int = 0                   # 0..255, 0 when guidance inactive
    pulse_on: bool = False
    max_distance_px: float = DEFAULT_MAX_DISTANCE_PX
    threshold_step_px: float = DEFAULT_MAX_DISTANCE_PX / 8.0
    latch_radius_px: float = DEFAULT_LATCH_RADIUS_PX


# ------------------------------------------------------------------------ #
# Small geometry helpers
# ------------------------------------------------------------------------ #
def _distance(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def cell_center_to_live_px(
    cell: Optional[Tuple[int, int]],
    H: Optional[np.ndarray],
    ref_w: int,
    ref_h: int,
) -> Optional[Tuple[float, float]]:
    """Convert a 16x16 board cell (row, col) to a live-camera pixel via H."""
    if cell is None or H is None or ref_w <= 1 or ref_h <= 1:
        return None
    row, col = cell
    gw = ref_w / 16.0
    gh = ref_h / 16.0
    ref_pt = np.array(
        [[[col * gw + gw / 2.0, row * gh + gh / 2.0]]], dtype=np.float32
    )
    try:
        live = cv2.perspectiveTransform(ref_pt, H)
    except cv2.error:
        return None
    return float(live[0, 0, 0]), float(live[0, 0, 1])


def compute_board_radius_px(
    board_quad: Optional[np.ndarray],
    board_center: Optional[Tuple[float, float]],
) -> float:
    """Max pixel distance from board center to any live-board corner.

    Used as MAX_DISTANCE in the duty-cycle mapping so the 8 stages span
    the full reachable board regardless of camera distance.
    """
    if board_quad is None or board_center is None:
        return DEFAULT_MAX_DISTANCE_PX
    try:
        return max(
            _distance((float(c[0]), float(c[1])), board_center) for c in board_quad
        )
    except (TypeError, ValueError):
        return DEFAULT_MAX_DISTANCE_PX


# ------------------------------------------------------------------------ #
# Stage ↔ duty mapping + pulse rendering
# ------------------------------------------------------------------------ #
def _compute_stage(dist_px: float, max_distance_px: float) -> int:
    """Linear 8-band mapping. Returns inverted stage: 0 = farthest, 7 = closest."""
    step = max(max_distance_px, 1.0) / 8.0
    raw = max(0.0, min(dist_px, max_distance_px))
    base = int(raw // step)
    base = max(0, min(7, base))
    return 7 - base


def pulse_on(duty: int, now: float, period: float = PULSE_PERIOD_SEC) -> bool:
    """On/off state of a duty-modulated square wave at time ``now``.

    Motor is ON for ``(duty/255) * period`` of each cycle, OFF for the
    rest. ``duty >= 255`` is solid ON (continuous buzz).
    """
    if duty <= 0:
        return False
    if duty >= 255:
        return True
    ratio = duty / 255.0
    phase = (now % period) / period
    return phase < ratio


# ------------------------------------------------------------------------ #
# Duty controller with hysteresis (mirror of pseudocode update_haptic)
# ------------------------------------------------------------------------ #
@dataclass
class HapticGuide:
    _prev_stage: int = -1
    _consecutive: int = 0
    _last_committed_duty: int = 0

    def reset(self) -> None:
        self._prev_stage = -1
        self._consecutive = 0
        self._last_committed_duty = 0

    def update(
        self,
        *,
        hand_px: Optional[Tuple[float, float]],
        target_px: Optional[Tuple[float, float]],
        max_distance_px: float,
        latch_radius_px: float,
        now: float,
    ) -> Tuple[int, int, Optional[float], bool]:
        """Return (stage, committed_duty, distance_px, pulse_on_now)."""
        if hand_px is None or target_px is None:
            self.reset()
            return 0, 0, None, False

        dist = _distance(hand_px, target_px)
        stage = _compute_stage(dist, max_distance_px)

        if stage == self._prev_stage:
            self._consecutive += 1
        else:
            self._consecutive = 1
            self._prev_stage = stage

        if self._consecutive >= HYSTERESIS_COUNT:
            duty = DUTY_CYCLES[stage]
            # Saturate to continuous ON when the hand is right on the target
            if dist < latch_radius_px / 2.0:
                duty = CONTINUOUS_DUTY
            self._last_committed_duty = duty
            self._consecutive = 0    # mirror pseudocode's post-apply reset

        duty = self._last_committed_duty
        return stage, duty, dist, pulse_on(duty, now)


# ------------------------------------------------------------------------ #
# Top-level guide FSM
# ------------------------------------------------------------------------ #
@dataclass
class GuideHandFSM:
    """Drives 4 sub-phases using pre-selected pawn + destination from DemoFSM.

    The pseudocode's SELECT_PIECE uses hand-motion intent to pick a piece,
    but DemoFSM already enumerates legal moves and picks one in
    AFTER_DRAW, so SELECT_PIECE here is a one-tick passthrough that
    latches onto that pawn as soon as its pixel position is available.
    """

    sub_phase: GuideSubPhase = GuideSubPhase.MOVE_TO_CENTER
    haptic: HapticGuide = field(default_factory=HapticGuide)
    state: HapticState = field(default_factory=HapticState)
    _last_logged_duty: int = -1
    # Tick counter for MOVE_TO_CENTER. Used to gate the transition to
    # SELECT_PIECE so a hand that starts near center gets a perceptible
    # "you're here" buzz before the guide goes silent.
    _move_to_center_frames: int = 0

    def reset(self) -> None:
        self.sub_phase = GuideSubPhase.MOVE_TO_CENTER
        self.haptic.reset()
        self.state = HapticState(
            label=GuideSubPhase.MOVE_TO_CENTER.name,
            sub_phase=GuideSubPhase.MOVE_TO_CENTER,
        )
        self._last_logged_duty = -1
        self._move_to_center_frames = 0

    def tick(
        self,
        *,
        hand_px: Optional[Tuple[float, float]],
        board_center_px: Optional[Tuple[float, float]],
        pawn_px: Optional[Tuple[float, float]],
        destination_px: Optional[Tuple[float, float]],
        board_radius_px: float,
        pawn_picked_up: bool = False,
        now: Optional[float] = None,
    ) -> HapticState:
        if now is None:
            now = time.monotonic()
        max_distance_px = max(board_radius_px, 1.0)
        step = max_distance_px / 8.0
        latch = max_distance_px * PSEUDO_LATCH_RATIO

        target: Optional[Tuple[float, float]] = None

        if self.sub_phase == GuideSubPhase.MOVE_TO_CENTER:
            target = board_center_px
            self._move_to_center_frames += 1
            # Require both "hand is at center" AND a minimum dwell so
            # the buzz is felt for at least ~320 ms even when the hand
            # started near the center.
            if (
                hand_px
                and target
                and _distance(hand_px, target) < step
                and self._move_to_center_frames >= MIN_MOVE_TO_CENTER_FRAMES
            ):
                self.sub_phase = GuideSubPhase.SELECT_PIECE

        elif self.sub_phase == GuideSubPhase.SELECT_PIECE:
            # The player is choosing a pawn by moving their hand outward
            # from the board center. The game-logic layer monitors the
            # hand vs. a deadband around the center and only commits a
            # chosen pawn once the hand has clearly moved out — at that
            # point ``pawn_px`` becomes non-None and we advance. Until
            # then no haptic guidance is issued so the buzz doesn't pull
            # the player toward any particular pawn.
            if pawn_px is not None:
                self.sub_phase = GuideSubPhase.ACQUIRE_PIECE
                target = pawn_px
            # else: target stays None → 0 duty, motor silent

        elif self.sub_phase == GuideSubPhase.ACQUIRE_PIECE:
            target = pawn_px or board_center_px
            # Advance to MOVE_TO_DESTINATION only when the game-logic
            # layer confirms an actual pickup (hand has dwelled over the
            # pawn long enough for the player to grasp it). Pure
            # proximity is not enough — it fires before the piece is
            # actually in hand.
            if pawn_picked_up:
                self.sub_phase = GuideSubPhase.MOVE_TO_DESTINATION

        elif self.sub_phase == GuideSubPhase.MOVE_TO_DESTINATION:
            target = destination_px

        stage, duty, dist, pulse = self.haptic.update(
            hand_px=hand_px,
            target_px=target,
            max_distance_px=max_distance_px,
            latch_radius_px=latch,
            now=now,
        )

        self.state = HapticState(
            label=self.sub_phase.name,
            sub_phase=self.sub_phase,
            target_px=target,
            distance_px=dist,
            stage=stage,
            duty=duty,
            pulse_on=pulse,
            max_distance_px=max_distance_px,
            threshold_step_px=step,
            latch_radius_px=latch,
        )

        # One console line per committed duty change. Motor isn't wired yet;
        # this is the stand-in for a BLE.send_duty_cycle() call.
        if duty != self._last_logged_duty:
            dist_str = "—" if dist is None else f"{dist:.0f}px"
            print(
                f"[GuideHand.haptic] sub={self.sub_phase.name} "
                f"dist={dist_str} stage={stage}/7 duty={duty}/255 "
                f"pattern={'ON' if pulse else 'off'}"
            )
            self._last_logged_duty = duty

        return self.state


# ------------------------------------------------------------------------ #
# Single-target proximity guide (reused by FIND_DECK and any future phase
# that wants "buzz more as the hand gets closer to X"). Shares the same
# 8-stage duty map / hysteresis logic as GuideHandFSM so the user feels a
# consistent haptic language across phases.
# ------------------------------------------------------------------------ #
@dataclass
class ProximityHapticGuide:
    """Drive the haptic engine toward a single moving target.

    Unlike ``GuideHandFSM`` this has no internal sub-phase transitions —
    the caller just passes ``hand_px`` and ``target_px`` every tick and
    gets back a ``HapticState`` to publish to the HUD. Intended for
    FIND_DECK where the only goal is "bring the hand to the card deck".
    """

    label: str = "PROXIMITY"
    haptic: HapticGuide = field(default_factory=HapticGuide)
    state: HapticState = field(default_factory=HapticState)
    _last_logged_duty: int = -1

    def reset(self) -> None:
        self.haptic.reset()
        self.state = HapticState(label=self.label)
        self._last_logged_duty = -1

    def tick(
        self,
        *,
        hand_px: Optional[Tuple[float, float]],
        target_px: Optional[Tuple[float, float]],
        max_distance_px: float,
        now: Optional[float] = None,
    ) -> HapticState:
        if now is None:
            now = time.monotonic()
        max_distance_px = max(max_distance_px, 1.0)
        step = max_distance_px / 8.0
        latch = max_distance_px * PSEUDO_LATCH_RATIO

        stage, duty, dist, pulse = self.haptic.update(
            hand_px=hand_px,
            target_px=target_px,
            max_distance_px=max_distance_px,
            latch_radius_px=latch,
            now=now,
        )

        self.state = HapticState(
            label=self.label,
            sub_phase=None,
            target_px=target_px,
            distance_px=dist,
            stage=stage,
            duty=duty,
            pulse_on=pulse,
            max_distance_px=max_distance_px,
            threshold_step_px=step,
            latch_radius_px=latch,
        )

        if duty != self._last_logged_duty:
            dist_str = "—" if dist is None else f"{dist:.0f}px"
            print(
                f"[Proximity.haptic] label={self.label} "
                f"dist={dist_str} stage={stage}/7 duty={duty}/255 "
                f"pattern={'ON' if pulse else 'off'}"
            )
            self._last_logged_duty = duty

        return self.state
