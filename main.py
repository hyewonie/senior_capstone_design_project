import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from camera_utils import open_game_camera
from game_logic import DemoFSM, DemoPhase
from guide_hand import HapticState
from hardware import HardwareController
from vision_utils import (
    CLASS_NAMES,
    YOLO_FRAME_STRIDE,
    get_grid_components,
    init_vision_models,
    process_vision,
)

ROOT = Path(__file__).resolve().parent

DEBUG_WINDOW = "envisioning_play"


# BGR colors per class — matched to intuitive / visually distinct hues
_CLASS_COLORS = {
    "card_deck":   (0,   165, 255),  # orange
    "card_1":      (255, 255,   0),  # cyan
    "card_2":      (255, 200,   0),  # sky blue
    "card_3":      (180,   0, 255),  # purple
    "card_4":      (255,   0, 180),  # magenta
    "card_5":      (0,   255, 180),  # spring green
    "card_7":      (255,  80,  80),  # slate blue
    "card_8":      (0,    80, 255),  # red-orange
    "card_10":     (0,   255, 255),  # yellow
    "card_11":     (0,   200, 120),  # olive
    "card_12":     (200,   0, 100),  # indigo
    "card_sorry":  (20,   20, 220),  # red
    "player_hand": (220, 220, 220),  # white-grey
    "wristband":   (255, 255,   0),  # cyan
    "red_pawn":    (30,   30, 220),  # red
    "green_pawn":  (30,  220,  30),  # green
    "yellow_pawn": (0,   220, 220),  # yellow
    "blue_pawn":   (220,  80,   0),  # blue
}
_DEFAULT_COLOR = (160, 160, 160)


# BGR colors per player — used for the home/safe/start zone overlay so the
# debug window reads like the physical board (each quadrant tinted in its
# own color). Kept distinct from _CLASS_COLORS so detection boxes remain
# easy to tell apart from the underlying zone fill.
_ZONE_COLORS = {
    "green":  (40,  200,  40),   # vivid green
    "red":    (40,   40, 220),   # red
    "blue":   (220,  80,   0),   # board-blue
    "yellow": (0,   215, 230),   # amber-yellow
}
_ZONE_FILL_ALPHA = 0.25  # translucency of the colored zone fill


def _build_zone_cells() -> Dict[str, Dict[str, List[Tuple[int, int]]]]:
    """home / safe / start cells per color, indexed by (row, col) on the 16x16 board."""
    comp = get_grid_components()
    zones: Dict[str, Dict[str, List[Tuple[int, int]]]] = {}
    for color in ("green", "red", "blue", "yellow"):
        zones[color] = {
            "home":  list(comp[f"home_{color}"]),
            "safe":  list(comp[f"safe_{color}"]),
            "start": list(comp[f"start_{color}"]),
        }
    return zones


_ZONE_CELLS: Dict[str, Dict[str, List[Tuple[int, int]]]] = _build_zone_cells()


def _draw_zone_overlay(
    out: np.ndarray,
    H: Optional[np.ndarray],
    ref_w: int,
    ref_h: int,
) -> None:
    """Tint each player's home/safe/start cells on the live frame using the
    board-to-camera homography. No-op when homography isn't ready yet."""
    if H is None or ref_w <= 1 or ref_h <= 1:
        return

    gw = ref_w / 16.0
    gh = ref_h / 16.0

    # Batch every cell across every color through a single perspectiveTransform
    # call so the per-frame geometry cost stays negligible.
    all_corners: List[List[float]] = []
    color_runs: List[Tuple[str, int]] = []  # (color, number of cells contributed)
    for color, bucket in _ZONE_CELLS.items():
        cells = bucket["home"] + bucket["safe"] + bucket["start"]
        if not cells:
            continue
        for (r, c) in cells:
            all_corners.extend([
                [c * gw,         r * gh],
                [(c + 1) * gw,   r * gh],
                [(c + 1) * gw,   (r + 1) * gh],
                [c * gw,         (r + 1) * gh],
            ])
        color_runs.append((color, len(cells)))

    if not all_corners:
        return

    ref_pts = np.asarray(all_corners, dtype=np.float32).reshape(-1, 1, 2)
    try:
        live_pts = cv2.perspectiveTransform(ref_pts, H).reshape(-1, 4, 2)
    except cv2.error:
        return

    # Pass 1: translucent fill. We blend a single overlay copy to avoid
    # compounding alpha on overlapping cells.
    overlay = out.copy()
    idx = 0
    for color, n in color_runs:
        bgr = _ZONE_COLORS[color]
        for _ in range(n):
            poly = live_pts[idx].astype(np.int32)
            idx += 1
            cv2.fillPoly(overlay, [poly], bgr)
    cv2.addWeighted(overlay, _ZONE_FILL_ALPHA, out, 1.0 - _ZONE_FILL_ALPHA, 0, out)

    # Pass 2: crisp outlines on top so individual cells remain readable.
    idx = 0
    for color, n in color_runs:
        bgr = _ZONE_COLORS[color]
        for _ in range(n):
            poly = live_pts[idx].astype(np.int32)
            idx += 1
            cv2.polylines(out, [poly], True, bgr, 1, cv2.LINE_AA)


def _draw_haptic_hud(
    out: np.ndarray,
    state: Optional[HapticState],
    hand_px: Optional[Tuple[float, float]],
) -> None:
    """Render the current haptic guide state as a panel at the bottom-right.

    Used by both ``GuideHandFSM`` (4-sub-phase) and ``ProximityHapticGuide``
    (single-target, e.g. FIND_DECK) — the ``state.label`` field tells us
    which phase is driving things. Until the wristband BLE motor is
    actually wired this panel is the authoritative view of what the motor
    *would* be doing: label, distance, stage (0..7), duty (0..255), and
    live ON/OFF pulse LED. Also draws a cyan line from the hand to the
    current guidance target.
    """
    if state is None:
        return
    h, w = out.shape[:2]

    # Line from hand → target (drawn first so the panel sits on top of it).
    if state.target_px is not None and hand_px is not None:
        p1 = (int(hand_px[0]), int(hand_px[1]))
        p2 = (int(state.target_px[0]), int(state.target_px[1]))
        cv2.line(out, p1, p2, (0, 255, 255), 2, cv2.LINE_AA)
        cv2.circle(out, p2, 12, (0, 255, 255), 2, cv2.LINE_AA)
        cv2.drawMarker(out, p2, (0, 255, 255), cv2.MARKER_TILTED_CROSS, 16, 2)

    # Panel geometry
    pw, ph = 290, 132
    x0 = w - pw - 12
    y0 = h - ph - 12

    # Semi-transparent black background with thin border
    overlay = out.copy()
    cv2.rectangle(overlay, (x0, y0), (x0 + pw, y0 + ph), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, out, 0.45, 0, out)
    cv2.rectangle(out, (x0, y0), (x0 + pw, y0 + ph), (210, 210, 210), 1)

    # Header line
    cv2.putText(
        out,
        "haptic guide",
        (x0 + 10, y0 + 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 220, 120),
        1,
        cv2.LINE_AA,
    )

    dist_txt = "—" if state.distance_px is None else f"{state.distance_px:.0f}px"
    lines = (
        f"mode: {state.label}",
        f"dist: {dist_txt}  (max {state.max_distance_px:.0f}px)",
        f"stage: {state.stage}/7   duty: {state.duty}/255",
    )
    for i, line in enumerate(lines):
        cv2.putText(
            out,
            line,
            (x0 + 10, y0 + 42 + i * 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (230, 230, 230),
            1,
            cv2.LINE_AA,
        )

    # Duty bar
    bar_x0 = x0 + 10
    bar_y0 = y0 + ph - 22
    bar_w = pw - 70
    bar_h = 12
    cv2.rectangle(out, (bar_x0, bar_y0), (bar_x0 + bar_w, bar_y0 + bar_h), (90, 90, 90), 1)
    fill_w = int(bar_w * max(0, min(255, state.duty)) / 255.0)
    # Color of fill shifts from blue (far/light) to magenta (near/intense) as duty rises
    duty_frac = max(0, min(255, state.duty)) / 255.0
    fill_bgr = (
        int(220 * (1.0 - duty_frac)),
        int(80),
        int(80 + 175 * duty_frac),
    )
    if fill_w > 0:
        cv2.rectangle(
            out, (bar_x0, bar_y0), (bar_x0 + fill_w, bar_y0 + bar_h), fill_bgr, -1
        )

    # ON/OFF LED: fills when the pulse renderer says motor should be ON right now.
    led_cx = x0 + pw - 26
    led_cy = bar_y0 + bar_h // 2
    led_on = (40, 255, 120)
    led_off = (45, 45, 45)
    cv2.circle(out, (led_cx, led_cy), 10, led_on if state.pulse_on else led_off, -1)
    cv2.circle(out, (led_cx, led_cy), 10, (200, 200, 200), 1, cv2.LINE_AA)
    cv2.putText(
        out,
        "ON" if state.pulse_on else "off",
        (led_cx - 12, led_cy - 14),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.38,
        (230, 230, 230),
        1,
        cv2.LINE_AA,
    )


def _draw_active_card_banner(
    out: np.ndarray,
    vision_data: Dict[str, Any],
) -> None:
    """Top-center banner showing the currently active drawn card.

    Uses the normalized ``card_value`` from ``vision_data`` (populated by
    ``DemoFSM`` for the span AFTER_DRAW → HAND_GUIDE) so the banner
    persists even after the physical card leaves the scene. ``"sorry"``
    renders as a red "SORRY!" badge.
    """
    card = vision_data.get("active_card")
    if card is None:
        return
    h, w = out.shape[:2]

    if card == "sorry":
        text = "Card drawn: SORRY!"
        accent = _CLASS_COLORS.get("card_sorry", (20, 20, 220))
    else:
        text = f"Card drawn: {card}"
        # Look up a matching card_N color if we have one; otherwise fall
        # back to an amber-yellow so the banner still reads as "active".
        accent = _CLASS_COLORS.get(f"card_{card}", (0, 215, 255))

    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.9
    thickness = 2
    (tw, th), _ = cv2.getTextSize(text, font, scale, thickness)
    pad_x, pad_y = 18, 10
    bw = tw + 2 * pad_x
    bh = th + 2 * pad_y
    bx = (w - bw) // 2
    by = 10

    # Semi-transparent dark fill behind the banner so it reads over any
    # background, then a thick colored border in the card's own accent.
    overlay = out.copy()
    cv2.rectangle(overlay, (bx, by), (bx + bw, by + bh), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.6, out, 0.4, 0, out)
    cv2.rectangle(out, (bx, by), (bx + bw, by + bh), accent, 3)
    cv2.putText(
        out,
        text,
        (bx + pad_x, by + pad_y + th - 2),
        font,
        scale,
        accent,
        thickness,
        cv2.LINE_AA,
    )


def _draw_locked_pawn_overlay(
    out: np.ndarray,
    vision_data: Dict[str, Any],
    H: Optional[np.ndarray],
    ref_w: int,
    ref_h: int,
) -> None:
    """Draw the locked green-pawn cells (frozen at HAND_GUIDE entry).

    The FSM uses ``_locked_green_cells`` as its source of truth for
    every green slot's position throughout the turn, ignoring the live
    pawn stabilizer to survive pickup-time occlusion. This overlay
    makes that tracking visible: a thin white square at each locked
    cell, projected via the homography, with an ``L<slot>`` label.

    When YOLO actually sees the pawn this frame, the white lock square
    overlaps the green YOLO bbox. When the pawn is occluded by the
    player's hand, only the lock square is visible — confirming at a
    glance that the FSM still knows where the pawn is.
    """
    locked = vision_data.get("locked_green_cells")
    if not locked or H is None or ref_w <= 1 or ref_h <= 1:
        return

    gw = ref_w / 16.0
    gh = ref_h / 16.0
    color = (255, 255, 255)  # white — distinct from every other overlay color

    for slot, cell in locked.items():
        if cell is None:
            continue
        row, col = int(cell[0]), int(cell[1])
        ref_corners = np.array(
            [
                [[col * gw,         row * gh]],
                [[(col + 1) * gw,   row * gh]],
                [[(col + 1) * gw,   (row + 1) * gh]],
                [[col * gw,         (row + 1) * gh]],
            ],
            dtype=np.float32,
        )
        try:
            live = cv2.perspectiveTransform(ref_corners, H).reshape(-1, 2)
        except cv2.error:
            continue
        poly = live.astype(np.int32)
        cv2.polylines(out, [poly], True, color, 1, cv2.LINE_AA)

        # Slot label tucked into the top-left corner of the cell. Tiny
        # font so multiple labels don't crowd each other on the board.
        lx = int(live[0, 0]) + 3
        ly = int(live[0, 1]) + 12
        cv2.putText(
            out,
            f"L{slot}",
            (lx, ly),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            color,
            1,
            cv2.LINE_AA,
        )


def _draw_legal_moves_highlight(
    out: np.ndarray,
    vision_data: Dict[str, Any],
    H: Optional[np.ndarray],
    ref_w: int,
    ref_h: int,
) -> None:
    """Halo around every green pawn with a legal move + dot on each
    destination cell. The chosen pawn (the one being actively guided)
    gets a brighter cyan halo so it's visually distinguishable from
    the other legal candidates.
    """
    items = vision_data.get("legal_moves_highlight") or []
    if not items:
        return
    chosen_slot = vision_data.get("chosen_pawn_slot")

    # Colors: bright cyan for the chosen pawn, amber-yellow for others.
    highlight_chosen = (0, 255, 255)
    highlight_other = (0, 215, 255)
    dest_color = (60, 255, 60)

    for entry in items:
        slot = entry.get("slot")
        bbox = entry.get("pawn_bbox")
        dest_cell = entry.get("dest_cell")
        if bbox is None or len(bbox) != 4:
            continue
        x1, y1, x2, y2 = (int(v) for v in bbox)
        # Pad out by a few pixels so the halo sits *outside* the YOLO box.
        pad = 6
        color = highlight_chosen if slot == chosen_slot else highlight_other
        cv2.rectangle(
            out,
            (x1 - pad, y1 - pad),
            (x2 + pad, y2 + pad),
            color,
            3,
            cv2.LINE_AA,
        )
        # Slot label tag above the halo.
        tag = f"slot {slot}" if slot != chosen_slot else f"slot {slot} (guiding)"
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        cv2.rectangle(
            out,
            (x1 - pad, max(0, y1 - pad - th - 6)),
            (x1 - pad + tw + 8, y1 - pad),
            color,
            -1,
        )
        cv2.putText(
            out,
            tag,
            (x1 - pad + 4, max(th, y1 - pad - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 0, 0),
            1,
            cv2.LINE_AA,
        )

        # Project destination cell → live pixel and draw a marker + a
        # thin line from the pawn center to that cell so the mapping is
        # visually obvious.
        if dest_cell is None or H is None or ref_w <= 1 or ref_h <= 1:
            continue
        row, col = int(dest_cell[0]), int(dest_cell[1])
        gw = ref_w / 16.0
        gh = ref_h / 16.0
        ref_pt = np.array(
            [[[col * gw + gw / 2.0, row * gh + gh / 2.0]]], dtype=np.float32
        )
        try:
            live = cv2.perspectiveTransform(ref_pt, H)
        except cv2.error:
            continue
        dx, dy = int(live[0, 0, 0]), int(live[0, 0, 1])
        pawn_cx, pawn_cy = (x1 + x2) // 2, (y1 + y2) // 2
        cv2.line(out, (pawn_cx, pawn_cy), (dx, dy), dest_color, 1, cv2.LINE_AA)
        cv2.circle(out, (dx, dy), 9, dest_color, 2, cv2.LINE_AA)
        cv2.drawMarker(out, (dx, dy), dest_color, cv2.MARKER_CROSS, 10, 2)


def _draw_debug_overlay(
    frame: Any,
    vision_data: Dict[str, Any],
    phase: DemoPhase,
    fps: float = 0.0,
) -> Any:
    """Copy frame with boxes, labels, board center, and HUD text for debugging."""
    out = frame.copy()
    h, w = out.shape[:2]

    # Zone overlay first (goes under every other annotation)
    H = vision_data.get("homography")
    ref_w, ref_h = vision_data.get("ref_board_size") or (1, 1)
    _draw_zone_overlay(out, H, int(ref_w), int(ref_h))

    for det in vision_data.get("detections") or []:
        if len(det) < 6:
            continue
        cls_id, conf, x1, y1, x2, y2 = det[:6]
        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
        name = (
            CLASS_NAMES[int(cls_id)]
            if 0 <= int(cls_id) < len(CLASS_NAMES)
            else "?"
        )
        color = _CLASS_COLORS.get(name, _DEFAULT_COLOR)
        thickness = 3 if "pawn" in name else 2
        cv2.rectangle(out, (x1, y1), (x2, y2), color, thickness)
        label = f"{name} {float(conf):.2f}"
        # Dark background behind label for readability
        font_scale = 0.55
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
        cv2.rectangle(out, (x1, max(0, y1 - th - 8)), (x1 + tw, y1), color, -1)
        cv2.putText(
            out,
            label,
            (x1, max(0, y1 - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (0, 0, 0),
            1,
            cv2.LINE_AA,
        )

    bc = vision_data.get("board_center_px")
    if bc:
        cx, cy = int(bc[0]), int(bc[1])
        if 0 <= cx < w and 0 <= cy < h:
            cv2.drawMarker(
                out,
                (cx, cy),
                (0, 165, 255),
                markerType=cv2.MARKER_CROSS,
                markerSize=22,
                thickness=2,
            )

    hand = vision_data.get("hand")
    if hand:
        hx, hy = int(hand[0]), int(hand[1])
        if 0 <= hx < w and 0 <= hy < h:
            cv2.circle(out, (hx, hy), 8, (255, 0, 255), 2)

    dg_dist = vision_data.get("deck_guidance_distance_px")
    # (The pre-haptic hand→deck orange line was removed: it drew every frame
    # regardless of phase, which means it kept pointing at the deck during
    # HAND_GUIDE too. The haptic HUD below draws its own cyan guidance line
    # at the *current* target — deck, pawn, or destination — so we no
    # longer need the phase-agnostic one.)

    # Locked pawn positions (HAND_GUIDE only). Drawn before the legal-
    # moves halo so the colored halo sits on top — but a thin white
    # outline pokes through when a non-legal slot is locked.
    _draw_locked_pawn_overlay(out, vision_data, H, int(ref_w), int(ref_h))

    # Legal-moves halo + destination markers (drawn under the haptic HUD
    # so the haptic line sits on top for the chosen pawn).
    _draw_legal_moves_highlight(out, vision_data, H, int(ref_w), int(ref_h))

    # Live haptic HUD (populated during both FIND_DECK and HAND_GUIDE).
    _draw_haptic_hud(out, vision_data.get("guide_haptic"), vision_data.get("hand"))

    # Top-center banner showing the currently active drawn card.
    _draw_active_card_banner(out, vision_data)

    y0 = 22
    dg_txt = f"{dg_dist:.0f}px" if dg_dist is not None else "wait"
    layout = vision_data.get("stabilized_pawn_layout") or []
    dets_all = vision_data.get("detections") or []
    homography_ok = vision_data.get("homography_ok", False)
    lines = [
        f"phase: {phase.name}",
        f"fps: {fps:.1f}  dets: {len(dets_all)}  H: {'ok' if homography_ok else 'none'}",
        f"card: {vision_data.get('stable_card_name')} val={vision_data.get('card_value')}",
        f"changed: {vision_data.get('stable_card_changed', False)}",
        f"deck_guide: {dg_txt}",
        f"wrist: {vision_data.get('wristband_present')} hand_on_board: {vision_data.get('hand_on_board')}",
        f"cover_deck: {vision_data.get('hand_covers_deck')} pawns_layout: {len(layout)}",
    ]
    for i, line in enumerate(lines):
        y = y0 + i * 20
        cv2.putText(
            out,
            line,
            (8, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )
    return out


def _reference_image_path() -> str:
    env = os.environ.get("SORRY_REF_IMAGE")
    if env and Path(env).is_file():
        return env
    for name in ("sorry_ref_3.jpg", "reference_sorry_board.jpg"):
        p = ROOT / name
        if p.is_file():
            return str(p)
    return str(ROOT / "sorry_ref_3.jpg")


def main() -> None:
    print("Booting up components...")
    # Ultralytics .pt checkpoint. Override with SORRY_YOLO_MODEL=/path/to/other.pt
    model_path = Path(os.environ.get("SORRY_YOLO_MODEL") or (ROOT / "best.pt"))
    if not model_path.is_file():
        raise FileNotFoundError(
            f"YOLO model not found: {model_path}. Place best.pt in the project "
            f"root or set SORRY_YOLO_MODEL to point at a .pt checkpoint."
        )
    models = init_vision_models(str(model_path), _reference_image_path())
    game_fsm = DemoFSM()

    # Try the OpenAI-TTS speaker first (real audio). If pygame isn't
    # installed or tts_audio/ hasn't been generated yet, fall back to
    # the no-audio stub so the demo still runs end-to-end.
    speaker = None
    if os.environ.get("SORRY_DISABLE_AUDIO", "").lower() not in ("1", "true", "yes"):
        try:
            from openai_tts_speaker import OpenAITTSSpeaker
            speaker = OpenAITTSSpeaker()
        except (ImportError, FileNotFoundError) as exc:
            print(f"[main] OpenAITTSSpeaker unavailable ({exc}); using stub.")
            speaker = None

    # Try the real BLE wristband driver. It scans + connects in a
    # background thread, so this never blocks startup; if the wristband
    # isn't powered on, the FSM's haptic writes just go nowhere until
    # it's reachable. Setting SORRY_DISABLE_BLE=1 or skipping bleak
    # falls back to the console-printing stub.
    wristband = None
    if os.environ.get("SORRY_DISABLE_BLE", "").lower() not in ("1", "true", "yes"):
        try:
            from ble_wristband import BLEHapticWristband
            wristband = BLEHapticWristband()
        except ImportError as exc:
            print(f"[main] BLEHapticWristband unavailable ({exc}); using stub.")
            wristband = None

    # Try the real perimeter tactile grid driver over USB serial. Like
    # the BLE wristband, this falls back to a print-only stub if pyserial
    # isn't installed or no Arduino-style port is plugged in.
    # SORRY_TACTILE_PORT lets you pin a specific serial path;
    # SORRY_DISABLE_TACTILE skips the attempt entirely.
    tactile = None
    if os.environ.get("SORRY_DISABLE_TACTILE", "").lower() not in ("1", "true", "yes"):
        try:
            from serial_tactile_grid import SerialTactileGrid
            tactile_port = os.environ.get("SORRY_TACTILE_PORT")
            tactile = SerialTactileGrid(port=tactile_port)
        except (ImportError, FileNotFoundError) as exc:
            print(f"[main] SerialTactileGrid unavailable ({exc}); using stub.")
            tactile = None

    hardware = HardwareController(
        speaker=speaker, wristband=wristband, tactile=tactile
    )

    cap = open_game_camera()
    last_sift_time = time.time() - 15.0
    cached_homography = None

    headless = os.environ.get("SORRY_HEADLESS", "").lower() in ("1", "true", "yes")
    if not headless:
        print("Starting Envisioning Play Loop... (q to quit)")
        cv2.namedWindow(DEBUG_WINDOW, cv2.WINDOW_NORMAL)

    cam_frame = 0
    _fps_last_time = time.monotonic()
    _fps_frame_count = 0
    _fps_display = 0.0
    # On Mac we display every frame by default (Pi VNC needed throttling; Mac
    # direct display can comfortably keep up at 25 FPS). Override with
    # SORRY_DISPLAY_STRIDE=N if you ever want to throttle.
    DISPLAY_STRIDE = max(1, int(os.environ.get("SORRY_DISPLAY_STRIDE", "1")))
    _display_tick = 0

    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            break
        cam_frame += 1
        if cam_frame % YOLO_FRAME_STRIDE != 0:
            continue

        vision_data, cached_homography, last_sift_time = process_vision(
            frame, models, cached_homography, last_sift_time
        )
        game_fsm.update(vision_data, models, hardware, time.monotonic())

        # Update rolling FPS counter for the HUD overlay (no stdout print —
        # Mac runs at the camera-paced 25 FPS comfortably so logging per-step
        # timings is just noise. Restore the print here if you ever need it.)
        _fps_frame_count += 1
        _fps_elapsed = time.monotonic() - _fps_last_time
        if _fps_elapsed >= 1.0:
            _fps_display = _fps_frame_count / _fps_elapsed
            _fps_frame_count = 0
            _fps_last_time = time.monotonic()

        if not headless:
            _display_tick += 1
            if _display_tick % DISPLAY_STRIDE == 0:
                debug_frame = _draw_debug_overlay(frame, vision_data, game_fsm.phase, _fps_display)
                try:
                    cv2.imshow(DEBUG_WINDOW, debug_frame)
                except cv2.error:
                    pass
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        # Note: no manual frame pacing. cap.read() naturally blocks until the
        # next 25 FPS frame arrives, and inference + FSM run below that budget
        # on Apple Silicon + MPS (see debug_new_model.py benchmark).

    cap.release()
    if not headless:
        cv2.destroyAllWindows()
    hardware.cleanup()


if __name__ == "__main__":
    main()
