"""
Vision: SIFT homography, YOLO (Ultralytics best.pt on Apple Silicon), card
stabilization.

On macOS / Apple Silicon the YOLO model runs through Ultralytics + PyTorch.
Torch automatically uses the MPS (Metal) backend when available, so inference
happens on the GPU. Override with SORRY_YOLO_DEVICE=cpu if needed.
"""
from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from temporal_card import CardStabilizer, card_class_to_value, is_card_class_name
from temporal_points import StickyPoint

# Match training / data.yaml order. This list is *reconciled* against the
# loaded model's own `model.names` inside init_vision_models — if they differ,
# this list is overwritten in place so downstream consumers (main.py,
# hardware_devices.py, etc.) keep working without needing to be aware.
CLASS_NAMES: List[str] = [
    "card_deck",
    "card_5",
    "card_7",
    "card_8",
    "card_10",
    "card_11",
    "card_12",
    "card_sorry",
    "player_hand",
    "card_1",
    "red_pawn",
    "green_pawn",
    "yellow_pawn",
    "blue_pawn",
    "card_2",
    "card_3",
    "card_4",
    "wristband",
]

YOLO_IMGSZ = 640
YOLO_FRAME_STRIDE = 1  # camera is the bottleneck; process every frame
CONF_THRESH = float(os.environ.get("SORRY_CONF_THRESH", "0.25"))
IOU_THRESH = 0.45
SIFT_INTERVAL_SEC = 15.0

# "mps" (Apple Silicon GPU) | "cpu" | "cuda:0" — auto-selected in init_vision_models
# unless SORRY_YOLO_DEVICE is explicitly set.
_YOLO_DEVICE_ENV = os.environ.get("SORRY_YOLO_DEVICE")

USER_PAWN_NAME = "green_pawn"
HAND_NAMES = ("player_hand", "wristband")
PAWN_CLASS_NAMES = ("red_pawn", "green_pawn", "yellow_pawn", "blue_pawn")

_ZONE_CACHE: Optional[Dict[str, Any]] = None


def _zone_data() -> Dict[str, Any]:
    global _ZONE_CACHE
    if _ZONE_CACHE is not None:
        return _ZONE_CACHE
    comp = get_grid_components()
    slides = set(
        comp["slides_top_red"]
        + comp["slides_right_blue"]
        + comp["slides_bottom_yellow"]
        + comp["slides_left_green"]
    )
    perimeter = set(comp["perimeter"]) | slides
    _ZONE_CACHE = {
        "perimeter": perimeter,
        "green": {
            "home": set(comp["home_green"]),
            "start": set(comp["start_green"]),
            "safe": set(comp["safe_green"]),
        },
        "red": {
            "home": set(comp["home_red"]),
            "start": set(comp["start_red"]),
            "safe": set(comp["safe_red"]),
        },
        "blue": {
            "home": set(comp["home_blue"]),
            "start": set(comp["start_blue"]),
            "safe": set(comp["safe_blue"]),
        },
        "yellow": {
            "home": set(comp["home_yellow"]),
            "start": set(comp["start_yellow"]),
            "safe": set(comp["safe_yellow"]),
        },
    }
    return _ZONE_CACHE


def classify_pawn_cell(color: str, row: int, col: int) -> str:
    """START | HOME | SAFETY_ZONE | PERIMETER for that pawn color only."""
    z = _zone_data()
    cell = (row, col)
    c = z.get(color)
    if not c:
        return "PERIMETER"
    if cell in c["home"]:
        return "HOME"
    if cell in c["start"]:
        return "START"
    if cell in c["safe"]:
        return "SAFETY_ZONE"
    if cell in z["perimeter"]:
        return "PERIMETER"
    return "PERIMETER"


def live_px_to_grid_cell(
    x: float,
    y: float,
    H: Optional[np.ndarray],
    ref_w: int,
    ref_h: int,
) -> Optional[Tuple[int, int]]:
    if H is None:
        return None
    try:
        Hinv = np.linalg.inv(H)
    except np.linalg.LinAlgError:
        return None
    pt = np.array([[[x, y]]], dtype=np.float32)
    ref_pt = cv2.perspectiveTransform(pt, Hinv)
    rx, ry = float(ref_pt[0, 0, 0]), float(ref_pt[0, 0, 1])
    gw = ref_w / 16.0
    gh = ref_h / 16.0
    col = int(np.clip(rx // gw, 0, 15))
    row = int(np.clip(ry // gh, 0, 15))
    return (row, col)


def board_quad_live(
    H: Optional[np.ndarray], ref_w: int, ref_h: int
) -> Optional[np.ndarray]:
    if H is None:
        return None
    corners = np.array(
        [[[0.0, 0.0], [float(ref_w), 0.0], [float(ref_w), float(ref_h)], [0.0, float(ref_h)]]],
        dtype=np.float32,
    )
    q = cv2.perspectiveTransform(corners, H)
    return q.reshape(4, 2)


def point_in_board_quad(px: float, py: float, quad: Optional[np.ndarray]) -> bool:
    if quad is None:
        return False
    return cv2.pointPolygonTest(quad.astype(np.float32), (float(px), float(py)), False) >= 0


def iou_xyxy(
    a: Tuple[float, float, float, float],
    b: Tuple[float, float, float, float],
) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    aa = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    ba = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = aa + ba - inter
    return inter / union if union > 0 else 0.0


def _detections_by_name(
    dets: List[Tuple[int, float, float, float, float, float]],
) -> Dict[str, List[Tuple[float, float, float, float, float]]]:
    out: Dict[str, List[Tuple[float, float, float, float, float]]] = {}
    for cls_id, conf, x1, y1, x2, y2 in dets:
        if not (0 <= int(cls_id) < len(CLASS_NAMES)):
            continue
        name = CLASS_NAMES[int(cls_id)]
        out.setdefault(name, []).append((float(conf), x1, y1, x2, y2))
    return out


def hand_nearest_wristband_centers(
    dets: List[Tuple[int, float, float, float, float, float]],
    *,
    wrist_hint: Optional[Tuple[float, float]] = None,
) -> Tuple[Optional[Tuple[float, float]], Optional[Tuple[float, float]]]:
    """Return (wristband_center, nearest_player_hand_center) from raw dets.

    ``dets`` carries ``(conf, x1, y1, x2, y2)`` per detection via
    ``_detections_by_name`` — so the wristband center must be computed
    from ``(x1+x2)/2, (y1+y2)/2`` rather than unpacked out of the tuple
    directly. (The earlier version destructured the first two slots into
    ``wcx, wcy`` by mistake, pulling ``conf`` and ``x1`` instead of the
    center. That broke ``wristband_near_board`` permanently — it was
    checking whether the point ``(confidence, x1)`` lay inside the
    board quad, which is almost always False.)

    ``wrist_hint`` is an optional last-known wristband center. When the
    wristband isn't detected this frame but we have a hint, we still
    return (hint, nearest-hand-to-hint) so the downstream sticky
    stabilizer can keep the track alive through brief flicker.
    """
    byn = _detections_by_name(dets)
    wrists = byn.get("wristband") or []
    hands = byn.get("player_hand") or []

    wrist_pt: Optional[Tuple[float, float]] = None
    if wrists:
        _, wx1, wy1, wx2, wy2 = max(wrists, key=lambda t: t[0])
        wrist_pt = ((wx1 + wx2) / 2.0, (wy1 + wy2) / 2.0)

    # Choose a "reference" center for hand selection. If the wristband is
    # missing this frame, fall back to the hint so we keep picking the
    # same hand instance across a flicker.
    ref = wrist_pt if wrist_pt is not None else wrist_hint

    hand_pt: Optional[Tuple[float, float]] = None
    if hands:
        if ref is not None:
            def _d2(h: Tuple[float, float, float, float, float]) -> float:
                _, x1, y1, x2, y2 = h
                hx, hy = (x1 + x2) / 2, (y1 + y2) / 2
                return (hx - ref[0]) ** 2 + (hy - ref[1]) ** 2

            _, x1, y1, x2, y2 = min(hands, key=_d2)
        else:
            # No wristband reference at all — take highest-confidence hand.
            _, x1, y1, x2, y2 = max(hands, key=lambda t: t[0])
        hand_pt = ((x1 + x2) / 2.0, (y1 + y2) / 2.0)

    return wrist_pt, hand_pt


def _pick_torch_device() -> str:
    """Choose MPS on Apple Silicon, CUDA if present, else CPU. Env override wins."""
    if _YOLO_DEVICE_ENV:
        return _YOLO_DEVICE_ENV
    try:
        import torch  # type: ignore
    except ImportError:
        return "cpu"
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda:0"
    return "cpu"


def _load_yolo_model(model_path: str):
    """Load an Ultralytics YOLO checkpoint (.pt). Raises ImportError if the
    ``ultralytics`` package isn't installed."""
    from ultralytics import YOLO  # type: ignore
    return YOLO(model_path)


def _reconcile_class_names(model_names) -> None:
    """Mutate the module-level ``CLASS_NAMES`` in place so downstream consumers
    line up with whatever ordering the checkpoint was actually trained with.

    ``model.names`` is either a dict[int, str] (Ultralytics convention) or a
    plain list. We normalize to a list indexed by class id.
    """
    if isinstance(model_names, dict):
        nc = (max(model_names.keys()) + 1) if model_names else 0
        new_names = [model_names.get(i, "?") for i in range(nc)]
    else:
        new_names = list(model_names)

    if new_names != CLASS_NAMES:
        print(
            f"[vision_utils] Reconciling CLASS_NAMES with model.names: "
            f"{len(new_names)} classes (was {len(CLASS_NAMES)})"
        )
        CLASS_NAMES.clear()
        CLASS_NAMES.extend(new_names)


@dataclass
class VisionModels:
    # YOLO (Ultralytics)
    yolo_model: Any = None
    yolo_device: str = "cpu"
    # Reference board / SIFT
    ref_bgr: Optional[np.ndarray] = None
    ref_gray: Optional[np.ndarray] = None
    ref_kp: Any = None
    ref_desc: Any = None
    sift: Any = None
    bf: Any = None
    # Runtime state
    frame_idx: int = 0
    last_detections: List[Tuple[int, float, float, float, float, float]] = field(
        default_factory=list
    )
    stabilizer: CardStabilizer = field(default_factory=CardStabilizer)
    # Per-track point stabilizers: hold positions for ~240 ms through
    # detection dropouts so flickering YOLO hits don't cascade into
    # phase-pauses / blank HUDs. Lightly smoothed (EMA α=0.5) to damp
    # single-pixel jitter of the raw centers.
    wrist_stab: StickyPoint = field(default_factory=StickyPoint)
    hand_stab: StickyPoint = field(default_factory=StickyPoint)
    deck_stab: StickyPoint = field(default_factory=StickyPoint)


def init_vision_models(
    model_path: str, reference_board_path: str
) -> VisionModels:
    """Load the YOLO checkpoint + build the SIFT reference for homography.

    ``model_path`` is an Ultralytics ``.pt`` checkpoint (e.g. ``best.pt``).
    Device auto-selection: MPS → CUDA → CPU, unless ``SORRY_YOLO_DEVICE`` is set.
    """
    yolo = _load_yolo_model(model_path)
    device = _pick_torch_device()
    try:
        yolo.to(device)
    except Exception as e:  # noqa: BLE001 — tolerate unusable device strings
        print(f"[vision_utils] Could not move model to {device!r}: {e}. Using CPU.")
        device = "cpu"
        yolo.to("cpu")
    print(f"[vision_utils] YOLO loaded: {model_path} (device={device})")

    # Align CLASS_NAMES with the checkpoint's names dict so hardcoded indexes
    # elsewhere still match what the model actually emits.
    try:
        _reconcile_class_names(yolo.names)
    except AttributeError:
        print("[vision_utils] WARN: model has no .names; keeping hardcoded CLASS_NAMES.")

    ref_bgr = cv2.imread(reference_board_path)
    ref_gray = None
    ref_kp = ref_desc = None
    sift = None
    bf = None
    if ref_bgr is not None:
        ref_gray = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2GRAY)
        sift = cv2.SIFT_create(nfeatures=2000)
        ref_kp, ref_desc = sift.detectAndCompute(ref_gray, None)
        bf = cv2.BFMatcher(cv2.NORM_L2)
    return VisionModels(
        yolo_model=yolo,
        yolo_device=device,
        ref_bgr=ref_bgr,
        ref_gray=ref_gray,
        ref_kp=ref_kp,
        ref_desc=ref_desc,
        sift=sift,
        bf=bf,
    )


def _run_yolo(
    frame: np.ndarray, m: VisionModels
) -> List[Tuple[int, float, float, float, float, float]]:
    """Run one frame through Ultralytics YOLO. Returns
    ``[(cls_id, conf, x1, y1, x2, y2), ...]`` in the *original* image pixel
    space — same contract as the old TFLite pipeline.
    """
    if m.yolo_model is None:
        return []
    # Ultralytics accepts BGR numpy arrays directly and handles letterboxing,
    # BGR→RGB conversion, NMS, and un-letterboxing internally.
    #
    # IMPORTANT: agnostic_nms=False (class-aware NMS) is required by the
    # downstream FSM. The `hand_covers_deck` signal (see process_vision below)
    # computes IoU between the `player_hand` bbox and the `card_deck` bbox —
    # those two detections must be allowed to coexist even when they overlap
    # heavily (that's literally the event we're trying to detect). Class-
    # agnostic NMS would suppress the weaker of the two and break the signal.
    # Ultralytics' default is False, but we set it explicitly to guard against
    # upstream default changes.
    results = m.yolo_model(
        frame,
        imgsz=YOLO_IMGSZ,
        conf=CONF_THRESH,
        iou=IOU_THRESH,
        agnostic_nms=False,
        device=m.yolo_device,
        verbose=False,
    )
    if not results:
        return []
    boxes = results[0].boxes
    if boxes is None or len(boxes) == 0:
        return []
    xyxy = boxes.xyxy.detach().cpu().numpy()
    conf = boxes.conf.detach().cpu().numpy()
    cls = boxes.cls.detach().cpu().numpy().astype(int)
    out: List[Tuple[int, float, float, float, float, float]] = []
    for i in range(len(xyxy)):
        x1, y1, x2, y2 = xyxy[i]
        out.append(
            (int(cls[i]), float(conf[i]), float(x1), float(y1), float(x2), float(y2))
        )
    return out


def _homography_from_frame(
    frame: np.ndarray, m: VisionModels
) -> Optional[np.ndarray]:
    if m.ref_gray is None or m.sift is None or m.bf is None:
        return None
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    kp2, des2 = m.sift.detectAndCompute(gray, None)
    if des2 is None or m.ref_desc is None:
        return None
    matches = m.bf.knnMatch(m.ref_desc, des2, k=2)
    good = [a for a, b in matches if a.distance < 0.75 * b.distance]
    if len(good) < 8:
        return None
    pts_ref = np.float32([m.ref_kp[dm.queryIdx].pt for dm in good]).reshape(-1, 1, 2)
    pts_live = np.float32([kp2[dm.trainIdx].pt for dm in good]).reshape(-1, 1, 2)
    H, _ = cv2.findHomography(pts_ref, pts_live, cv2.RANSAC, 5.0)
    return H


def _center_of_board_px(
    H: Optional[np.ndarray], models: VisionModels, w: int, h: int
) -> Tuple[float, float]:
    if H is None or models.ref_bgr is None:
        return (w / 2, h / 2)
    rh, rw = models.ref_bgr.shape[:2]
    pts = np.array([[[rw / 2, rh / 2]]], dtype=np.float32)
    try:
        t = cv2.perspectiveTransform(pts, H)
        return float(t[0, 0, 0]), float(t[0, 0, 1])
    except cv2.error:
        return (w / 2, h / 2)


def compute_deck_guidance_distance_px(
    dets: List[Tuple[int, float, float, float, float, float]],
) -> Tuple[Optional[float], Optional[Tuple[float, float]], Optional[Tuple[float, float]]]:
    """
    Pixel distance from the **player_hand** closest to **wristband** → **card_deck** center.

    Waits (returns ``None`` distances) if any of: no ``wristband``, no ``player_hand``,
    or no ``card_deck`` detection.

    Returns:
        ``(distance_px or None, hand_xy or None, deck_xy or None)``
    """
    wrists: List[Tuple[float, float, float]] = []
    hands: List[Tuple[float, float, float]] = []
    decks: List[Tuple[float, float, float]] = []
    for cls_id, conf, x1, y1, x2, y2 in dets:
        if not (0 <= int(cls_id) < len(CLASS_NAMES)):
            continue
        name = CLASS_NAMES[int(cls_id)]
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        c = float(conf)
        if name == "wristband":
            wrists.append((cx, cy, c))
        elif name == "player_hand":
            hands.append((cx, cy, c))
        elif name == "card_deck":
            decks.append((cx, cy, c))

    if not wrists or not hands or not decks:
        return None, None, None

    wcx, wcy, _ = max(wrists, key=lambda t: t[2])

    def _d2w(h: Tuple[float, float, float]) -> float:
        dx, dy = h[0] - wcx, h[1] - wcy
        return dx * dx + dy * dy

    nearest_hand = min(hands, key=_d2w)
    hx, hy, _ = nearest_hand

    dcx, dcy, _ = max(decks, key=lambda t: t[2])

    dist = math.hypot(hx - dcx, hy - dcy)
    return dist, (hx, hy), (dcx, dcy)


def _best_card_class(dets: List[Tuple[int, float, float, float, float, float]]) -> Optional[int]:
    best: Optional[Tuple[float, int]] = None
    for cls_id, conf, *_ in dets:
        name = CLASS_NAMES[cls_id] if 0 <= cls_id < len(CLASS_NAMES) else ""
        if not is_card_class_name(name):
            continue
        if name == "card_deck":
            continue
        if best is None or conf > best[0]:
            best = (conf, cls_id)
    return best[1] if best else None


def process_vision(
    frame: np.ndarray,
    models: VisionModels,
    cached_homography: Optional[np.ndarray],
    last_sift_time: float,
) -> Tuple[Dict[str, Any], Optional[np.ndarray], float]:
    """
    Returns vision_data dict, updated homography, updated last_sift_time.

    Call **once per downsampled camera tick** (e.g. every YOLO_FRAME_STRIDE frames);
    YOLO and stabilization advance once per call at ~webcam_fps / stride.
    """
    models.frame_idx += 1
    h, w = frame.shape[:2]
    now = time.time()
    H = cached_homography
    if (
        models.ref_gray is not None
        # and H is None  # demo: compute once on first frame, never refresh again
        and (H is None or now - last_sift_time >= SIFT_INTERVAL_SEC)
    ):
        new_h = _homography_from_frame(frame, models)
        if new_h is not None:
            H = new_h
            last_sift_time = now

    inference_ran = True
    try:
        models.last_detections = _run_yolo(frame, models)
    except Exception:
        pass

    dets = models.last_detections
    board_cx, board_cy = _center_of_board_px(H, models, w, h)
    ref_w = ref_h = 1
    if models.ref_bgr is not None:
        ref_h, ref_w = models.ref_bgr.shape[:2]

    quad = board_quad_live(H, ref_w, ref_h)

    # Raw per-frame centers. Feed the last sticky wristband as a hint so a
    # brief flicker doesn't force us to re-pick a different nearby hand.
    raw_wrist, raw_hand = hand_nearest_wristband_centers(
        # ``last_known`` (vs ``last``) persists indefinitely past the
        # hold-frames window — so even when the wristband has been
        # missing for many seconds, we still prefer the player_hand
        # closest to where the wristband was last seen. This keeps the
        # hand-guide pipeline working through long wristband dropouts.
        dets, wrist_hint=models.wrist_stab.last_known
    )
    # Route both through sticky-point stabilizers: hold last-known centers
    # for a few frames across detection dropouts and smooth single-pixel
    # jitter via a one-pole EMA. This is what keeps HAND_GUIDE unpaused
    # and the haptic HUD alive when YOLO misses the wristband for a frame.
    wrist_pt = models.wrist_stab.update(raw_wrist)
    hand_pt = models.hand_stab.update(raw_hand)
    # ``wristband_present`` keeps the original semantics (live + hold
    # window only) because the 10 s wristband-lost watchdog needs to
    # actually flip to False on a real disengagement to fire.
    wristband_present = wrist_pt is not None

    # ``*_geom`` falls back to the *persistent* last-known position
    # past the hold_frames window. This is what keeps HAND_GUIDE
    # active during ACQUIRE_PIECE / MOVE_TO_DESTINATION when the
    # wristband or hand briefly isn't detected (e.g. wrist cuff
    # rotates out of frame, hand is below palm height, motion blur).
    # The wristband-lost watchdog still clears last_known on a real
    # 10 s+ absence via reset_session, so the persistence has a
    # natural ceiling.
    wrist_geom = wrist_pt or models.wrist_stab.last_known
    hand_geom = hand_pt or models.hand_stab.last_known

    hand_on_board = False
    if hand_geom is not None:
        hand_on_board = point_in_board_quad(hand_geom[0], hand_geom[1], quad)

    wristband_near_board = False
    if wrist_geom is not None:
        wristband_near_board = point_in_board_quad(wrist_geom[0], wrist_geom[1], quad)

    byn = _detections_by_name(dets)
    deck_boxes = byn.get("card_deck") or []
    card_deck_visible = len(deck_boxes) > 0
    best_hand_box: Optional[Tuple[float, float, float, float]] = None
    if wrist_pt and (byn.get("player_hand") or []):
        wcx, wcy = wrist_pt

        def _hd(hbox: Tuple[float, float, float, float, float]) -> float:
            _, x1, y1, x2, y2 = hbox
            hx, hy = (x1 + x2) / 2, (y1 + y2) / 2
            return (hx - wcx) ** 2 + (hy - wcy) ** 2

        bh = min(byn["player_hand"], key=_hd)
        _, x1, y1, x2, y2 = bh
        best_hand_box = (x1, y1, x2, y2)

    hand_deck_iou = 0.0
    if best_hand_box and deck_boxes:
        _, dx1, dy1, dx2, dy2 = max(deck_boxes, key=lambda t: t[0])
        dbox = (dx1, dy1, dx2, dy2)
        hand_deck_iou = iou_xyxy(best_hand_box, dbox)

    hand_covers_deck = (not card_deck_visible) or (hand_deck_iou >= 0.05)

    pawn_pts: List[Tuple[float, float]] = []
    pawn_observations: Dict[str, List[Tuple[int, int]]] = {
        "green": [],
        "red": [],
        "yellow": [],
        "blue": [],
    }
    pawn_bboxes_by_color: Dict[str, List[Tuple[float, float, float, float]]] = {
        "green": [],
        "red": [],
        "yellow": [],
        "blue": [],
    }
    pawn_observations_raw: List[Dict[str, Any]] = []

    name_to_color = {
        "green_pawn": "green",
        "red_pawn": "red",
        "yellow_pawn": "yellow",
        "blue_pawn": "blue",
    }
    for cls_id, conf, x1, y1, x2, y2 in dets:
        name = CLASS_NAMES[cls_id] if 0 <= cls_id < len(CLASS_NAMES) else ""
        if name not in name_to_color:
            continue
        color = name_to_color[name]
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        cell = live_px_to_grid_cell(cx, cy, H, ref_w, ref_h)
        if cell is None:
            continue
        prop = classify_pawn_cell(color, cell[0], cell[1])
        pawn_observations[color].append(cell)
        pawn_bboxes_by_color[color].append((x1, y1, x2, y2))
        if color == "green":
            pawn_pts.append((cx, cy))
        pawn_observations_raw.append(
            {
                "class_name": name,
                "color": color,
                "bbox": (x1, y1, x2, y2),
                "actual_coord": cell,
                "property": prop,
                "conf": float(conf),
            }
        )

    card_obs = _best_card_class(dets)
    stab_out = models.stabilizer.update(card_obs)

    sid = models.stabilizer.committed_class_id
    stable_name = CLASS_NAMES[sid] if sid is not None else None
    stable_changed = bool(stab_out.stable_changed)
    raw_card = stab_out.raw_class_id

    card_val = card_class_to_value(stable_name) if stable_name else None

    dist_center = 0.0
    if hand_pt:
        dist_center = math.dist(hand_pt, (board_cx, board_cy))
    hand_near_center = dist_center < 0.15 * math.hypot(w, h)

    dist_pawn = float("inf")
    if hand_pt and pawn_pts:
        dist_pawn = min(math.dist(hand_pt, p) for p in pawn_pts)

    # Deck guidance — always use the already-stabilized ``hand_pt`` as the
    # hand endpoint, and stabilize the deck center the same way so a
    # single frame without a ``card_deck`` detection doesn't null out the
    # whole proximity cue. The raw per-frame deck center is the
    # highest-confidence ``card_deck`` box center (if any).
    raw_deck_pt: Optional[Tuple[float, float]] = None
    if deck_boxes:
        _, dx1, dy1, dx2, dy2 = max(deck_boxes, key=lambda t: t[0])
        raw_deck_pt = ((dx1 + dx2) / 2.0, (dy1 + dy2) / 2.0)
    dg_deck = models.deck_stab.update(raw_deck_pt)
    dg_hand = hand_pt
    dg_dist: Optional[float] = None
    if dg_hand is not None and dg_deck is not None:
        dg_dist = math.hypot(dg_hand[0] - dg_deck[0], dg_hand[1] - dg_deck[1])

    vision_data: Dict[str, Any] = {
        # ``hand`` is what the haptic engine uses as ``hand_px``.
        # Falling back to ``hand_geom`` (last_known persistent value)
        # past the hold_frames window keeps the haptic engine producing
        # a non-zero duty during HAND_GUIDE even when YOLO misses the
        # player_hand class for an extended stretch.
        "hand": hand_geom,
        "wristband_px": wrist_pt,
        "user_pawns": pawn_pts,
        "pawn_observations": pawn_observations,
        "pawn_observations_raw": pawn_observations_raw,
        "pawn_bboxes_by_color": pawn_bboxes_by_color,
        "detections": dets,
        "stable_card_name": stable_name,
        "card_value": card_val,
        "stable_card_changed": stable_changed,
        "raw_card_class_id": raw_card,
        "board_center_px": (board_cx, board_cy),
        "dist_hand_center": dist_center,
        "hand_center": hand_near_center,
        "dist_hand_pawn": dist_pawn,
        "inference_ran": inference_ran,
        "homography": H,
        "deck_guidance_distance_px": dg_dist,
        "deck_guidance_hand_px": dg_hand,
        "deck_guidance_deck_px": dg_deck,
        "board_quad_live": quad,
        "wristband_present": wristband_present,
        "wristband_near_board": wristband_near_board,
        "hand_on_board": hand_on_board,
        "card_deck_visible": card_deck_visible,
        "hand_deck_iou": hand_deck_iou,
        "hand_covers_deck": hand_covers_deck,
        "ref_board_size": (ref_w, ref_h),
        "homography_ok": H is not None,
    }
    return vision_data, H, last_sift_time


def get_grid_components():
    """
    Returns a dictionary mapping component names to their 16x16 grid coordinates.
    Format: (row, col)
    Top-Left (Green) is (0,0)
    """
    components = {
        "perimeter": set(
            [(0, c) for c in range(16)]
            + [(r, 15) for r in range(16)]
            + [(15, c) for c in range(16)]
            + [(r, 0) for r in range(16)]
        ),
        "slides_top_red": [
            (0, 1),
            (0, 2),
            (0, 3),
            (0, 4),
            (0, 9),
            (0, 10),
            (0, 11),
            (0, 12),
            (0, 13),
        ],
        "slides_right_blue": [
            (1, 15),
            (2, 15),
            (3, 15),
            (4, 15),
            (9, 15),
            (10, 15),
            (11, 15),
            (12, 15),
            (13, 15),
        ],
        "slides_bottom_yellow": [
            (15, 14),
            (15, 13),
            (15, 12),
            (15, 11),
            (15, 6),
            (15, 5),
            (15, 4),
            (15, 3),
            (15, 2),
        ],
        "slides_left_green": [
            (14, 0),
            (13, 0),
            (12, 0),
            (11, 0),
            (6, 0),
            (5, 0),
            (4, 0),
            (3, 0),
            (2, 0),
        ],
        "safe_green": [(1, 2), (2, 2), (3, 2), (4, 2), (5, 2)],
        "start_green": [
            (1, 3),
            (1, 4),
            (1, 5),
            (2, 3),
            (2, 4),
            (2, 5),
            (3, 3),
            (3, 4),
            (3, 5),
        ],
        "home_green": [(6, 1), (7, 1), (6, 2), (7, 2), (6, 3), (7, 3)],
        "safe_red": [(2, 14), (2, 13), (2, 12), (2, 11), (2, 10)],
        "start_red": [
            (3, 12),
            (4, 12),
            (5, 12),
            (3, 13),
            (4, 13),
            (5, 13),
            (3, 14),
            (4, 14),
            (5, 14),
        ],
        "home_red": [(1, 8), (1, 9), (2, 8), (2, 9), (3, 8), (3, 9)],
        "safe_blue": [(14, 13), (13, 13), (12, 13), (11, 13), (10, 13)],
        "start_blue": [
            (12, 10),
            (13, 10),
            (14, 10),
            (12, 11),
            (13, 11),
            (14, 11),
            (12, 12),
            (13, 12),
            (14, 12),
        ],
        "home_blue": [(8, 12), (9, 12), (8, 13), (9, 13), (8, 14), (9, 14)],
        "safe_yellow": [(13, 1), (13, 2), (13, 3), (13, 4), (13, 5)],
        "start_yellow": [
            (10, 1),
            (10, 2),
            (10, 3),
            (11, 1),
            (11, 2),
            (11, 3),
            (12, 1),
            (12, 2),
            (12, 3),
        ],
        "home_yellow": [(14, 6), (14, 7), (12, 6), (13, 6), (12, 7), (13, 7)],
    }

    all_slides = set(
        components["slides_top_red"]
        + components["slides_right_blue"]
        + components["slides_bottom_yellow"]
        + components["slides_left_green"]
    )
    components["perimeter"] = list(components["perimeter"] - all_slides)
    return components


def rotate_coords(coords, steps):
    """Rotates a list of (row, col) coordinates by 90 degrees clockwise 'steps' times."""
    rotated_coords = []
    for r, c in coords:
        new_r, new_c = r, c
        for _ in range(steps % 4):
            temp_r = new_r
            new_r = new_c
            new_c = 15 - temp_r
        rotated_coords.append((new_r, new_c))
    return rotated_coords


def detect_board_orientation(test_img, matrix, cell_w, cell_h):
    """
    Dynamically detects the board rotation by checking the color of the
    Top-Left Start circle in the live camera feed.
    """
    target_row, target_col = 3.5, 4.5

    px = (target_col * cell_w) + (cell_w / 2)
    py = (target_row * cell_h) + (cell_h / 2)

    pts_np = np.array([[[px, py]]], dtype=np.float32)
    transformed_pt = cv2.perspectiveTransform(pts_np, matrix)
    cx, cy = int(transformed_pt[0][0][0]), int(transformed_pt[0][0][1])

    h, w, _ = test_img.shape
    span = 5
    y1, y2 = max(0, cy - span), min(h, cy + span)
    x1, x2 = max(0, cx - span), min(w, cx + span)
    patch = test_img[y1:y2, x1:x2]

    hsv_patch = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    median_hue = np.median(hsv_patch[:, :, 0])

    if median_hue < 15 or median_hue > 165:
        return 3
    if 15 <= median_hue < 45:
        return 1
    if 45 <= median_hue < 90:
        return 0
    return 2
