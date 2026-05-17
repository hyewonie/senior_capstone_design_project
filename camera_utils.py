"""
Camera selection for Envisioning Play on macOS.

The Pi 5 rig used an external USB webcam configured for
  MJPG / 1280 x 720 / 25 fps

Env overrides:
    SORRY_CAMERA_INDEX=N       Skip probing; use index N directly.
    SORRY_STRICT_CAMERA=0      Tolerate a cam that doesn't accept the full
                                spec (useful for quick testing with FaceTime).
"""
from __future__ import annotations

import os
import sys
from typing import Optional, Tuple

import cv2

TARGET_WIDTH = 1280
TARGET_HEIGHT = 720
TARGET_FPS = 25
TARGET_FOURCC = "MJPG"

# Indices scanned when SORRY_CAMERA_INDEX is not set.
PROBE_INDICES = (0, 1, 2, 3)


def _fourcc_to_str(code: int) -> str:
    if code <= 0:
        return "????"
    try:
        return "".join(chr((int(code) >> (8 * i)) & 0xFF) for i in range(4))
    except Exception:
        return f"0x{int(code):08x}"


def _open_raw(index: int) -> Optional[cv2.VideoCapture]:
    """Open a camera at the given index, preferring AVFoundation on macOS."""
    if sys.platform == "darwin":
        cap = cv2.VideoCapture(index, cv2.CAP_AVFOUNDATION)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(index)
    else:
        cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        cap.release()
        return None
    return cap


def _configure(cap: cv2.VideoCapture) -> Tuple[bool, dict]:
    """Apply the target settings, pump a frame, then read back actual values.

    Returns (match, details). match=True iff the cam reports MJPG / 1280x720 /
    25fps and a real frame came through.
    """
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*TARGET_FOURCC))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, TARGET_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, TARGET_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, TARGET_FPS)
    try:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    except cv2.error:
        pass

    # Pump a frame so AVFoundation actually negotiates the new format.
    ok, _ = cap.read()
    actual = {
        "fourcc": _fourcc_to_str(int(cap.get(cv2.CAP_PROP_FOURCC))),
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "fps": round(cap.get(cv2.CAP_PROP_FPS) or 0, 1),
        "first_frame_ok": bool(ok),
    }
    fourcc_ok = actual["fourcc"].upper() == TARGET_FOURCC
    if sys.platform == "darwin" and actual["fourcc"] == "????":
        fourcc_ok = True
    match = (
        fourcc_ok
        and actual["width"] == TARGET_WIDTH
        and actual["height"] == TARGET_HEIGHT
        and abs(actual["fps"] - TARGET_FPS) < 1.0
        and actual["first_frame_ok"]
    )
    return match, actual


def _strict_mode() -> bool:
    return os.environ.get("SORRY_STRICT_CAMERA", "1").lower() not in ("0", "false", "no")


def open_game_camera() -> cv2.VideoCapture:
    """Open the external USB cam at MJPG / 1280 x 720 / 25 fps.

    - If SORRY_CAMERA_INDEX is set, opens exactly that index.
    - Otherwise probes indices 0-3 and picks the first one whose actual
      reported format matches the spec — this is the fingerprint of the
      external USB cam (FaceTime HD rejects MJPG @ 25 fps, so it gets skipped).

    With strict mode on (default), raises RuntimeError when no camera
    reports the target spec. Set SORRY_STRICT_CAMERA=0 to accept the first
    openable camera with best-effort hints instead.
    """
    strict = _strict_mode()
    explicit = os.environ.get("SORRY_CAMERA_INDEX")

    if explicit is not None:
        try:
            idx = int(explicit)
        except ValueError as e:
            raise RuntimeError(
                f"SORRY_CAMERA_INDEX={explicit!r} is not an integer"
            ) from e
        cap = _open_raw(idx)
        if cap is None:
            raise RuntimeError(f"Could not open camera at SORRY_CAMERA_INDEX={idx}")
        ok, actual = _configure(cap)
        print(f"[camera] index={idx}  {actual}")
        if strict and not ok:
            cap.release()
            raise RuntimeError(
                f"Camera at index {idx} did not accept "
                f"MJPG/{TARGET_WIDTH}x{TARGET_HEIGHT}/{TARGET_FPS}fps. "
                f"Reported: {actual}. Unplug FaceTime HD, pick a different "
                f"SORRY_CAMERA_INDEX, or set SORRY_STRICT_CAMERA=0."
            )
        return cap

    # Probe
    probe_log = []
    matches = []
    non_matches = []
    for idx in PROBE_INDICES:
        cap = _open_raw(idx)
        if cap is None:
            probe_log.append(f"  [{idx}] not opened")
            continue
        ok, actual = _configure(cap)
        tag = "MATCH" if ok else "no-match"
        probe_log.append(f"  [{idx}] {actual}  {tag}")
        if ok:
            matches.append((idx, cap))
            break  # Stop at first match
        non_matches.append((idx, cap))

    print("[camera] probe:")
    for line in probe_log:
        print(line)

    if matches:
        idx, cap = matches[0]
        print(f"[camera] selected index {idx} (MJPG {TARGET_WIDTH}x{TARGET_HEIGHT} @ {TARGET_FPS} fps)")
        # Release non-matching cameras that were opened for probing
        for _, other_cap in non_matches:
            other_cap.release()
        return cap

    # No exact match — clean up and either fail or fall back
    if strict:
        for _, other_cap in non_matches:
            other_cap.release()
        raise RuntimeError(
            "No camera accepted MJPG/"
            f"{TARGET_WIDTH}x{TARGET_HEIGHT}/{TARGET_FPS}fps on indices "
            f"{list(PROBE_INDICES)}. Plug in the external USB cam used on the "
            "Pi (Mac built-in FaceTime HD rejects this combo). "
            "Set SORRY_STRICT_CAMERA=0 to accept best-effort defaults."
        )

    # Fallback: reuse the first openable camera
    if non_matches:
        idx, cap = non_matches[0]
        for _, other_cap in non_matches[1:]:
            other_cap.release()
        print(f"[camera] falling back to index {idx} with non-ideal settings")
        return cap

    raise RuntimeError(
        "No cameras found on indices 0-3. Check macOS camera permission under "
        "System Settings -> Privacy & Security -> Camera."
    )
