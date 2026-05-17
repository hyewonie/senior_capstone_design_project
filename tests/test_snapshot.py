"""Stage-A smoke tests: BoardSnapshot builder, _pawns_from_layout, stub ingest flow."""
from __future__ import annotations

import io
from contextlib import redirect_stdout
from typing import Any, Dict, List

from hardware import (
    BoardSnapshot,
    HardwareController,
    _pawns_from_layout,
)
from hardware_devices import HapticWristbandStub, TactileGridStub


def _layout(*items: Dict[str, Any]) -> List[Dict[str, Any]]:
    return list(items)


def test_pawns_from_layout_fills_slots_and_pads_with_none() -> None:
    layout = _layout(
        {"color": "green", "slot": 0, "actual_coord": (1, 3), "property": "START"},
        {"color": "green", "slot": 2, "actual_coord": (6, 1), "property": "HOME"},
        {"color": "red", "slot": 0, "actual_coord": (3, 14), "property": "START"},
    )
    out = _pawns_from_layout(layout)
    assert out["green"] == ((1, 3), None, (6, 1), None)
    assert out["red"] == ((3, 14), None, None, None)
    assert out["yellow"] == (None, None, None, None)
    assert out["blue"] == (None, None, None, None)


def test_pawns_from_layout_ignores_bad_entries() -> None:
    layout = _layout(
        {"color": "green", "slot": 7, "actual_coord": (1, 3)},   # bad slot
        {"color": "purple", "slot": 0, "actual_coord": (1, 3)},  # bad color
        {"color": "green", "slot": 0, "actual_coord": [1, 3]},   # list cell ok
        {"color": "green", "slot": 1, "actual_coord": (1,)},     # bad cell shape
    )
    out = _pawns_from_layout(layout)
    assert out["green"] == ((1, 3), None, None, None)


def test_build_snapshot_pulls_from_vision_data_and_hint() -> None:
    hc = HardwareController(
        tactile=TactileGridStub(),
        wristband=HapticWristbandStub(),
    )
    vision_data = {
        "hand": (120.0, 240.5),
        "wristband_px": (300.0, 200.0),
        "deck_guidance_deck_px": (500.0, 150.0),
        "deck_guidance_distance_px": 342.1,
        "stable_card_name": "card_5",
        "card_value": 5,
        "hand_on_board": True,
        "hand_covers_deck": False,
    }
    hint = {
        "phase": "HAND_GUIDE",
        "hand_guide_target_pawn": 2,
        "hand_guide_target_cell": (7, 0),
        "active_card": 5,
    }
    layout = _layout(
        {"color": "green", "slot": 0, "actual_coord": (1, 3), "property": "START"},
    )
    snap = hc._build_snapshot(vision_data, layout, hint)
    assert isinstance(snap, BoardSnapshot)
    assert snap.phase == "HAND_GUIDE"
    assert snap.pawns["green"][0] == (1, 3)
    assert snap.hand_px == (120.0, 240.5)
    assert snap.wristband_px == (300.0, 200.0)
    assert snap.deck_px == (500.0, 150.0)
    assert snap.deck_guidance_px == 342.1
    assert snap.hand_guide_target_cell == (7, 0)
    assert snap.hand_guide_target_pawn == 2
    assert snap.card_name == "card_5"
    assert snap.card_value == 5
    assert snap.hand_on_board is True
    assert snap.hand_covers_deck is False


def test_build_snapshot_defaults_for_missing_fields() -> None:
    hc = HardwareController(
        tactile=TactileGridStub(),
        wristband=HapticWristbandStub(),
    )
    snap = hc._build_snapshot({}, [], None)
    assert snap.phase == "UNKNOWN"
    assert snap.hand_px is None
    assert snap.wristband_px is None
    assert snap.deck_px is None
    assert snap.deck_guidance_px is None
    assert snap.hand_guide_target_cell is None
    assert snap.hand_guide_target_pawn is None
    assert snap.card_name is None
    assert snap.card_value is None
    assert snap.hand_on_board is False
    assert snap.hand_covers_deck is False
    assert snap.pawns["green"] == (None, None, None, None)


def test_push_frame_streams_to_tactile_and_wristband_stubs() -> None:
    """Both stubs must print their ingest line when push_frame is called."""
    hc = HardwareController(
        tactile=TactileGridStub(),
        wristband=HapticWristbandStub(),
    )
    vision_data = {
        "hand": (10.0, 10.0),
        "wristband_px": (20.0, 20.0),
        "hand_on_board": True,
    }
    hint = {"phase": "WAIT"}
    buf = io.StringIO()
    with redirect_stdout(buf):
        snap = hc.push_frame(vision_data, [], fsm_hint=hint)
    out = buf.getvalue()
    assert "[TactileGrid.ingest]" in out
    assert "[HapticWristband.ingest]" in out
    assert snap.phase == "WAIT"


def test_ingest_prints_on_change_not_heartbeat_spam() -> None:
    """Identical snapshots shouldn't flood stdout — stubs print on change only
    (plus a rare heartbeat)."""
    hc = HardwareController(
        tactile=TactileGridStub(),
        wristband=HapticWristbandStub(),
    )
    vision_data = {"hand": (10.0, 10.0), "wristband_px": (20.0, 20.0)}
    hint = {"phase": "WAIT"}
    # Prime: one push to capture the initial "change" line, then drain stdout.
    with redirect_stdout(io.StringIO()):
        hc.push_frame(vision_data, [], fsm_hint=hint)
    # Push 5 identical ticks and confirm no ingest line is emitted.
    buf = io.StringIO()
    with redirect_stdout(buf):
        for _ in range(5):
            hc.push_frame(vision_data, [], fsm_hint=hint)
    out = buf.getvalue()
    assert "[TactileGrid.ingest]" not in out, f"unexpected spam: {out!r}"
    assert "[HapticWristband.ingest]" not in out, f"unexpected spam: {out!r}"


def test_cleanup_prints_and_stops_devices() -> None:
    hc = HardwareController(
        tactile=TactileGridStub(),
        wristband=HapticWristbandStub(),
    )
    buf = io.StringIO()
    with redirect_stdout(buf):
        hc.cleanup()
    out = buf.getvalue()
    assert "[HardwareController.cleanup]" in out
    assert "[HapticWristband.stop]" in out
    assert "[Speaker.stop]" in out
    assert "[TactileGrid.clear]" in out


if __name__ == "__main__":
    test_pawns_from_layout_fills_slots_and_pads_with_none()
    test_pawns_from_layout_ignores_bad_entries()
    test_build_snapshot_pulls_from_vision_data_and_hint()
    test_build_snapshot_defaults_for_missing_fields()
    test_push_frame_streams_to_tactile_and_wristband_stubs()
    test_ingest_prints_on_change_not_heartbeat_spam()
    test_cleanup_prints_and_stops_devices()
    print("ok")
