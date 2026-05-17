"""
BLEHapticWristband talks to the XIAO nRF52840 Sense wristband over BLE.

Hardware
--------
Seeed Studio XIAO nRF52840 Sense + ERM motor on a perfboard, running a
custom Adafruit Bluefruit Arduino sketch that exposes a single GATT
service:

    Service: 12345678-1234-5678-1234-56789abcdef0
    Characteristic: abcdef01-1234-5678-1234-56789abcdef0

The characteristic accepts a single uint8 byte representing a haptic
stage. Pulse rendering (the on/off time-modulation that gives different
stages their distinct feels) happens entirely on the firmware side, so
this driver only needs to push a stage byte whenever the desired
intensity changes.

Threading model
---------------
The FSM main loop is synchronous (vision + game logic tick at ~25 FPS),
but bleak is async. We run a dedicated asyncio event loop in a
background daemon thread. The loop:

    1. Scans for a peripheral whose advertised name starts with "Wrist"
       (matches both "Wrist" and the truncated "Wristband").
    2. Connects.
    3. Polls a thread-safe slot at ~50 Hz and writes the latest stage
       byte to the GATT characteristic *only* when it changes. A 500 ms
       watchdog refresh re-sends the current value even without a
       change to recover from any dropped packet.
    4. On disconnect or scan failure, sleeps and retries.

"""
from __future__ import annotations

import asyncio
import threading
import time
from typing import TYPE_CHECKING, Any, Optional

from hardware_devices import HapticWristband

if TYPE_CHECKING:  # avoid a runtime import cycle hardware → guide
    from guide_hand import HapticState

try:
    from bleak import BleakClient, BleakScanner  # type: ignore
    from bleak.backends.device import BLEDevice  # type: ignore
except ImportError:  # pragma: no cover
    BleakClient = None  # type: ignore
    BleakScanner = None  # type: ignore
    BLEDevice = None  # type: ignore


# --- Firmware-side constants. Edit these to match the Arduino sketch. ---
SERVICE_UUID = "12345678-1234-5678-1234-56789abcdef0"
CHAR_UUID = "abcdef01-1234-5678-1234-56789abcdef0"
ADVERTISED_NAME_PREFIX = "Wrist"  # matches "Wrist" or "Wristband"

STAGE_BYTE_OFF = 0
STAGE_BYTE_CONTINUOUS = 9  # the latch saturation byte (duty=255 case)

# --- Driver behavior ---
SCAN_TIMEOUT_SEC = 8.0
RECONNECT_FAST_SEC = 2.0     # retry interval after a fresh disconnect
RECONNECT_SLOW_SEC = 15.0    # retry interval once we're confident the
                             # wristband isn't on (after several misses)
SLOW_AFTER_N_FAILED_SCANS = 3
WATCHDOG_SEC = 0.5            # re-send latest byte even if unchanged
POLL_INTERVAL_SEC = 0.02      # ~50 Hz polling, only writes on change


def haptic_state_to_byte(state: "HapticState") -> int:
    """Map a ``HapticState`` to the single-byte wire value the firmware
    expects. See module docstring for encoding."""
    duty = int(getattr(state, "duty", 0))
    if duty <= 0:
        return STAGE_BYTE_OFF
    if duty >= 255:
        return STAGE_BYTE_CONTINUOUS
    s = max(0, min(7, int(getattr(state, "stage", 0))))
    return s + 1  # 1..8


class BLEHapticWristband(HapticWristband):
    """BLE driver for the XIAO nRF52840 Sense wristband."""

    def __init__(
        self,
        *,
        name_prefix: str = ADVERTISED_NAME_PREFIX,
        char_uuid: str = CHAR_UUID,
    ) -> None:
        if BleakClient is None:
            raise ImportError(
                "bleak is required for BLEHapticWristband; install with "
                "`pip install bleak`"
            )
        self._name_prefix = name_prefix
        self._char_uuid = char_uuid

        self._byte_lock = threading.Lock()
        self._desired_byte = STAGE_BYTE_OFF
        self._stop_event = threading.Event()
        self._connected = False
        # Track repeated failures so we can dedupe the "wristband not
        # found" message and slow down the scan retry interval. Reset
        # whenever a connection is successfully established.
        self._consecutive_scan_failures = 0
        self._fallback_announced = False

        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._thread = threading.Thread(
            target=self._run_event_loop,
            daemon=True,
            name="BLEHapticWristband",
        )
        self._thread.start()
        print("[BLEHapticWristband] background BLE thread started")

    # ------------------------------------------------------------------ #
    # HapticWristband interface (sync, called from FSM)
    # ------------------------------------------------------------------ #
    def set_haptic_state(self, state: "HapticState") -> None:
        """Per-tick state push from the FSM. Just updates the desired-byte
        slot — actual BLE write happens on the background thread."""
        with self._byte_lock:
            self._desired_byte = haptic_state_to_byte(state)

    # The rest are legacy / event-driven methods. The new haptic path is
    # set_haptic_state, so these are intentionally no-ops here. (The
    # console-printing stub still uses them for debug.)
    def stop(self) -> None:
        print("[BLEHapticWristband] stopping")
        self._stop_event.set()
        with self._byte_lock:
            self._desired_byte = STAGE_BYTE_OFF
        if self._thread.is_alive():
            self._thread.join(timeout=3.0)

    def pulse(self, duration_ms: int = 120, intensity: float = 0.6) -> None:
        pass

    def play_pattern(self, name: str) -> None:
        pass

    def set_proximity_intensity(self, level: float) -> None:
        pass

    def set_deck_guidance_distance(self, distance_px: Optional[float]) -> None:
        pass

    def guide_card_deck(self, active: bool) -> None:
        pass

    def resolve_sorry(self) -> None:
        pass

    def hand_guide(
        self, pawn_index: int, dest_cell: Any, *, active: bool = True
    ) -> None:
        pass

    def ingest(self, snap: Any) -> None:
        pass

    def process_event(self, payload: Any) -> None:
        pass

    @property
    def connected(self) -> bool:
        return self._connected

    # ------------------------------------------------------------------ #
    # Async background event loop
    # ------------------------------------------------------------------ #
    def _run_event_loop(self) -> None:
        self._loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self._loop)
        try:
            self._loop.run_until_complete(self._main())
        except Exception as exc:  # noqa: BLE001
            print(f"[BLEHapticWristband] background loop crashed: {exc}")
        finally:
            try:
                self._loop.close()
            except Exception:
                pass

    async def _main(self) -> None:
        while not self._stop_event.is_set():
            try:
                await self._connect_and_serve()
            except Exception as exc:  # noqa: BLE001
                print(f"[BLEHapticWristband] connect/serve error: {exc}")
            if self._stop_event.is_set():
                break
            # Back off harder once it's clear the wristband isn't
            # advertising — drops the scanner duty cycle and stops the
            # console from filling up. As soon as a real connection
            # happens, the fail counter is reset and we go back to a
            # snappy 2 s retry on the next disconnect.
            if self._consecutive_scan_failures >= SLOW_AFTER_N_FAILED_SCANS:
                delay = RECONNECT_SLOW_SEC
            else:
                delay = RECONNECT_FAST_SEC
            await asyncio.sleep(delay)

    async def _connect_and_serve(self) -> None:
        device = await self._scan_for_wristband()
        if device is None:
            return  # back off in _main and rescan
        print(
            f"[BLEHapticWristband] connecting to {device.name!r} "
            f"@ {device.address}"
        )
        async with BleakClient(device, timeout=10.0) as client:
            self._connected = True
            # Loud, dedupe-resetting message — a successful connect ends
            # the visualization-only mode, so we want it to stand out
            # against the silent scan log.
            print(
                "[BLEHapticWristband] >>> CONNECTED — haptic motor active"
            )
            self._consecutive_scan_failures = 0
            self._fallback_announced = False
            try:
                await self._serve_loop(client)
            finally:
                self._connected = False
                # Best-effort motor-off before tearing down. The firmware
                # is supposed to detect link loss and zero the motor on
                # its own, but explicit is cheap.
                if client.is_connected:
                    try:
                        await client.write_gatt_char(
                            self._char_uuid,
                            bytes([STAGE_BYTE_OFF]),
                            response=False,
                        )
                    except Exception:
                        pass
        # Reset suppression so the next attempt's failures get printed
        # again — useful when the wristband flickers off mid-demo.
        print("[BLEHapticWristband] disconnected")

    async def _scan_for_wristband(self) -> Optional["BLEDevice"]:
        prefix = self._name_prefix.lower()
        target_uuid = SERVICE_UUID.lower()
        # Print verbose diagnostics on the very first scan so the user
        # can see *what* bleak is actually finding. After the first
        # attempt we go quiet to avoid spamming the console.
        verbose = (
            self._consecutive_scan_failures == 0
            and not self._fallback_announced
        )
        if verbose:
            print(
                f"[BLEHapticWristband] scanning for {SCAN_TIMEOUT_SEC:.0f}s "
                f"(matching either service UUID {SERVICE_UUID} or any "
                f"advertiser whose name starts with "
                f"{self._name_prefix!r})…"
            )

        # ``return_adv=True`` (bleak ≥ 0.21) returns a dict of
        # ``{address: (BLEDevice, AdvertisementData)}`` so we can
        # filter by the *advertised* service UUIDs — much more
        # reliable than name matching, since macOS sometimes drops
        # the scan-response packet that carries the name even when
        # the advertising packet itself (which carries the service
        # UUID) is received cleanly.
        try:
            result = await BleakScanner.discover(
                timeout=SCAN_TIMEOUT_SEC, return_adv=True
            )
            devices_with_adv = list(result.values())
        except TypeError:
            # Older bleak — no advertisement data, name match only.
            try:
                devices = await BleakScanner.discover(timeout=SCAN_TIMEOUT_SEC)
            except Exception as exc:  # noqa: BLE001
                print(f"[BLEHapticWristband] scan failed: {exc}")
                self._consecutive_scan_failures += 1
                return None
            devices_with_adv = [(d, None) for d in devices]
        except Exception as exc:  # noqa: BLE001
            print(f"[BLEHapticWristband] scan failed: {exc}")
            self._consecutive_scan_failures += 1
            return None

        def _has_target_uuid(adv: Any) -> bool:
            if adv is None:
                return False
            uuids = getattr(adv, "service_uuids", None) or []
            return any((u or "").lower() == target_uuid for u in uuids)

        if verbose:
            named = [(d, adv) for d, adv in devices_with_adv if d.name]
            unnamed = [(d, adv) for d, adv in devices_with_adv if not d.name]
            print(
                f"[BLEHapticWristband] scan complete: "
                f"{len(named)} named device(s), {len(unnamed)} unnamed"
            )
            for d, adv in named:
                tags = []
                if _has_target_uuid(adv):
                    tags.append("MATCH service UUID")
                if (d.name or "").lower().startswith(prefix):
                    tags.append("MATCH name")
                tag = ("  ← " + ", ".join(tags)) if tags else ""
                print(f"  · {d.name}  ({d.address}){tag}")
            # Surface unnamed devices that DO advertise our service —
            # this is the diagnostic that flips the diagnosis when the
            # wristband shows up unnamed because macOS dropped the
            # scan response.
            unnamed_matches = [(d, adv) for d, adv in unnamed if _has_target_uuid(adv)]
            for d, _adv in unnamed_matches:
                print(f"  · (unnamed)  ({d.address})  ← MATCH service UUID")
            if not named and not unnamed_matches:
                print(
                    "  (no named devices and no service-UUID match — likely "
                    "macOS Bluetooth permission was denied for this "
                    "terminal, or the wristband isn't advertising at all. "
                    "See troubleshooting below.)"
                )

        # First pass: match by advertised service UUID (reliable —
        # this is what the firmware reliably advertises via
        # ``Bluefruit.Advertising.addService``).
        for d, adv in devices_with_adv:
            if _has_target_uuid(adv):
                self._consecutive_scan_failures = 0
                return d

        # Second pass: match by advertised name prefix (fallback).
        for d, _adv in devices_with_adv:
            n = (d.name or "").lower()
            if n.startswith(prefix):
                self._consecutive_scan_failures = 0
                return d

        self._consecutive_scan_failures += 1
        if not self._fallback_announced:
            print(
                f"[BLEHapticWristband] no advertiser with service UUID "
                f"{SERVICE_UUID} or name starting with "
                f"{self._name_prefix!r}. Visualization-only mode active "
                f"— power on the wristband at any time and the driver "
                f"will pick it up automatically. (Suppressing further "
                f"scan-miss messages.)"
            )
            self._fallback_announced = True
        return None

    async def _serve_loop(self, client: "BleakClient") -> None:
        last_sent: Optional[int] = None
        last_send_time = 0.0
        while client.is_connected and not self._stop_event.is_set():
            with self._byte_lock:
                target = self._desired_byte
            now = time.monotonic()
            should_write = (
                target != last_sent
                or (now - last_send_time) > WATCHDOG_SEC
            )
            if should_write:
                try:
                    await client.write_gatt_char(
                        self._char_uuid,
                        bytes([target]),
                        response=False,
                    )
                    if target != last_sent:
                        print(
                            f"[BLEHapticWristband] write stage_byte={target}"
                        )
                    last_sent = target
                    last_send_time = now
                except Exception as exc:  # noqa: BLE001
                    print(f"[BLEHapticWristband] write failed: {exc}")
                    break
            await asyncio.sleep(POLL_INTERVAL_SEC)


__all__ = [
    "BLEHapticWristband",
    "haptic_state_to_byte",
    "SERVICE_UUID",
    "CHAR_UUID",
    "STAGE_BYTE_OFF",
    "STAGE_BYTE_CONTINUOUS",
]
