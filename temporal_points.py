"""
Temporal smoothing + hold-through-dropout for per-frame point detections.

YOLO misses a frame here and there for small / motion-blurred classes like
``wristband`` and ``player_hand``. Those dropouts cascade through the FSM
(``wristband_near_board`` flips False → HAND_GUIDE pauses → haptic HUD
disappears), so we route the raw centers through a lightweight
``StickyPoint`` stabilizer:

    * When the detector supplies a point, the stabilizer does a one-pole
      EMA against the last-known point (``smooth_alpha``, default 0.5).
      This damps single-pixel jitter without introducing a visible lag.
    * When the detector drops the class, the stabilizer keeps returning
      the last-known point for ``hold_frames`` additional frames
      (~240 ms at 25 FPS by default). Past that, it returns ``None`` so
      callers can decide the track is genuinely lost.

The class is deliberately tiny and stateless beyond the last-known
sample; pack one per track (wristband, hand, deck, …) on
``VisionModels``.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

Point = Tuple[float, float]


@dataclass
class StickyPoint:
    """One-pole smoothed point with a short "hold through dropout" window."""

    hold_frames: int = 6
    """How many consecutive missing frames to keep reporting the last point."""

    smooth_alpha: float = 0.5
    """EMA gain on a fresh sample. 0 = freeze to previous, 1 = accept as-is."""

    _last: Optional[Point] = None
    # ``_last_seen`` mirrors ``_last`` while the stabilizer has a fresh
    # or held-through-dropout point, but it does NOT auto-clear after
    # ``hold_frames`` — it persists indefinitely until ``reset()`` is
    # called. Used as a "last known position, ever" reference for
    # downstream heuristics that need to keep doing something useful
    # (e.g. picking the player's hand by proximity to the wristband)
    # even after the dropout window has expired.
    _last_seen: Optional[Point] = None
    _age: int = 0  # frames since a real detection

    def update(self, pt: Optional[Point]) -> Optional[Point]:
        """Feed a per-frame detection (or ``None``) and get the smoothed point."""
        if pt is not None:
            if self._last is None:
                self._last = (float(pt[0]), float(pt[1]))
            else:
                a = self.smooth_alpha
                self._last = (
                    self._last[0] + a * (pt[0] - self._last[0]),
                    self._last[1] + a * (pt[1] - self._last[1]),
                )
            self._last_seen = self._last  # mirror — never auto-clears
            self._age = 0
            return self._last

        # No detection this frame — hold through short dropouts, then drop.
        self._age += 1
        if self._age <= self.hold_frames and self._last is not None:
            return self._last
        self._last = None
        return None

    @property
    def fresh(self) -> bool:
        """True when the most recent ``update`` call saw a real detection."""
        return self._last is not None and self._age == 0

    @property
    def age(self) -> int:
        """Frames since the last real detection (0 if we just saw one)."""
        return self._age

    @property
    def last(self) -> Optional[Point]:
        """Most recently remembered point, ignoring the dropout window.
        Returns ``None`` only if the stabilizer has never seen a detection
        (or was just reset). Goes back to ``None`` once the
        ``hold_frames`` window expires after the last detection."""
        return self._last

    @property
    def last_known(self) -> Optional[Point]:
        """Last-ever-seen point, **persistent** across the whole
        stabilizer lifetime. Unlike ``last``, this does *not* clear
        when the dropout window runs out — only ``reset()`` clears it.

        Useful as a "where was this thing the last time we saw it"
        reference for heuristics that should keep working even when
        the dropout grows long (e.g. nearest-hand-to-wristband
        selection during an extended wristband detection gap)."""
        return self._last_seen

    def reset(self) -> None:
        self._last = None
        self._last_seen = None
        self._age = 0


__all__ = ["StickyPoint", "Point"]
