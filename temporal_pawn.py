"""Temporal stabilization of pawn grid positions per color (inference-tick domain)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

Cell = Tuple[int, int]

PAWN_COLOR_ORDER = ("green", "red", "yellow", "blue")
CLASS_NAME_TO_COLOR = {
    "green_pawn": "green",
    "red_pawn": "red",
    "yellow_pawn": "yellow",
    "blue_pawn": "blue",
}


def _cell_dist(a: Cell, b: Cell) -> float:
    return float((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2)


def _match_obs_to_slots(
    prev_committed: List[Optional[Cell]],
    observations: List[Cell],
) -> List[Optional[Cell]]:
    """
    Greedy: for each slot in order, assign closest unused observation.
    Observations not assigned are dropped (handled next tick).
    """
    n_slots = len(prev_committed)
    if not observations:
        return [None] * n_slots
    used = [False] * len(observations)
    out: List[Optional[Cell]] = [None] * n_slots
    for si in range(n_slots):
        best_j: Optional[int] = None
        best_d = 1e18
        ref = prev_committed[si]
        for j, obs in enumerate(observations):
            if used[j]:
                continue
            if ref is not None:
                d = _cell_dist(ref, obs)
            else:
                d = float(j)
            if d < best_d:
                best_d = d
                best_j = j
        if best_j is not None:
            out[si] = observations[best_j]
            used[best_j] = True
    return out


@dataclass
class _SlotStabilizer:
    min_stable_frames: int = 8
    max_blip_frames: int = 4
    _committed: Optional[Cell] = None
    _candidate: Optional[Cell] = None
    _streak: int = 0
    _wrong_run: int = 0

    def reset(self) -> None:
        self._committed = None
        self._candidate = None
        self._streak = 0
        self._wrong_run = 0

    @property
    def committed(self) -> Optional[Cell]:
        return self._committed

    def update(self, observed: Optional[Cell]) -> bool:
        """Returns True if committed cell changed this tick."""
        changed = False
        if observed is None:
            self._wrong_run += 1
            if self._wrong_run > self.max_blip_frames and self._candidate is not None:
                self._candidate = None
                self._streak = 0
                self._wrong_run = 0
            return False

        if self._committed is not None and observed == self._committed:
            self._candidate = self._committed
            self._wrong_run = 0
            return False

        if self._candidate is None:
            self._candidate = observed
            self._streak = 1
            self._wrong_run = 0
        elif observed == self._candidate:
            self._streak += 1
            self._wrong_run = 0
            if self._streak >= self.min_stable_frames and observed != self._committed:
                self._committed = observed
                changed = True
        else:
            self._wrong_run += 1
            if self._wrong_run > self.max_blip_frames:
                self._candidate = observed
                self._streak = 1
                self._wrong_run = 0

        return changed


class ColorPawnStabilizer:
    """Up to 4 pawns per color, slot-matched across ticks."""

    def __init__(self, min_stable_frames: int = 8, max_blip_frames: int = 4) -> None:
        self._stab = [
            _SlotStabilizer(min_stable_frames, max_blip_frames) for _ in range(4)
        ]

    def reset(self) -> None:
        for s in self._stab:
            s.reset()

    def committed_cells(self) -> Tuple[Optional[Cell], Optional[Cell], Optional[Cell], Optional[Cell]]:
        return tuple(s.committed for s in self._stab)  # type: ignore[return-value]

    def update(
        self,
        observations: List[Cell],
        *,
        ignore_absence_slots: Optional[set[int]] = None,
    ) -> bool:
        """
        Returns True if any committed cell changed.
        If ignore_absence_slots contains slot index, missing observation does not count as None for that slot.
        """
        ignore_absence_slots = ignore_absence_slots or set()
        prev_committed = [s.committed for s in self._stab]
        matched = _match_obs_to_slots(prev_committed, sorted(observations))
        any_changed = False
        for i in range(4):
            obs = matched[i]
            if i in ignore_absence_slots and obs is None:
                continue
            if self._stab[i].update(obs):
                any_changed = True
        return any_changed


@dataclass
class CombinedPawnStabilizer:
    green: ColorPawnStabilizer = field(default_factory=ColorPawnStabilizer)
    red: ColorPawnStabilizer = field(default_factory=ColorPawnStabilizer)
    yellow: ColorPawnStabilizer = field(default_factory=ColorPawnStabilizer)
    blue: ColorPawnStabilizer = field(default_factory=ColorPawnStabilizer)

    def reset(self) -> None:
        self.green.reset()
        self.red.reset()
        self.yellow.reset()
        self.blue.reset()

    def _color_stab(self, color: str) -> ColorPawnStabilizer:
        return getattr(self, color)

    def update(
        self,
        observations_by_color: Dict[str, List[Cell]],
        *,
        ignore_green_absence_slots: Optional[set[int]] = None,
    ) -> bool:
        changed = False
        for c in PAWN_COLOR_ORDER:
            obs = observations_by_color.get(c) or []
            ig = ignore_green_absence_slots if c == "green" else None
            if self._color_stab(c).update(obs, ignore_absence_slots=ig or set()):
                changed = True
        return changed

    def snapshot_layout(
        self,
        classify: Any,
    ) -> List[Dict[str, Any]]:
        """Flat list for tactile: {color, actual_coord, property}."""
        out: List[Dict[str, Any]] = []
        for c in PAWN_COLOR_ORDER:
            for i, cell in enumerate(self._color_stab(c).committed_cells()):
                if cell is None:
                    continue
                prop = classify(c, cell[0], cell[1])
                out.append(
                    {
                        "color": c,
                        "slot": i,
                        "actual_coord": cell,
                        "property": prop,
                    }
                )
        return out

    def snapshot_signature(self) -> Tuple[Any, ...]:
        """Hashable full-board snapshot for 3s diff."""
        sig: List[Any] = []
        for c in PAWN_COLOR_ORDER:
            sig.append(c)
            sig.extend(self._color_stab(c).committed_cells())
        return tuple(sig)
