"""Temporal stabilization of card class from YOLO (inference-tick domain)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional


@dataclass
class StabilizerOutput:
    stable_class_id: Optional[int]
    """Committed class index into CLASS_NAMES, or None."""
    stable_changed: bool
    """True the inference tick when stable_class_id changed after a commit."""
    raw_class_id: Optional[int]
    """Class observed this inference tick (before stabilization)."""


class CardStabilizer:
    """
    Counts streaks in the downsampled (YOLO inference) domain only.
    Call update() once per inference tick with the dominant card class for that tick.
    """

    def __init__(
        self,
        min_stable_frames: int = 30,
        max_blip_frames: int = 4,
    ):
        self.min_stable_frames = min_stable_frames
        self.max_blip_frames = max_blip_frames
        self._committed: Optional[int] = None
        self._candidate: Optional[int] = None
        self._streak = 0
        self._wrong_run = 0

    @property
    def committed_class_id(self) -> Optional[int]:
        return self._committed

    def reset(self) -> None:
        self._committed = None
        self._candidate = None
        self._streak = 0
        self._wrong_run = 0

    def update(self, observed_class_id: Optional[int]) -> StabilizerOutput:
        """
        observed_class_id: best card class for this inference tick, or None if no card.
        """
        changed = False
        raw = observed_class_id

        if observed_class_id is None:
            self._wrong_run += 1
            if self._wrong_run > self.max_blip_frames and self._candidate is not None:
                self._candidate = None
                self._streak = 0
                self._wrong_run = 0
            return StabilizerOutput(
                stable_class_id=self._committed,
                stable_changed=False,
                raw_class_id=raw,
            )

        if (
            self._committed is not None
            and observed_class_id == self._committed
        ):
            self._candidate = self._committed
            self._wrong_run = 0
            return StabilizerOutput(
                stable_class_id=self._committed,
                stable_changed=False,
                raw_class_id=raw,
            )

        if self._candidate is None:
            self._candidate = observed_class_id
            self._streak = 1
            self._wrong_run = 0
        elif observed_class_id == self._candidate:
            self._streak += 1
            self._wrong_run = 0
            if self._streak >= self.min_stable_frames and observed_class_id != self._committed:
                self._committed = observed_class_id
                changed = True
        else:
            self._wrong_run += 1
            if self._wrong_run <= self.max_blip_frames:
                pass
            else:
                self._candidate = observed_class_id
                self._streak = 1
                self._wrong_run = 0

        return StabilizerOutput(
            stable_class_id=self._committed,
            stable_changed=changed,
            raw_class_id=raw,
        )


def card_class_to_value(class_name: str) -> Optional[Any]:
    """
    Map YOLO class name to game card value (int 1..12) or 'sorry', or None if not a face card.
    """
    if class_name == "card_sorry":
        return "sorry"
    if class_name.startswith("card_") and class_name[5:].isdigit():
        return int(class_name[5:])
    return None


def is_card_class_name(name: str) -> bool:
    if name == "card_sorry":
        return True
    if name.startswith("card_") and name[5:].isdigit():
        return True
    return False
