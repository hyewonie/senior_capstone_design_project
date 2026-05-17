"""
``OpenAITTSSpeaker`` — concrete ``Speaker`` that plays pre-recorded clips.

The clips themselves are produced offline by ``generate_tts.py``, which
hits the OpenAI TTS endpoint once per phrase and saves the resulting mp3
under ``tts_audio/``. At construction time this class scans the
directory and pre-loads every mp3 into a ``pygame.mixer.Sound`` so
playback later is instant (no per-call disk read or decode).

Two playback modes
------------------
The class runs every clip on a single dedicated mixer channel and
chooses between two queueing strategies depending on which API the
caller used:

* **Narrative announcements** (every ``announce_*`` method) go through
  ``_play_queued`` — they append to a thread-safe FIFO that a small
  background worker drains onto the mixer channel one at a time. This
  is what fixes the "card draw was inaudible" bug: the previous
  implementation interrupted the in-flight ``announce_card`` clip the
  moment ``announce_legal_moves`` fired, so the player only heard the
  legal-moves count.

* **State-change cues** (``speak("Move to destination")``,
  ``speak("Wrong square...")``, etc.) go through ``_play_interrupt``
  — they clear the queue, stop the channel, and start the new clip
  immediately. This keeps the urgent corrective audio fast and
  prevents stale narration from playing after the game state has
  already moved on.

If the audio directory is missing (``tts_audio/`` not generated yet) or
``pygame`` is not installed, raise an ImportError / FileNotFoundError so
``main.py`` can fall back to ``SpeakerStub`` cleanly.
"""
from __future__ import annotations

import os
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional

from hardware_devices import Speaker
from tts_phrases import PHRASES, SPEAK_TEXT_TO_FILE

try:  # pygame is required at runtime but optional at import-time so
    # tests / headless tooling can still import this module.
    import pygame  # type: ignore
except ImportError:  # pragma: no cover
    pygame = None  # type: ignore


def _enumerate_output_devices() -> List[str]:
    """Return the list of SDL playback device names available on this
    machine, or ``[]`` if SDL/pygame can't enumerate them.

    Uses pygame's private ``_sdl2.audio`` module — this is the only way
    in pygame 2.x to get the SDL device list. SDL has to be initialized
    before audio devices are queryable, so we call ``pygame.init()`` if
    it hasn't been done yet.
    """
    if pygame is None:
        return []
    try:
        from pygame._sdl2 import audio as sdl2_audio  # type: ignore
    except ImportError:
        return []
    try:
        if not pygame.get_init():
            pygame.init()
        # ``False`` = playback devices (vs. capture/microphones).
        return list(sdl2_audio.get_audio_device_names(False))
    except Exception as exc:  # noqa: BLE001
        print(f"[OpenAITTSSpeaker] device enum failed: {exc}")
        return []


def _pick_output_device() -> Optional[str]:
    """Pick which SDL audio output device to route announcements through.

    Priority:
        1. ``SORRY_AUDIO_DEVICE`` env var (exact device name) — manual
           override for debugging or pinning to a specific hub.
        2. The first enumerated device whose name contains "usb"
           (case-insensitive). Covers typical small USB conference
           speakers and headsets advertised through CoreAudio.
        3. ``None`` — fall back to the system default (Mac built-in
           speakers, or whatever the user has set in System Settings →
           Sound).
    """
    override = os.environ.get("SORRY_AUDIO_DEVICE")
    if override:
        print(
            f"[OpenAITTSSpeaker] SORRY_AUDIO_DEVICE override: {override!r}"
        )
        return override

    names = _enumerate_output_devices()
    if not names:
        print(
            "[OpenAITTSSpeaker] could not enumerate audio devices; "
            "using system default"
        )
        return None

    print(f"[OpenAITTSSpeaker] available output devices ({len(names)}):")
    for n in names:
        print(f"  · {n}")

    for n in names:
        if "usb" in n.lower():
            return n
    return None


class OpenAITTSSpeaker(Speaker):
    """Plays pre-rendered OpenAI-TTS clips for game announcements."""

    def __init__(
        self,
        audio_dir: Optional[str] = None,
        *,
        frequency: int = 24_000,
    ) -> None:
        if pygame is None:
            raise ImportError(
                "pygame is required for OpenAITTSSpeaker; install with "
                "`pip install pygame`"
            )

        # Default to ``tts_audio/`` next to this file.
        if audio_dir is None:
            audio_dir = str(Path(__file__).resolve().parent / "tts_audio")
        self._audio_dir = audio_dir

        if not os.path.isdir(self._audio_dir):
            raise FileNotFoundError(
                f"OpenAITTSSpeaker: audio directory not found: {self._audio_dir}. "
                f"Run `python generate_tts.py` to populate it."
            )

        # Pick a USB output device if one is plugged in; otherwise fall
        # back to the system default (Mac internal speaker). The picker
        # also honors SORRY_AUDIO_DEVICE for a manual override. Calling
        # _pick_output_device() invokes pygame.init() under the hood
        # (needed to reach SDL's audio device list), which has the
        # side effect of opening pygame.mixer on the *default* device.
        device_name = _pick_output_device()

        # Subsequent calls to pygame.mixer.init() are no-ops if the
        # mixer is already initialized (per pygame docs). To actually
        # switch the wire to our chosen device we have to quit and
        # re-init. 24 kHz frequency matches the OpenAI TTS output
        # sample rate so we don't pay for unnecessary resampling on
        # every play.
        if pygame.mixer.get_init():
            pygame.mixer.quit()
        try:
            if device_name:
                print(
                    f"[OpenAITTSSpeaker] routing audio to: {device_name!r}"
                )
                pygame.mixer.init(
                    frequency=frequency, devicename=device_name
                )
            else:
                print(
                    "[OpenAITTSSpeaker] no USB output detected; "
                    "using system default"
                )
                pygame.mixer.init(frequency=frequency)
        except Exception as exc:  # noqa: BLE001
            # If opening the picked device fails (driver glitch,
            # device unplugged between enum and open), fall back to
            # the default so the demo still runs.
            print(
                f"[OpenAITTSSpeaker] failed to open {device_name!r} "
                f"({exc}); falling back to default"
            )
            if pygame.mixer.get_init():
                pygame.mixer.quit()
            pygame.mixer.init(frequency=frequency)

        # Pre-load every clip we know about. Missing files log a warning
        # but don't abort — the runtime fallback handler catches them.
        self._sounds: Dict[str, "pygame.mixer.Sound"] = {}
        loaded = 0
        for fname in PHRASES:
            path = os.path.join(self._audio_dir, fname)
            if not os.path.isfile(path):
                print(f"[OpenAITTSSpeaker] missing clip on disk: {fname}")
                continue
            try:
                self._sounds[fname] = pygame.mixer.Sound(path)
                loaded += 1
            except Exception as exc:  # noqa: BLE001
                print(f"[OpenAITTSSpeaker] failed to load {fname}: {exc}")

        print(
            f"[OpenAITTSSpeaker] loaded {loaded}/{len(PHRASES)} clips from "
            f"{self._audio_dir}"
        )

        # Use a single dedicated channel so we can reason about "what's
        # currently playing" without pygame's auto-channel allocation
        # surprising us.
        self._channel: "pygame.mixer.Channel" = pygame.mixer.Channel(0)
        self._queue: Deque[str] = deque()
        self._queue_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._worker = threading.Thread(
            target=self._queue_worker,
            daemon=True,
            name="OpenAITTSSpeaker-queue",
        )
        self._worker.start()

    # ------------------------------------------------------------------
    # Queue worker
    # ------------------------------------------------------------------
    def _queue_worker(self) -> None:
        """Background loop: when the channel is idle and the queue has
        clips, pop the next one and play it. Polled every 30 ms — well
        below human perception thresholds for back-to-back narration
        gaps."""
        while not self._stop_event.is_set():
            time.sleep(0.03)
            try:
                if self._channel.get_busy():
                    continue
            except Exception:
                # pygame is shutting down or mixer is gone
                return
            with self._queue_lock:
                if not self._queue:
                    continue
                fname = self._queue.popleft()
            sound = self._sounds.get(fname)
            if sound is None:
                continue
            try:
                self._channel.play(sound)
                print(f"[OpenAITTSSpeaker] playing (queued) {fname}")
            except Exception as exc:  # noqa: BLE001
                print(f"[OpenAITTSSpeaker] play failed: {exc}")

    # ------------------------------------------------------------------
    # Internals — two playback strategies
    # ------------------------------------------------------------------
    def _play_queued(self, fname: str) -> None:
        """Append a clip to the FIFO. Plays after every prior clip
        (and the currently-playing one) finishes. Used by every
        narrative ``announce_*`` method so consecutive narration
        (card → legal-moves → guiding-pawn) plays in full."""
        if fname not in self._sounds:
            print(f"[OpenAITTSSpeaker] no clip for {fname!r} — skipped")
            return
        with self._queue_lock:
            self._queue.append(fname)
        print(f"[OpenAITTSSpeaker] queued  {fname}")

    def _play_interrupt(self, fname: str) -> None:
        """Stop the channel, drop everything queued, and play this
        clip *now*. Used by ``speak()`` for state-change cues
        (move-to-destination, wrong-square, try-again) where stale
        narration would be confusing once the game has moved on."""
        sound = self._sounds.get(fname)
        if sound is None:
            print(f"[OpenAITTSSpeaker] no clip for {fname!r} — skipped")
            return
        with self._queue_lock:
            self._queue.clear()
        try:
            if self._channel.get_busy():
                self._channel.stop()
            self._channel.play(sound)
            print(f"[OpenAITTSSpeaker] playing (interrupt) {fname}")
        except Exception as exc:  # noqa: BLE001
            print(f"[OpenAITTSSpeaker] play failed: {exc}")

    # ------------------------------------------------------------------
    # Speaker API
    # ------------------------------------------------------------------
    def speak(self, text: str, *, block: bool = True) -> None:
        # Free-form speak — used for state-change cues (Move to
        # destination / Wrong square / Try again). Interrupts whatever
        # is currently playing or queued so the player hears the
        # urgent corrective audio immediately.
        fname = SPEAK_TEXT_TO_FILE.get(text)
        if fname is None:
            print(f"[OpenAITTSSpeaker.speak] no clip for text: {text!r}")
            return
        self._play_interrupt(fname)

    def announce_start_turn(self) -> None:
        self._play_queued("turn_start.mp3")

    def announce_turn_complete(self) -> None:
        self._play_queued("turn_complete.mp3")

    def announce_card(
        self, card_name: Optional[str], card_value: Any
    ) -> None:
        if card_value == "sorry":
            self._play_queued("card_sorry.mp3")
            return
        if isinstance(card_value, int):
            self._play_queued(f"card_{card_value}.mp3")
            return
        # Fall back to deriving the card number from the class name.
        if isinstance(card_name, str) and card_name.startswith("card_"):
            self._play_queued(f"{card_name}.mp3")
            return
        print(
            f"[OpenAITTSSpeaker.announce_card] unknown "
            f"name={card_name!r} value={card_value!r}"
        )

    def announce_legal_moves(self, count: int) -> None:
        if count <= 0:
            self._play_queued("no_valid_moves.mp3")
            return
        clamped = min(4, int(count))
        self._play_queued(f"legal_moves_{clamped}.mp3")

    def announce_guiding_pawn(self, slot: int) -> None:
        # Slots are 0-indexed internally; the spoken line says "pawn one"
        # for slot 0 to match what's natural to the player.
        clamped = max(0, min(3, int(slot)))
        self._play_queued(f"guiding_pawn_{clamped + 1}.mp3")

    def announce_game_won(self) -> None:
        self._play_queued("game_won.mp3")

    def announce_game_lost(self, winner_color: str) -> None:
        # We have a clip per opponent color (red / blue / yellow). If
        # something unexpected comes through (e.g. "green") we just log
        # — the user has already won that case via announce_game_won.
        color = (winner_color or "").lower()
        if color not in ("red", "blue", "yellow"):
            print(
                f"[OpenAITTSSpeaker.announce_game_lost] no clip for "
                f"winner_color={winner_color!r}"
            )
            return
        self._play_queued(f"game_lost_{color}.mp3")

    def stop(self) -> None:
        # Tear down the worker thread first so it doesn't try to
        # play a queued clip after the channel is gone.
        self._stop_event.set()
        with self._queue_lock:
            self._queue.clear()
        try:
            if self._channel.get_busy():
                self._channel.stop()
        except Exception:
            pass
        print("[OpenAITTSSpeaker.stop]")


__all__ = ["OpenAITTSSpeaker"]
