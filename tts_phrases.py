"""
Single source of truth for the spoken-line manifest.

Both ``generate_tts.py`` (which produces the .mp3 files via OpenAI TTS) and
``openai_tts_speaker.py`` (which plays them back at runtime) import
``PHRASES`` from this module so the file names can never drift between
generator and player.

Adding a new line is a two-step process:
    1. Add ``("filename.mp3", "spoken text")`` to ``PHRASES``.
    2. Re-run ``python generate_tts.py`` to produce the new .mp3.
       Existing files are skipped so this is cheap to re-run.
"""
from __future__ import annotations

from typing import Dict

# fmt: off
PHRASES: Dict[str, str] = {
    # turn flow
    "turn_start.mp3":      "Let's begin your turn. Move your hand toward the card deck, following the wristband's guidance.",
    "turn_complete.mp3":   "Move complete. End of your turn.",
    "game_won.mp3":        "Congratulations! All four pawns are home. You won the game.",
    "game_lost_red.mp3":    "The red player has reached home with all four pawns. Better luck next time.",
    "game_lost_blue.mp3":   "The blue player has reached home with all four pawns. Better luck next time.",
    "game_lost_yellow.mp3": "The yellow player has reached home with all four pawns. Better luck next time.",

    # hand guide
    "move_to_destination.mp3": "Move the pawn to the destination, following the wristband's guidance.",
    "wrong_square.mp3":        "Wrong square. Pick the pawn back up and try again.",
    "stall_try_again.mp3":     "Try again. Move the pawn to the destination, following the wristband's guidance.",

    # no valid moves
    "no_valid_moves.mp3":  "No valid moves. Skipping your turn.",

    # card draws
    "card_1.mp3":      "You drew a one.",
    "card_2.mp3":      "You drew a two.",
    "card_3.mp3":      "You drew a three.",
    "card_4.mp3":      "You drew a four.",
    "card_5.mp3":      "You drew a five.",
    "card_7.mp3":      "You drew a seven.",
    "card_8.mp3":      "You drew an eight.",
    "card_10.mp3":     "You drew a ten.",
    "card_11.mp3":     "You drew an eleven.",
    "card_12.mp3":     "You drew a twelve.",
    "card_sorry.mp3":  "You drew a Sorry card.",

    # move counts
    "legal_moves_1.mp3":  "You have one legal move.",
    "legal_moves_2.mp3":  "You have two legal moves.",
    "legal_moves_3.mp3":  "You have three legal moves.",
    "legal_moves_4.mp3":  "You have four legal moves.",

    # guiding pawn
    "guiding_pawn_1.mp3":  "Guiding to pawn one.",
    "guiding_pawn_2.mp3":  "Guiding to pawn two.",
    "guiding_pawn_3.mp3":  "Guiding to pawn three.",
    "guiding_pawn_4.mp3":  "Guiding to pawn four.",
}
# fmt: on


# Mapping used by ``OpenAITTSSpeaker.speak(text)`` to route free-form
# strings (the existing in-code call sites) to the right pre-recorded
# clip. Keep these strings in sync with the speak() calls in
# game_logic.py.
SPEAK_TEXT_TO_FILE: Dict[str, str] = {
    "Move to destination": "move_to_destination.mp3",
    "Wrong square. Pick the pawn back up and try again.": "wrong_square.mp3",
    "Try again. Move the pawn to the destination, following the wristband's guidance.": "stall_try_again.mp3",
    "No valid moves": "no_valid_moves.mp3",
}


__all__ = ["PHRASES", "SPEAK_TEXT_TO_FILE"]
