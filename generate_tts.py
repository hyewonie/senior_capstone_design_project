"""
Generate pre-recorded TTS clips for the Envisioning Play demo via OpenAI TTS.

Phrases live in tts_phrases.py; clips land in tts_audio/.

Usage
-----
    export OPENAI_API_KEY=sk-...           # set your OpenAI API key
    python generate_tts.py                 # generate everything missing
    python generate_tts.py --force         # re-generate every clip
    python generate_tts.py --voice nova    # alloy / echo / fable / onyx / nova / shimmer
    python generate_tts.py --model tts-1-hd
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from tts_phrases import PHRASES

OUT_DIR = Path(__file__).resolve().parent / "tts_audio"


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--force",
        action="store_true",
        help="regenerate clips even if they already exist",
    )
    p.add_argument(
        "--voice",
        default="alloy",
        choices=["alloy", "echo", "fable", "onyx", "nova", "shimmer"],
        help="OpenAI TTS voice (default: alloy)",
    )
    p.add_argument(
        "--model",
        default="tts-1-hd",
        choices=["tts-1", "tts-1-hd"],
        help="OpenAI TTS model (default: tts-1-hd)",
    )
    return p.parse_args()


def main() -> int:
    args = _parse_args()

    if not os.environ.get("OPENAI_API_KEY"):
        print("ERROR: OPENAI_API_KEY environment variable is not set.")
        print("       Set it (e.g. `export OPENAI_API_KEY=sk-...`) and re-run.")
        return 1

    try:
        from openai import OpenAI  # type: ignore
    except ImportError:
        print("ERROR: the `openai` package is not installed.")
        print("       Install it with: pip install openai")
        return 1

    OUT_DIR.mkdir(exist_ok=True)
    client = OpenAI()

    print(
        f"Generating {len(PHRASES)} clips into {OUT_DIR} "
        f"(model={args.model}, voice={args.voice})"
    )
    generated = 0
    skipped = 0
    failed = 0

    for fname, text in PHRASES.items():
        out = OUT_DIR / fname
        if out.exists() and out.stat().st_size > 0 and not args.force:
            skipped += 1
            print(f"  skip  : {fname}")
            continue

        print(f"  TTS   : {fname}  —  {text!r}")
        try:
            with client.audio.speech.with_streaming_response.create(
                model=args.model,
                voice=args.voice,
                input=text,
            ) as response:
                response.stream_to_file(str(out))
            generated += 1
        except Exception as exc:
            failed += 1
            print(f"    ERROR: {exc}")

    print(
        f"\nDone. generated={generated} skipped={skipped} failed={failed}. "
        f"Clips in {OUT_DIR}"
    )
    return 0 if failed == 0 else 2


if __name__ == "__main__":
    sys.exit(main())
