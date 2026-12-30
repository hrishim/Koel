#!/usr/bin/env python3
"""
Submit a long text file to Koel for indic-parler streaming synthesis and save the result.

Uses the /synthesize/stream endpoint — audio is received progressively and
written to a file as it arrives. There is no text length limit.

The speaker name must appear in the caption. If no caption is provided, a
sensible default is generated from the speaker name.

Usage:
    python scripts/test_indic_parler_long.py script.txt
    python scripts/test_indic_parler_long.py script.txt --speaker Mary
    python scripts/test_indic_parler_long.py script.txt --speaker Thoma --caption "Thoma speaks with urgency and concern."
    python scripts/test_indic_parler_long.py script.txt --output podcast.mp3
    python scripts/test_indic_parler_long.py script.txt --base-url http://192.168.1.10:8880
"""

import argparse
import sys
import time
from pathlib import Path

import httpx

DEFAULT_SPEAKER = "Thoma"
DEFAULT_CAPTION = (
    "Thoma speaks with a clear, neutral accent at a natural pace. "
    "High quality recording."
)


def caption_for_speaker(speaker: str) -> str:
    return (
        f"{speaker} speaks with a clear, neutral accent at a natural pace. "
        f"High quality recording."
    )


def parse_args():
    parser = argparse.ArgumentParser(
        description="Synthesize a long text file using indic-parler streaming"
    )
    parser.add_argument("text_file", type=Path, help="Path to the input text file")
    parser.add_argument(
        "--speaker", default=None,
        help=f"Speaker name (default: {DEFAULT_SPEAKER}). Must appear in the caption."
    )
    parser.add_argument(
        "--caption", default=None,
        help="Voice description caption. Must include the speaker name. "
             "Defaults to a neutral description for the chosen speaker."
    )
    parser.add_argument(
        "--output", "-o", type=Path, default=None,
        help="Output MP3 file path (default: <input_stem>.mp3)"
    )
    parser.add_argument(
        "--base-url", default="http://localhost:8880",
        help="Koel server URL (default: http://localhost:8880)"
    )
    return parser.parse_args()


def main():
    args = parse_args()

    if not args.text_file.exists():
        print(f"File not found: {args.text_file}", file=sys.stderr)
        sys.exit(1)

    text = args.text_file.read_text(encoding="utf-8").strip()
    if not text:
        print("Input file is empty.", file=sys.stderr)
        sys.exit(1)

    speaker = args.speaker or DEFAULT_SPEAKER
    caption = args.caption or (
        DEFAULT_CAPTION if speaker == DEFAULT_SPEAKER else caption_for_speaker(speaker)
    )

    if speaker not in caption:
        print(
            f"Warning: speaker '{speaker}' does not appear in the caption. "
            f"indic-parler requires the speaker name in the caption.",
            file=sys.stderr,
        )

    output_path = args.output or args.text_file.with_suffix(".mp3")

    payload = {
        "model": "indic-parler",
        "text": text,
        "speaker": speaker,
        "output_format": "mp3",
        "options": {"caption": caption},
    }

    print(f"Submitting '{args.text_file.name}' to {args.base_url}...")
    print(f"  Speaker : {speaker}")
    print(f"  Caption : {caption}")
    print(f"  Output  : {output_path}")

    start = time.monotonic()
    bytes_received = 0

    with httpx.Client() as client:
        with client.stream(
            "POST",
            f"{args.base_url}/synthesize/stream",
            json=payload,
            timeout=None,
        ) as resp:
            if resp.status_code != 200:
                body = resp.read().decode(errors="replace")
                print(f"Error: {resp.status_code} {body}", file=sys.stderr)
                sys.exit(1)

            with open(output_path, "wb") as out:
                for chunk in resp.iter_bytes():
                    out.write(chunk)
                    bytes_received += len(chunk)
                    elapsed = time.monotonic() - start
                    kb = bytes_received / 1024
                    print(f"\r  {kb:7.1f} KB received  ({elapsed:.0f}s)", end="", flush=True)

    print(f"\nDone: {output_path}  ({bytes_received / 1024:.1f} KB, {time.monotonic() - start:.0f}s)")


if __name__ == "__main__":
    main()
