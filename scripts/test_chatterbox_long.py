#!/usr/bin/env python3
"""
Submit a long text file to Koel for Chatterbox TTS synthesis and download the result.

Uses the async job API so scripts longer than 2000 characters are supported
without timeouts. Progress is shown as chunks are processed server-side.

Usage:
    python scripts/test_chatterbox_long.py test_samples/script_long.txt
    python scripts/test_chatterbox_long.py test_samples/script_long.txt --model chatterbox
    python scripts/test_chatterbox_long.py test_samples/script_long.txt --audio-prompt my_voice.wav
    python scripts/test_chatterbox_long.py test_samples/script_long.txt --exaggeration 0.7
    python scripts/test_chatterbox_long.py test_samples/story_long.txt --model chatterbox-multilingual --language en
    python scripts/test_chatterbox_long.py test_samples/script_long.txt --output podcast.mp3
    python scripts/test_chatterbox_long.py test_samples/script_long.txt --base-url http://192.168.1.10:8880
"""

import argparse
import base64
import sys
import time
from pathlib import Path

import httpx


def parse_args():
    parser = argparse.ArgumentParser(
        description="Synthesize a long text file using Chatterbox via Koel's async job API"
    )
    parser.add_argument("text_file", type=Path, help="Path to the input text file")
    parser.add_argument(
        "--model", default="chatterbox-turbo",
        choices=["chatterbox-turbo", "chatterbox", "chatterbox-multilingual"],
        help="Chatterbox variant (default: chatterbox-turbo)"
    )
    parser.add_argument(
        "--language", default=None,
        help="Language code, e.g. en, hi, fr (required for chatterbox-multilingual)"
    )
    parser.add_argument(
        "--audio-prompt", type=Path, default=None, metavar="FILE",
        help="Path to a reference audio clip (WAV or MP3, ~10s) for voice cloning"
    )
    parser.add_argument(
        "--exaggeration", type=float, default=None,
        help="Expressiveness (0.0–1.0). Default: 0.0 for turbo, 0.5 for others"
    )
    parser.add_argument(
        "--cfg-weight", type=float, default=None,
        help="Voice adherence to reference clip (0.0–1.0). Default: 0.0 for turbo, 0.5 for others"
    )
    parser.add_argument(
        "--speed", type=float, default=None,
        help="Playback speed multiplier (default: 1.0)"
    )
    parser.add_argument(
        "--output", "-o", type=Path, default=None,
        help="Output audio file path (default: <input_stem>.mp3)"
    )
    parser.add_argument(
        "--format", dest="output_format", default="mp3", choices=["mp3", "wav"],
        help="Output audio format (default: mp3)"
    )
    parser.add_argument(
        "--base-url", default="http://localhost:8880",
        help="Koel server URL (default: http://localhost:8880)"
    )
    parser.add_argument(
        "--poll-interval", type=float, default=3.0,
        help="Seconds between progress polls (default: 3)"
    )
    return parser.parse_args()


def submit_job(client: httpx.Client, base_url: str, text: str, args) -> dict:
    options: dict = {}

    if args.audio_prompt is not None:
        if not args.audio_prompt.exists():
            print(f"Audio prompt file not found: {args.audio_prompt}", file=sys.stderr)
            sys.exit(1)
        options["audio_prompt"] = base64.b64encode(args.audio_prompt.read_bytes()).decode()

    if args.exaggeration is not None:
        options["exaggeration"] = args.exaggeration
    if args.cfg_weight is not None:
        options["cfg_weight"] = args.cfg_weight
    if args.speed is not None:
        options["speed"] = args.speed

    payload: dict = {
        "model": args.model,
        "text": text,
        "output_format": args.output_format,
    }
    if args.language is not None:
        payload["language"] = args.language
    if options:
        payload["options"] = options

    resp = client.post(f"{base_url}/jobs", json=payload, timeout=30)
    if resp.status_code != 202:
        print(f"Error submitting job: {resp.status_code} {resp.text}", file=sys.stderr)
        sys.exit(1)
    return resp.json()


def poll_until_done(client: httpx.Client, base_url: str, job_id: str, poll_interval: float) -> dict:
    while True:
        resp = client.get(f"{base_url}/jobs/{job_id}", timeout=10)
        if resp.status_code != 200:
            print(f"\nError polling job: {resp.status_code} {resp.text}", file=sys.stderr)
            sys.exit(1)

        job = resp.json()
        status = job["status"]
        done = job["chunks_done"]
        total = job["chunks_total"]

        bar_width = 30
        filled = int(bar_width * done / total) if total else 0
        bar = "#" * filled + "-" * (bar_width - filled)
        pct = int(100 * done / total) if total else 0
        print(f"\r  [{bar}] {pct:3d}%  {done}/{total} chunks  ({status})", end="", flush=True)

        if status == "done":
            print()
            return job
        if status == "failed":
            print()
            print(f"Job failed: {job.get('error', 'unknown error')}", file=sys.stderr)
            sys.exit(1)

        time.sleep(poll_interval)


def download_audio(client: httpx.Client, base_url: str, job_id: str, output_path: Path) -> None:
    resp = client.get(f"{base_url}/jobs/{job_id}/audio", timeout=60)
    if resp.status_code != 200:
        print(f"Error downloading audio: {resp.status_code} {resp.text}", file=sys.stderr)
        sys.exit(1)
    output_path.write_bytes(resp.content)


def main():
    args = parse_args()

    if args.model == "chatterbox-multilingual" and args.language is None:
        print("Error: --language is required for chatterbox-multilingual (e.g. --language en)", file=sys.stderr)
        sys.exit(1)

    if not args.text_file.exists():
        print(f"File not found: {args.text_file}", file=sys.stderr)
        sys.exit(1)

    text = args.text_file.read_text(encoding="utf-8").strip()
    if not text:
        print("Input file is empty.", file=sys.stderr)
        sys.exit(1)

    output_path = args.output or args.text_file.with_suffix(f".{args.output_format}")

    model_info = args.model
    if args.audio_prompt:
        model_info += f" · voice ref: {args.audio_prompt.name}"
    if args.language:
        model_info += f" · language: {args.language}"

    with httpx.Client() as client:
        print(f"Submitting '{args.text_file.name}' ({model_info}) to {args.base_url}...")
        job = submit_job(client, args.base_url, text, args)
        job_id = job["job_id"]
        total = job["chunks_total"]
        print(f"Job {job_id}  —  {total} chunks to process")

        poll_until_done(client, args.base_url, job_id, args.poll_interval)

        print(f"Downloading audio to {output_path}...")
        download_audio(client, args.base_url, job_id, output_path)

    print(f"Done: {output_path}")


if __name__ == "__main__":
    main()
