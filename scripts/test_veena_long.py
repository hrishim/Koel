#!/usr/bin/env python3
"""
Submit a long text file to Koel for Veena TTS synthesis and download the result.

Uses the async job API so arbitrarily long scripts are supported without
timeouts. Progress is shown as chunks are processed server-side.

Usage:
    python scripts/test_veena_long.py script.txt
    python scripts/test_veena_long.py script.txt --speaker maitri
    python scripts/test_veena_long.py script.txt --output podcast.mp3
    python scripts/test_veena_long.py script.txt --base-url http://192.168.1.10:8880
"""

import argparse
import sys
import time
from pathlib import Path

import httpx


def parse_args():
    parser = argparse.ArgumentParser(
        description="Synthesize a long text file using Veena via Koel's async job API"
    )
    parser.add_argument("text_file", type=Path, help="Path to the input text file")
    parser.add_argument(
        "--speaker", default="maitri",
        choices=["maitri", "kavya", "agastya", "vinaya"],
        help="Veena speaker (default: maitri)"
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
    payload = {
        "model": "veena",
        "text": text,
        "speaker": args.speaker,
        "output_format": args.output_format,
    }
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

    if not args.text_file.exists():
        print(f"File not found: {args.text_file}", file=sys.stderr)
        sys.exit(1)

    text = args.text_file.read_text(encoding="utf-8").strip()
    if not text:
        print("Input file is empty.", file=sys.stderr)
        sys.exit(1)

    output_path = args.output or args.text_file.with_suffix(f".{args.output_format}")

    with httpx.Client() as client:
        print(f"Submitting '{args.text_file.name}' (speaker: {args.speaker}) to {args.base_url}...")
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
