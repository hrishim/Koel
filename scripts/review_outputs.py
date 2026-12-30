#!/usr/bin/env python3
"""
Koel audio review script.

Plays each file in test_output/ and prompts you to score it.
Prints a summary at the end.

Usage:
    python scripts/review_outputs.py
    python scripts/review_outputs.py --filter veena
    python scripts/review_outputs.py --dir /path/to/other/output
"""

import argparse
import io
import json
import shutil
import subprocess
import sys
import wave
from pathlib import Path

OUT_DIR = Path("test_output")

# One-line description for each expected output file.
# Keyed by filename stem (no .wav). Falls back to the filename for unknowns.
DESCRIPTIONS: dict[str, str] = {
    # Indic Parler — caption-driven style, multi-language (recommended speakers per language)
    "indic_parler_aryan_sanskrit":        "Indic Parler · Sanskrit · speaker Aryan (recommended) · Arthashastra passage",
    "indic_parler_jaya_tamil":            "Indic Parler · Tamil · speaker Jaya (recommended) · market numbers",
    "indic_parler_kavitha_tamil":         "Indic Parler · Tamil · speaker Kavitha · market numbers",
    "indic_parler_suresh_kannada":        "Indic Parler · Kannada · speaker Suresh (recommended) · market numbers",
    "indic_parler_anu_kannada":           "Indic Parler · Kannada · speaker Anu (recommended) · market numbers",
    "indic_parler_prakash_telugu":        "Indic Parler · Telugu · speaker Prakash (recommended) · market numbers",
    "indic_parler_lalitha_telugu":        "Indic Parler · Telugu · speaker Lalitha (recommended) · market numbers",
    "indic_parler_thoma_intro":           "Indic Parler · English · speaker Thoma (recommended) · intro",
    "indic_parler_thoma_long":            "Indic Parler · English · speaker Thoma · long text (724 chars, ~2× limit) — cutoff test",
    "indic_parler_mary_energy":           "Indic Parler · English · speaker Mary (recommended) · energy crisis",
    "indic_parler_thoma_corporate":       "Indic Parler · English · speaker Thoma (recommended) · corporate news",
    "indic_parler_mary_markets":          "Indic Parler · English · speaker Mary (recommended) · market numbers",
    "indic_parler_rohit_hindi_intro":     "Indic Parler · Hindi · speaker Rohit (recommended) · intro",
    "indic_parler_divya_hindi_energy":    "Indic Parler · Hindi · speaker Divya (recommended) · energy crisis",
    "indic_parler_caption_anchor":        "Indic Parler · English · custom caption: authoritative anchor (Thoma)",
    "indic_parler_caption_urgent":        "Indic Parler · English · custom caption: urgent/concerned delivery (Mary)",
    "indic_parler_speed_slow":            "Indic Parler · English · speed=0.8 — post-process (pitch shifts slightly)",
    "indic_parler_volume_quiet":          "Indic Parler · English · volume_db=-6 — quieter",
    # Veena — Llama-based, named speakers, multilingual
    "veena_kavya_intro":                  "Veena · English · speaker kavya · intro",
    "veena_agastya_energy":               "Veena · English · speaker agastya · energy crisis",
    "veena_maitri_corporate":             "Veena · English · speaker maitri · corporate news",
    "veena_vinaya_markets":               "Veena · English · speaker vinaya · market numbers",
    "veena_agastya_lpg_crisis":           "Veena · English · speaker agastya · LPG crisis",
    "veena_kavya_steel_rally":            "Veena · English · speaker kavya · steel rally",
    "veena_kavya_hindi_intro":            "Veena · Hindi · speaker kavya · intro",
    "veena_agastya_hindi_energy":         "Veena · Hindi · speaker agastya · energy crisis",
    "veena_maitri_hinglish_markets":      "Veena · Hinglish · speaker maitri · market commentary",
    "veena_vinaya_closing_temp_low":      "Veena · English · speaker vinaya · low temperature (0.2)",
    "veena_speed_fast":                   "Veena · English · speed=1.2 — faster, post-process (pitch shifts slightly)",
    "veena_volume_loud":                  "Veena · English · volume_db=+3 — louder",
    "veena_kavya_chunked":               "Veena · English · speaker kavya · 3-sentence chunked synthesis",
    # Qwen3-TTS — multilingual, 9 built-in speakers, instruct-style control
    "qwen_ryan_intro":                   "Qwen3-TTS · English · speaker Ryan · intro",
    "qwen_aiden_markets":                "Qwen3-TTS · English · speaker Aiden · market numbers",
    "qwen_ryan_corporate":               "Qwen3-TTS · English · speaker Ryan · corporate news",
    "qwen_ryan_instruct":                "Qwen3-TTS · English · speaker Ryan · instruct='Very urgent. Speak fast.' (unreliable for this variant)",
    "qwen_ryan_speed_fast":              "Qwen3-TTS · English · speaker Ryan · speed=1.2 post-process",
    "qwen_ryan_concerned":               "Qwen3-TTS · English · speaker Ryan · instruct=grave concern/urgency (breaking news)",
    "qwen_aiden_excited":                "Qwen3-TTS · English · speaker Aiden · instruct=infectious excitement (big discovery)",
    "qwen_ryan_news_long":               "Qwen3-TTS · English · speaker Ryan · instruct=broadcast news anchor · long text (724 chars)",
}


# ── Audio playback ────────────────────────────────────────────────────────────

def find_player() -> str | None:
    for cmd in ("aplay", "ffplay", "afplay"):
        if shutil.which(cmd):
            return cmd
    return None


def play(path: Path, player: str) -> None:
    if player == "ffplay":
        subprocess.run(
            ["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet", str(path)],
            check=False,
        )
    else:
        subprocess.run([player, str(path)], check=False,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def wav_duration(path: Path) -> float:
    with wave.open(io.BytesIO(path.read_bytes())) as wf:
        return wf.getnframes() / wf.getframerate()


# ── Prompt ────────────────────────────────────────────────────────────────────

PROMPT = "  Result? [y]es / [n]o / [s]kip / [r]eplay / [q]uit : "

COLOURS = {
    "pass":  "\033[32m",
    "fail":  "\033[31m",
    "skip":  "\033[33m",
    "reset": "\033[0m",
}


def ask(path: Path, player: str) -> str:
    """Play file, prompt user, return 'pass', 'fail', or 'skip'."""
    while True:
        play(path, player)
        try:
            answer = input(PROMPT).strip().lower()
        except (EOFError, KeyboardInterrupt):
            print()
            return "quit"

        if answer in ("y", "yes", ""):
            return "pass"
        if answer in ("n", "no"):
            return "fail"
        if answer in ("s", "skip"):
            return "skip"
        if answer in ("r", "replay"):
            print("  Replaying...")
            continue
        if answer in ("q", "quit"):
            return "quit"
        print("  Please enter y, n, s, r, or q.")


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Review Koel test audio outputs")
    parser.add_argument("--dir", default=str(OUT_DIR), help="Directory of WAV files")
    parser.add_argument("--filter", default=None,
                        help="Only play files whose name contains this string")
    parser.add_argument("--tests", nargs="+", type=int, metavar="N", default=None,
                        help="Review only these 1-indexed files (from sorted order)")
    args = parser.parse_args()

    out_dir = Path(args.dir)
    if not out_dir.exists():
        print(f"ERROR: Output directory not found: {out_dir}")
        print("Run  python scripts/test_models.py  first.")
        sys.exit(1)

    player = find_player()
    if player is None:
        print("ERROR: No audio player found. Install aplay (alsa-utils) or ffplay (ffmpeg).")
        sys.exit(1)

    all_files = sorted(out_dir.glob("*.wav"))
    if args.filter:
        all_files = [f for f in all_files if args.filter in f.name]

    # Build indexed list preserving original 1-based position
    indexed: list[tuple[int, Path]] = list(enumerate(all_files, 1))
    if args.tests:
        test_set = set(args.tests)
        indexed = [(i, f) for i, f in indexed if i in test_set]

    if not indexed:
        print(f"No WAV files found in {out_dir}" +
              (f" matching '{args.filter}'" if args.filter else "") +
              (f" for tests {sorted(args.tests)}" if args.tests else "") + ".")
        sys.exit(0)

    total = len(all_files)
    print(f"Koel audio review — {len(indexed)}/{total} file(s) — player: {player}")
    print(f"Directory: {out_dir.resolve()}/")
    if args.filter:
        print(f"Filter:    '{args.filter}'")
    if args.tests:
        print(f"Tests:     {sorted(args.tests)}")
    print()
    print("Controls: y=pass  n=fail  s=skip  r=replay  q=quit")
    print("─" * 60)

    scores: list[tuple[str, str]] = []  # (filename, result)

    for i, path in indexed:
        dur = wav_duration(path)
        desc = DESCRIPTIONS.get(path.stem, path.stem)
        print(f"\n[{i}/{total}] {desc}  ({dur:.1f}s)")
        print(f"           {path.name}")

        sidecar = path.with_suffix(".json")
        if sidecar.exists():
            meta = json.loads(sidecar.read_text())
            if "text" in meta:
                print(f"\n  Text:\n    {meta['text']}")
            if meta.get("caption"):
                print(f"\n  Caption:\n    {meta['caption']}")
            if meta.get("speed") and meta["speed"] != 1.0:
                print(f"  Speed: {meta['speed']}")
            if meta.get("volume_db") and meta["volume_db"] != 0.0:
                print(f"  Volume: {meta['volume_db']:+.1f} dB")
            if "segments" in meta:
                print()
                if meta.get("default_caption"):
                    print(f"  Default caption:\n    {meta['default_caption']}")
                for seg in meta["segments"]:
                    spk = seg.get("speaker") or "—"
                    print(f"\n  [{spk}]  {seg['text']}")
                    if seg.get("caption"):
                        print(f"  Caption: {seg['caption']}")

        result = ask(path, player)

        if result == "quit":
            print("\nReview stopped early.")
            break

        scores.append((path.name, result))
        colour = COLOURS.get(result, "")
        reset = COLOURS["reset"]
        tag = {"pass": "✓ PASS", "fail": "✗ FAIL", "skip": "– SKIP"}[result]
        print(f"  → {colour}{tag}{reset}")

    # ── Summary ───────────────────────────────────────────────────────────────
    if not scores:
        print("\nNo files reviewed.")
        return

    passed = [n for n, r in scores if r == "pass"]
    failed = [n for n, r in scores if r == "fail"]
    skipped = [n for n, r in scores if r == "skip"]
    reviewed = len(passed) + len(failed)

    print("\n" + "─" * 60)
    print("Summary")
    print("─" * 60)

    if reviewed > 0:
        pct = round(100 * len(passed) / reviewed)
        bar_len = 30
        filled = round(bar_len * len(passed) / reviewed)
        bar = "█" * filled + "░" * (bar_len - filled)
        print(f"  Score : {COLOURS['pass']}{len(passed)}{COLOURS['reset']}"
              f" / {reviewed} passed  ({pct}%)")
        print(f"  [{bar}]")
    else:
        print("  Score : n/a (all skipped)")

    if failed:
        print(f"\n  {COLOURS['fail']}Failed ({len(failed)}):{COLOURS['reset']}")
        for name in failed:
            print(f"    • {name}")

    if skipped:
        print(f"\n  {COLOURS['skip']}Skipped ({len(skipped)}):{COLOURS['reset']}")
        for name in skipped:
            print(f"    • {name}")

    print()


if __name__ == "__main__":
    main()
