#!/usr/bin/env python3
"""
Koel model test suite.

Runs end-to-end synthesis tests against a running Koel server.
Saves all audio to test_output/ so you can listen to each result.

Test numbering:
  1–19     indic-parler tests
  101–114  veena tests
  201–209  qwen3-tts tests

Usage:
    python scripts/test_models.py [--base-url http://localhost:8880]
    python scripts/test_models.py --models indic-parler veena qwen3-tts
    python scripts/test_models.py --models qwen3-tts
    python scripts/test_models.py --tests 12 13 112 201 207 208
"""

import argparse
import base64
import io
import json
import sys
import wave
from pathlib import Path

import httpx

SAMPLES_DIR = Path("test_samples")
OUT_DIR = Path("test_output")

PASS = "\033[32mPASS\033[0m"
FAIL = "\033[31mFAIL\033[0m"
DIM  = "\033[2m"
RST  = "\033[0m"

results: list[tuple[str, bool, str]] = []


# ── Helpers ───────────────────────────────────────────────────────────────────

def sample(filename: str) -> str:
    return (SAMPLES_DIR / filename).read_text().strip()


def sample_audio_b64(filename: str) -> str:
    """Read a binary audio file from test_samples/ and return as base64 string."""
    return base64.b64encode((SAMPLES_DIR / filename).read_bytes()).decode()


def first_sentence(text: str) -> str:
    """Return the first sentence — keeps Veena within its ~8s generation window."""
    for sep in (". ", "। "):
        idx = text.find(sep)
        if idx != -1:
            return text[:idx + 1]
    return text


def wav_duration(data: bytes) -> float:
    with wave.open(io.BytesIO(data)) as wf:
        return wf.getnframes() / wf.getframerate()


def save(name: str, data: bytes, meta: dict | None = None) -> Path:
    OUT_DIR.mkdir(exist_ok=True)
    path = OUT_DIR / name
    path.write_bytes(data)
    if meta:
        path.with_suffix(".json").write_text(json.dumps(meta, ensure_ascii=False, indent=2))
    return path


def _print_details(text: str = "", options: dict | None = None) -> None:
    """Print full text and notable options under a test result line."""
    if text:
        print(f'    {DIM}"{text}"{RST}')
    if options:
        caption = options.get("caption")
        if caption:
            print(f'    {DIM}caption: "{caption}"{RST}')
        speed = options.get("speed")
        if speed and speed != 1.0:
            print(f'    {DIM}speed: {speed}{RST}')
        volume_db = options.get("volume_db")
        if volume_db and volume_db != 0.0:
            print(f'    {DIM}volume_db: {volume_db:+.1f}{RST}')
        if options.get("audio_prompt"):
            print(f'    {DIM}audio_prompt: <base64 clip>{RST}')
        exaggeration = options.get("exaggeration")
        if exaggeration is not None:
            print(f'    {DIM}exaggeration: {exaggeration}{RST}')


def record(label: str, ok: bool, note: str = "") -> None:
    tag = PASS if ok else FAIL
    print(f"  [{tag}] {label}" + (f"  — {note}" if note else ""))
    results.append((label, ok, note))


def load_model(c: httpx.Client, name: str) -> bool:
    r = c.post(f"/models/{name}/load")
    if r.status_code == 200:
        print(f"\n  Loaded {name}")
        return True
    print(f"\n  Could not load {name}: {r.status_code} {r.text[:120]}")
    return False


def unload_model(c: httpx.Client, name: str) -> None:
    c.post(f"/models/{name}/unload")
    print(f"  Unloaded {name}")


def synthesize(c: httpx.Client, label: str, filename: str, **payload) -> bytes | None:
    r = c.post("/synthesize", json=payload)
    text = payload.get("text", "")
    options = payload.get("options") or {}
    meta = {"text": text}
    if options.get("caption"):
        meta["caption"] = options["caption"]
    if options.get("speed", 1.0) != 1.0:
        meta["speed"] = options["speed"]
    if options.get("volume_db", 0.0) != 0.0:
        meta["volume_db"] = options["volume_db"]
    if r.status_code == 200:
        path = save(filename, r.content, meta)
        dur = wav_duration(r.content)
        record(label, True, f"{dur:.1f}s → {path.name}")
    else:
        record(label, False, f"HTTP {r.status_code}: {r.text[:120]}")
    _print_details(text=text, options=options)
    warning = r.headers.get("x-koel-warning")
    if warning:
        print(f"    {DIM}⚠  {warning}{RST}")
    return r.content if r.status_code == 200 else None


# ── Tests ─────────────────────────────────────────────────────────────────────

def test_health(c: httpx.Client) -> None:
    print("\n── Health ───────────────────────────────────────────────────")
    r = c.get("/health")
    record("GET /health", r.status_code == 200, r.text[:60])


def test_indic_parler(c: httpx.Client, test_ns: set[int] | None = None) -> None:
    print("\n── Indic Parler-TTS ─────────────────────────────────────────")

    if not load_model(c, "indic-parler"):
        record("indic-parler: load", False, "skipping all indic-parler tests")
        return

    # [1] Sanskrit — Arthashastra passage on treasury and prosperity
    if test_ns is None or 1 in test_ns:
        synthesize(
            c, "[1] Indic Parler · Sanskrit · speaker=Aryan", "indic_parler_aryan_sanskrit.wav",
            model="indic-parler", speaker="Aryan", text=sample("sanskrit_arthashastra.txt"),
        )

    # [2] Tamil — recommended speaker Jaya
    if test_ns is None or 2 in test_ns:
        synthesize(
            c, "[2] Indic Parler · Tamil · speaker=Jaya", "indic_parler_jaya_tamil.wav",
            model="indic-parler", speaker="Jaya", text=sample("tamil_markets.txt"),
        )

    # [3] Tamil — speaker Kavitha
    if test_ns is None or 3 in test_ns:
        synthesize(
            c, "[3] Indic Parler · Tamil · speaker=Kavitha", "indic_parler_kavitha_tamil.wav",
            model="indic-parler", speaker="Kavitha", text=sample("tamil_markets.txt"),
        )

    # [4] Kannada — recommended speaker Suresh
    if test_ns is None or 4 in test_ns:
        synthesize(
            c, "[4] Indic Parler · Kannada · speaker=Suresh", "indic_parler_suresh_kannada.wav",
            model="indic-parler", speaker="Suresh", text=sample("kannada_markets.txt"),
        )

    # [5] Kannada — recommended speaker Anu
    if test_ns is None or 5 in test_ns:
        synthesize(
            c, "[5] Indic Parler · Kannada · speaker=Anu", "indic_parler_anu_kannada.wav",
            model="indic-parler", speaker="Anu", text=sample("kannada_markets.txt"),
        )

    # [6] Telugu — recommended speaker Prakash
    if test_ns is None or 6 in test_ns:
        synthesize(
            c, "[6] Indic Parler · Telugu · speaker=Prakash", "indic_parler_prakash_telugu.wav",
            model="indic-parler", speaker="Prakash", text=sample("telugu_markets.txt"),
        )

    # [7] Telugu — recommended speaker Lalitha
    if test_ns is None or 7 in test_ns:
        synthesize(
            c, "[7] Indic Parler · Telugu · speaker=Lalitha", "indic_parler_lalitha_telugu.wav",
            model="indic-parler", speaker="Lalitha", text=sample("telugu_markets.txt"),
        )

    # [8] English — Thoma, intro content
    if test_ns is None or 8 in test_ns:
        synthesize(
            c, "[8] Indic Parler · English · speaker=Thoma · intro", "indic_parler_thoma_intro.wav",
            model="indic-parler", speaker="Thoma", text=sample("english_intro.txt"),
        )

    # [9] English — Mary, energy content
    if test_ns is None or 9 in test_ns:
        synthesize(
            c, "[9] Indic Parler · English · speaker=Mary · energy", "indic_parler_mary_energy.wav",
            model="indic-parler", speaker="Mary", text=sample("english_energy.txt"),
        )

    # [10] English — Thoma, corporate content
    if test_ns is None or 10 in test_ns:
        synthesize(
            c, "[10] Indic Parler · English · speaker=Thoma · corporate", "indic_parler_thoma_corporate.wav",
            model="indic-parler", speaker="Thoma", text=sample("english_corporate.txt"),
        )

    # [11] English — Mary, markets content
    if test_ns is None or 11 in test_ns:
        synthesize(
            c, "[11] Indic Parler · English · speaker=Mary · markets", "indic_parler_mary_markets.wav",
            model="indic-parler", speaker="Mary", text=sample("english_markets.txt"),
        )

    # [12] English long — 724 chars, Thoma, tests batched chunking (3 chunks)
    if test_ns is None or 12 in test_ns:
        synthesize(
            c, "[12] Indic Parler · English · speaker=Thoma · long text (batched chunks)", "indic_parler_thoma_long.wav",
            model="indic-parler", speaker="Thoma", text=sample("english_long.txt"),
        )

    # [13] Over max_total_chars (1400) — expect 400, no WAV saved
    if test_ns is None or 13 in test_ns:
        long_text = sample("english_long.txt") * 2  # ~1448 chars > 1400
        r = c.post("/synthesize", json={"model": "indic-parler", "speaker": "Thoma", "text": long_text})
        record("[13] Indic Parler · text > max_total_chars (1400) → expect 400", r.status_code == 400,
               f"HTTP {r.status_code}")

    # [14] Hindi — recommended speaker Rohit
    if test_ns is None or 14 in test_ns:
        synthesize(
            c, "[14] Indic Parler · Hindi · speaker=Rohit", "indic_parler_rohit_hindi_intro.wav",
            model="indic-parler", speaker="Rohit", text=sample("hindi_intro.txt"),
        )

    # [15] Hindi — recommended speaker Divya
    if test_ns is None or 15 in test_ns:
        synthesize(
            c, "[15] Indic Parler · Hindi · speaker=Divya", "indic_parler_divya_hindi_energy.wav",
            model="indic-parler", speaker="Divya", text=sample("hindi_energy.txt"),
        )

    # [16] Custom caption — authoritative anchor style
    if test_ns is None or 16 in test_ns:
        synthesize(
            c, "[16] Indic Parler · English · caption=authoritative anchor", "indic_parler_caption_anchor.wav",
            model="indic-parler", text=sample("english_intro.txt"),
            options={
                "caption": (
                    "Thoma's voice is authoritative and clear, with a measured pace "
                    "and the gravitas of a seasoned news anchor. Studio quality recording."
                )
            },
        )

    # [17] Custom caption — concerned/urgent style
    if test_ns is None or 17 in test_ns:
        synthesize(
            c, "[17] Indic Parler · English · caption=concerned/urgent", "indic_parler_caption_urgent.wav",
            model="indic-parler", text=sample("english_energy.txt"),
            options={
                "caption": (
                    "Mary speaks with urgency and concern, slightly faster than normal, "
                    "emphasising the seriousness of the situation. High quality recording."
                )
            },
        )

    # [18] Speed — post-processing (also shifts pitch slightly)
    if test_ns is None or 18 in test_ns:
        synthesize(
            c, "[18] Indic Parler · English · speed=0.8 (post-process)", "indic_parler_speed_slow.wav",
            model="indic-parler", speaker="Thoma", text=sample("english_intro.txt"),
            options={"speed": 0.8},
        )

    # [19] Volume
    if test_ns is None or 19 in test_ns:
        synthesize(
            c, "[19] Indic Parler · English · volume_db=-6", "indic_parler_volume_quiet.wav",
            model="indic-parler", speaker="Thoma", text=sample("english_intro.txt"),
            options={"volume_db": -6.0},
        )

    unload_model(c, "indic-parler")


def test_veena(c: httpx.Client, test_ns: set[int] | None = None) -> None:
    print("\n── Veena ────────────────────────────────────────────────────")

    if not load_model(c, "veena"):
        record("veena: load", False, "skipping all veena tests")
        return

    # [101] English — kavya
    if test_ns is None or 101 in test_ns:
        synthesize(
            c, "[101] Veena · English · speaker=kavya · intro", "veena_kavya_intro.wav",
            model="veena", speaker="kavya", text=sample("veena_intro.txt"),
        )

    # [102] English — agastya
    if test_ns is None or 102 in test_ns:
        synthesize(
            c, "[102] Veena · English · speaker=agastya · energy", "veena_agastya_energy.wav",
            model="veena", speaker="agastya", text=sample("veena_energy.txt"),
        )

    # [103] English — maitri
    if test_ns is None or 103 in test_ns:
        synthesize(
            c, "[103] Veena · English · speaker=maitri · corporate", "veena_maitri_corporate.wav",
            model="veena", speaker="maitri", text=sample("veena_corporate.txt"),
        )

    # [104] English — vinaya
    if test_ns is None or 104 in test_ns:
        synthesize(
            c, "[104] Veena · English · speaker=vinaya · markets", "veena_vinaya_markets.wav",
            model="veena", speaker="vinaya", text=sample("veena_markets.txt"),
        )

    # [105] English — agastya, LPG crisis content
    if test_ns is None or 105 in test_ns:
        synthesize(
            c, "[105] Veena · English · speaker=agastya · LPG crisis", "veena_agastya_lpg_crisis.wav",
            model="veena", speaker="agastya", text=sample("veena_lpg_crisis.txt"),
        )

    # [106] English — kavya, steel rally content
    if test_ns is None or 106 in test_ns:
        synthesize(
            c, "[106] Veena · English · speaker=kavya · steel rally", "veena_kavya_steel_rally.wav",
            model="veena", speaker="kavya", text=sample("veena_steel_rally.txt"),
        )

    # [107] Hindi — kavya
    if test_ns is None or 107 in test_ns:
        synthesize(
            c, "[107] Veena · Hindi · speaker=kavya · intro", "veena_kavya_hindi_intro.wav",
            model="veena", speaker="kavya", text=sample("veena_hindi_intro.txt"),
        )

    # [108] Hindi — agastya
    if test_ns is None or 108 in test_ns:
        synthesize(
            c, "[108] Veena · Hindi · speaker=agastya · energy", "veena_agastya_hindi_energy.wav",
            model="veena", speaker="agastya", text=sample("veena_hindi_energy.txt"),
        )

    # [109] Hinglish — maitri
    if test_ns is None or 109 in test_ns:
        synthesize(
            c, "[109] Veena · Hinglish · speaker=maitri · markets", "veena_maitri_hinglish_markets.wav",
            model="veena", speaker="maitri", text=sample("veena_hinglish_markets.txt"),
        )

    # [110] Low temperature — more consistent delivery
    if test_ns is None or 110 in test_ns:
        synthesize(
            c, "[110] Veena · English · speaker=vinaya · low temperature (0.2)", "veena_vinaya_closing_temp_low.wav",
            model="veena", speaker="vinaya", text=sample("veena_closing.txt"),
            options={"temperature": 0.2, "top_p": 0.8},
        )

    # [111] Speed — post-processing
    if test_ns is None or 111 in test_ns:
        synthesize(
            c, "[111] Veena · English · speed=1.2 (post-process)", "veena_speed_fast.wav",
            model="veena", speaker="kavya", text=sample("veena_intro.txt"),
            options={"speed": 1.2},
        )

    # [112] Volume
    if test_ns is None or 112 in test_ns:
        synthesize(
            c, "[112] Veena · English · volume_db=+3", "veena_volume_loud.wav",
            model="veena", speaker="kavya", text=sample("veena_intro.txt"),
            options={"volume_db": 3.0},
        )

    # [113] Chunking — multi-sentence text auto-split and cross-faded
    if test_ns is None or 113 in test_ns:
        synthesize(
            c, "[113] Veena · English · speaker=maitri · 3-sentence chunked synthesis", "veena_maitri_chunked.wav",
            model="veena", speaker="maitri", text=sample("veena_multi_sentence.txt"),
        )

    # [114] Over max_total_chars — expect 400, no WAV saved
    if test_ns is None or 114 in test_ns:
        long_text = sample("veena_multi_sentence.txt") * 7  # ~1946 chars > 1800
        r = c.post("/synthesize", json={"model": "veena", "speaker": "kavya", "text": long_text})
        record("[114] Veena · text > max_total_chars → expect 400", r.status_code == 400,
               f"HTTP {r.status_code}")

    unload_model(c, "veena")


def test_qwen3_tts(c: httpx.Client, test_ns: set[int] | None = None) -> None:
    print("\n── Qwen3-TTS ────────────────────────────────────────────────")

    if not load_model(c, "qwen3-tts"):
        record("qwen3-tts: load", False, "skipping all qwen3-tts tests")
        return

    # [201] English — Ryan, intro content
    if test_ns is None or 201 in test_ns:
        synthesize(
            c, "[201] Qwen3-TTS · English · speaker=Ryan · intro", "qwen_ryan_intro.wav",
            model="qwen3-tts", speaker="Ryan", language="en", text=sample("veena_intro.txt"),
        )

    # [202] English — Aiden, markets content
    if test_ns is None or 202 in test_ns:
        synthesize(
            c, "[202] Qwen3-TTS · English · speaker=Aiden · markets", "qwen_aiden_markets.wav",
            model="qwen3-tts", speaker="Aiden", language="en", text=sample("veena_markets.txt"),
        )

    # [203] English — Ryan, corporate content
    if test_ns is None or 203 in test_ns:
        synthesize(
            c, "[203] Qwen3-TTS · English · speaker=Ryan · corporate", "qwen_ryan_corporate.wav",
            model="qwen3-tts", speaker="Ryan", language="en", text=sample("veena_corporate.txt"),
        )

    # [204] English — Ryan, instruct (note: unreliable for this model variant)
    if test_ns is None or 204 in test_ns:
        synthesize(
            c, "[204] Qwen3-TTS · English · speaker=Ryan · instruct (unreliable)", "qwen_ryan_instruct.wav",
            model="qwen3-tts", speaker="Ryan", language="en", text=sample("veena_energy.txt"),
            options={"instruct": "Very urgent. Speak fast."},
        )

    # [205] Speed — post-processing
    if test_ns is None or 205 in test_ns:
        synthesize(
            c, "[205] Qwen3-TTS · English · speaker=Ryan · speed=1.2", "qwen_ryan_speed_fast.wav",
            model="qwen3-tts", speaker="Ryan", language="en", text=sample("veena_intro.txt"),
            options={"speed": 1.2},
        )

    # [207] English — Ryan, concerned instruct
    if test_ns is None or 207 in test_ns:
        synthesize(
            c, "[207] Qwen3-TTS · English · speaker=Ryan · instruct=concerned", "qwen_ryan_concerned.wav",
            model="qwen3-tts", speaker="Ryan", language="en", text=sample("emotion_concerned.txt"),
            options={"instruct": "Speak with grave concern and urgency, like a reporter delivering alarming breaking news."},
        )

    # [208] English — Aiden, excited instruct
    if test_ns is None or 208 in test_ns:
        synthesize(
            c, "[208] Qwen3-TTS · English · speaker=Aiden · instruct=excited", "qwen_aiden_excited.wav",
            model="qwen3-tts", speaker="Aiden", language="en", text=sample("emotion_excited.txt"),
            options={"instruct": "Speak with infectious excitement and energy, like someone who just made a big discovery."},
        )

    # [209] English — Ryan, news reader instruct, longer text (724 chars)
    if test_ns is None or 209 in test_ns:
        synthesize(
            c, "[209] Qwen3-TTS · English · speaker=Ryan · instruct=news reader · long text", "qwen_ryan_news_long.wav",
            model="qwen3-tts", speaker="Ryan", language="en", text=sample("english_long.txt"),
            options={"instruct": "Speak in the measured, authoritative tone of a professional broadcast news anchor. Clear diction, steady pace, calm gravitas."},
        )

    # [206] Over max_text_chars (750) — expect 400
    if test_ns is None or 206 in test_ns:
        long_text = sample("english_long.txt") * 2  # ~1448 chars > 750
        r = c.post("/synthesize", json={"model": "qwen3-tts", "speaker": "Ryan", "text": long_text})
        record("[206] Qwen3-TTS · text > max_text_chars (750) → expect 400", r.status_code == 400,
               f"HTTP {r.status_code}")

    unload_model(c, "qwen3-tts")


def test_chatterbox_turbo(c: httpx.Client, test_ns: set[int] | None = None) -> None:
    print("\n── Chatterbox Turbo ─────────────────────────────────────────")

    if not load_model(c, "chatterbox-turbo"):
        record("chatterbox-turbo: load", False, "skipping all chatterbox-turbo tests")
        return

    # [301] Default voice (conds.pt) — no audio_prompt
    if test_ns is None or 301 in test_ns:
        synthesize(
            c, "[301] Chatterbox Turbo · default voice · intro", "chatterbox_turbo_default_intro.wav",
            model="chatterbox-turbo", text=sample("english_intro.txt"),
        )

    # [302] Voice cloning — use output of test 301 as reference
    if test_ns is None or 302 in test_ns:
        ref_path = OUT_DIR / "chatterbox_turbo_default_intro.wav"
        if ref_path.exists():
            synthesize(
                c, "[302] Chatterbox Turbo · voice cloning (ref=301 output) · markets", "chatterbox_turbo_cloned_markets.wav",
                model="chatterbox-turbo", text=sample("english_markets.txt"),
                options={"audio_prompt": base64.b64encode(ref_path.read_bytes()).decode()},
            )
        else:
            record("[302] Chatterbox Turbo · voice cloning", False, "skipped — run test 301 first to generate reference audio")

    # [303] Paralinguistic tags — [laugh] and [chuckle] embedded in text
    if test_ns is None or 303 in test_ns:
        synthesize(
            c, "[303] Chatterbox Turbo · paralinguistic tags ([laugh], [chuckle])", "chatterbox_turbo_paralinguistic.wav",
            model="chatterbox-turbo",
            text="Good morning everyone. [chuckle] I have to say, today's numbers are quite something. [laugh] I don't even know where to begin.",
        )

    # [304] High exaggeration — more dramatic delivery
    if test_ns is None or 304 in test_ns:
        synthesize(
            c, "[304] Chatterbox Turbo · exaggeration=0.8", "chatterbox_turbo_exaggeration.wav",
            model="chatterbox-turbo", text=sample("emotion_excited.txt"),
            options={"exaggeration": 0.8},
        )

    # [305] Voice cloning + high cfg_weight — strong adherence to reference
    if test_ns is None or 305 in test_ns:
        ref_path = OUT_DIR / "chatterbox_turbo_default_intro.wav"
        if ref_path.exists():
            synthesize(
                c, "[305] Chatterbox Turbo · voice cloning · cfg_weight=0.9", "chatterbox_turbo_cfg_high.wav",
                model="chatterbox-turbo", text=sample("english_corporate.txt"),
                options={
                    "audio_prompt": base64.b64encode(ref_path.read_bytes()).decode(),
                    "cfg_weight": 0.9,
                },
            )
        else:
            record("[305] Chatterbox Turbo · cfg_weight=0.9", False, "skipped — run test 301 first to generate reference audio")

    # [306] Speed post-processing
    if test_ns is None or 306 in test_ns:
        synthesize(
            c, "[306] Chatterbox Turbo · speed=1.2 (post-process)", "chatterbox_turbo_speed_fast.wav",
            model="chatterbox-turbo", text=sample("english_intro.txt"),
            options={"speed": 1.2},
        )

    # [307] Over max_total_chars (2000) — expect 400
    if test_ns is None or 307 in test_ns:
        long_text = sample("english_long.txt") * 3  # ~2172 chars > 2000
        r = c.post("/synthesize", json={"model": "chatterbox-turbo", "text": long_text})
        record("[307] Chatterbox Turbo · text > max_total_chars (2000) → expect 400", r.status_code == 400,
               f"HTTP {r.status_code}")

    # [308] Long text (multi-chunk, default voice) — 724 chars → 2 chunks, verifies chunking + join
    if test_ns is None or 308 in test_ns:
        long_wav = synthesize(
            c, "[308] Chatterbox Turbo · long text · 2 chunks · default voice", "chatterbox_turbo_long_default.wav",
            model="chatterbox-turbo", text=sample("english_long.txt"),
        )
        if long_wav:
            dur = wav_duration(long_wav)
            if dur < 5.0:
                record("[308] Chatterbox Turbo · long text · duration sanity", False,
                       f"audio too short ({dur:.1f}s) — chunking may have dropped a chunk")
            else:
                record("[308] Chatterbox Turbo · long text · duration sanity", True, f"{dur:.1f}s looks reasonable")

    # [309] Long text with voice cloning — verify reference voice is applied consistently across chunks
    if test_ns is None or 309 in test_ns:
        ref_path = OUT_DIR / "chatterbox_turbo_default_intro.wav"
        if ref_path.exists():
            synthesize(
                c, "[309] Chatterbox Turbo · long text · 2 chunks · voice cloning (ref=301 output)", "chatterbox_turbo_long_cloned.wav",
                model="chatterbox-turbo", text=sample("english_long.txt"),
                options={"audio_prompt": base64.b64encode(ref_path.read_bytes()).decode()},
            )
        else:
            record("[309] Chatterbox Turbo · long text · voice cloning", False, "skipped — run test 301 first to generate reference audio")

    unload_model(c, "chatterbox-turbo")


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Koel model test suite")
    parser.add_argument("--base-url", default="http://localhost:8880")
    parser.add_argument(
        "--models",
        nargs="+",
        choices=["indic-parler", "veena", "qwen3-tts", "chatterbox-turbo", "all"],
        default=["all"],
        help="Which model groups to run (default: all)",
    )
    parser.add_argument(
        "--tests",
        nargs="+",
        type=int,
        metavar="N",
        default=None,
        help="Run only tests with these IDs (1–19 = indic-parler, 101–114 = veena, 201–209 = qwen3-tts, 301–309 = chatterbox-turbo)",
    )
    args = parser.parse_args()

    base_url = args.base_url.rstrip("/")
    run_all = "all" in args.models
    test_ns = set(args.tests) if args.tests else None

    print(f"Koel test suite — server: {base_url}")
    print(f"Samples:          {SAMPLES_DIR.resolve()}/")
    print(f"Output:           {OUT_DIR.resolve()}/")
    if test_ns:
        print(f"Tests:            {sorted(test_ns)}")

    with httpx.Client(base_url=base_url, timeout=300) as c:
        try:
            c.get("/health")
        except httpx.ConnectError:
            print(f"\nERROR: Cannot connect to Koel server at {base_url}")
            print("Start it with:  uvicorn koel.api.main:app --port 8880")
            sys.exit(1)

        test_health(c)

        if run_all or "indic-parler" in args.models:
            test_indic_parler(c, test_ns)
        if run_all or "veena" in args.models:
            test_veena(c, test_ns)
        if run_all or "qwen3-tts" in args.models:
            test_qwen3_tts(c, test_ns)
        if run_all or "chatterbox-turbo" in args.models:
            test_chatterbox_turbo(c, test_ns)

    total = len(results)
    passed = sum(1 for _, ok, _ in results if ok)
    failed = total - passed

    print(f"\n── Summary ──────────────────────────────────────────────────")
    print(f"  {passed}/{total} passed", end="")
    if failed:
        print(f"  ({failed} failed)")
        print("\n  Failed tests:")
        for label, ok, note in results:
            if not ok:
                print(f"    • {label}: {note}")
    else:
        print("  — all passed")

    print(f"\n  Audio files saved to: {OUT_DIR.resolve()}/")
    sys.exit(0 if failed == 0 else 1)


if __name__ == "__main__":
    main()
