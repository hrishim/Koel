"""
Indic Parler-TTS backend — thin sidecar client.

The actual model runs in a subprocess (koel/sidecar/indic_parler_worker.py)
inside its own virtual environment (parler-tts==0.2.2 + transformers==4.46.1),
isolated from the main venv which pins transformers==4.57.3 for qwen-tts.

The subprocess communicates over newline-delimited JSON on stdin/stdout.
Audio is returned as base64-encoded WAV. Stderr from the subprocess is
forwarded to this process's stderr and appears in the Koel server log.
"""

import base64
import json
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

from koel.backends.base import TTSBackend, ModelInfo
from koel.backends import registry

_WORKER_SCRIPT = Path(__file__).parent.parent / "sidecar" / "indic_parler_worker.py"


# ---------------------------------------------------------------------------
# Speaker / language metadata (unchanged)
# ---------------------------------------------------------------------------

# 68 unique voices across 18 languages. Speaker name must appear in the caption.
# Language is inferred from the speaker name by the model — not passed separately.
SPEAKERS_BY_LANGUAGE: dict[str, list[str]] = {
    "as":  ["Amit", "Sita", "Poonam", "Rakesh"],
    "bn":  ["Arjun", "Aditi", "Tapan", "Rashmi", "Arnav", "Riya"],
    "brx": ["Bikram", "Maya", "Kalpana"],
    "hne": ["Bhanu", "Champa"],
    "doi": ["Karan"],
    "en":  [
        "Thoma", "Mary", "Swapna", "Dinesh", "Meera", "Jatin",
        "Aakash", "Sneha", "Kabir", "Tisha", "Chingkhei", "Thoiba",
        "Priya", "Tarun", "Gauri", "Nisha", "Raghav", "Kavya",
        "Ravi", "Vikas", "Riya",
    ],
    "gu":  ["Yash", "Neha"],
    "hi":  ["Rohit", "Divya", "Aman", "Rani"],
    "kn":  ["Suresh", "Anu", "Chetan", "Vidya"],
    "ml":  ["Anjali", "Anju", "Harish"],
    "mni": ["Laishram", "Ranjit"],
    "mr":  ["Sanjay", "Sunita", "Nikhil", "Radha", "Varun", "Isha"],
    "ne":  ["Amrita"],
    "or":  ["Manas", "Debjani"],
    "pa":  ["Divjot", "Gurpreet"],
    "sa":  ["Aryan"],
    "ta":  ["Kavitha", "Jaya"],
    "te":  ["Prakash", "Lalitha", "Kiran"],
}

# Flat deduplicated list ("Riya" appears in both bn and en — 69 entries → 68 unique)
SPEAKERS: list[str] = list(dict.fromkeys(
    name for names in SPEAKERS_BY_LANGUAGE.values() for name in names
))

# Recommended speakers per the HF model card (Tamil: Jaya only, not Kavitha)
RECOMMENDED_SPEAKERS: list[str] = [
    "Amit", "Sita",           # Assamese
    "Arjun", "Aditi",         # Bengali
    "Bikram", "Maya",         # Bodo
    "Bhanu", "Champa",        # Chhattisgarhi
    "Karan",                  # Dogri
    "Thoma", "Mary",          # English
    "Yash", "Neha",           # Gujarati
    "Rohit", "Divya",         # Hindi
    "Suresh", "Anu",          # Kannada
    "Anjali", "Harish",       # Malayalam
    "Laishram", "Ranjit",     # Manipuri
    "Sanjay", "Sunita",       # Marathi
    "Amrita",                 # Nepali
    "Manas", "Debjani",       # Odia
    "Divjot", "Gurpreet",     # Punjabi
    "Aryan",                  # Sanskrit
    "Jaya",                   # Tamil
    "Prakash", "Lalitha",     # Telugu
]

# hne (Chhattisgarhi) and pa (Punjabi) added — documented speakers exist for both.
# kok, mai, sat, sd, ur remain (model supports them) but have no documented speakers.
LANGUAGES: list[str] = [
    "as", "bn", "brx", "doi", "en", "gu", "hi", "hne",
    "kn", "kok", "mai", "ml", "mni", "mr", "ne", "or",
    "pa", "sa", "sat", "sd", "ta", "te", "ur",
]


# ---------------------------------------------------------------------------
# Backend
# ---------------------------------------------------------------------------

class IndicParlerBackend(TTSBackend):
    """
    Backend for Indic Parler-TTS (https://huggingface.co/ai4bharat/indic-parler-tts).

    Runs the model in an isolated sidecar subprocess to avoid the
    parler-tts==0.2.2 / transformers==4.57.3 version conflict.

    Style/emotion is controlled via a natural language caption describing the
    desired voice. The speaker name must appear in the caption.

    options:
      caption (str): Full natural language description of desired voice and style.
                     If provided, 'speaker' is ignored — include the name in the caption.
    """

    def __init__(self) -> None:
        self._proc: subprocess.Popen | None = None
        self._sample_rate: int | None = None
        self._lock = threading.Lock()   # serialize JSON requests to worker

    def load(self, model_dir: str) -> None:
        from koel.config import settings

        python = settings.parler_python
        print(f"[indic-parler] Spawning sidecar: {python} {_WORKER_SCRIPT} {model_dir}")

        self._proc = subprocess.Popen(
            [python, str(_WORKER_SCRIPT), model_dir],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )

        # Forward worker stderr to our stderr (appears in Koel server log)
        def _fwd_stderr():
            for line in self._proc.stderr:
                sys.stderr.buffer.write(line)
                sys.stderr.buffer.flush()
        threading.Thread(target=_fwd_stderr, daemon=True).start()

        # Block until the worker signals it's ready (model fully loaded)
        ready_raw = self._proc.stdout.readline()
        if not ready_raw:
            raise RuntimeError("Sidecar worker exited before sending ready signal")
        ready = json.loads(ready_raw)
        if ready.get("status") != "ready":
            self._proc.kill()
            self._proc = None
            raise RuntimeError(f"Sidecar worker startup failed: {ready}")

        self._sample_rate = ready["sample_rate"]
        self._loaded = True
        print(f"[indic-parler] Sidecar ready. Sample rate: {self._sample_rate}Hz")

    def unload(self) -> None:
        if self._proc is not None:
            try:
                self._proc.stdin.write(b'{"type":"shutdown"}\n')
                self._proc.stdin.flush()
                self._proc.wait(timeout=10)
            except Exception:
                self._proc.kill()
            self._proc = None
        self._sample_rate = None
        self._loaded = False

    def _call_worker(self, request: dict) -> dict:
        """Send one JSON request to the worker and return its JSON response."""
        with self._lock:
            line = (json.dumps(request) + "\n").encode()
            self._proc.stdin.write(line)
            self._proc.stdin.flush()
            response_raw = self._proc.stdout.readline()
            if not response_raw:
                raise RuntimeError("Sidecar worker closed stdout unexpectedly")
            return json.loads(response_raw)

    def synthesize(self, text: str, speaker: str | None, language: str | None,
                   options: dict[str, Any]) -> bytes:
        from koel.audio import apply_speed, apply_volume

        if not self._loaded:
            raise RuntimeError("Indic Parler-TTS backend is not loaded")

        resp = self._call_worker({
            "type": "synthesize",
            "text": text,
            "speaker": speaker,
            "language": language,
            "options": options,
        })

        if resp["status"] != "ok":
            raise RuntimeError(f"Sidecar error: {resp.get('message')}")

        wav = base64.b64decode(resp["audio"])
        wav = apply_speed(wav, options.get("speed", 1.0))
        wav = apply_volume(wav, options.get("volume_db", 0.0))
        return wav

    def synthesize_batch(self, requests: list[dict]) -> list[bytes]:
        """Synthesize multiple texts in a single batched generate() call."""
        from koel.audio import apply_speed, apply_volume

        if not self._loaded:
            raise RuntimeError("Indic Parler-TTS backend is not loaded")

        resp = self._call_worker({
            "type": "synthesize_batch",
            "requests": requests,
        })

        if resp["status"] != "ok":
            raise RuntimeError(f"Sidecar error: {resp.get('message')}")

        wavs = []
        for audio_b64, req in zip(resp["audios"], requests):
            wav = base64.b64decode(audio_b64)
            options = req.get("options", {})
            wav = apply_speed(wav, options.get("speed", 1.0))
            wav = apply_volume(wav, options.get("volume_db", 0.0))
            wavs.append(wav)
        return wavs

    def get_info(self) -> ModelInfo:
        return ModelInfo(
            name="indic-parler",
            loaded=self._loaded,
            languages=LANGUAGES,
            speakers=SPEAKERS,
            speakers_by_language=SPEAKERS_BY_LANGUAGE,
            features=["caption"],
            max_text_chars=350,        # reduced from 500: batch mode degrades quality near the end of longer chunks
            max_chunks=4,              # chunks are batched in one generate() call
            max_total_chars=1400,      # 4 × 350
            batch_chunks=True,
            recommended_timeout_s=120,
            vram_gb=8.0,
            options_schema={
                "caption": {
                    "type": "string",
                    "description": (
                        "Full natural language description of the desired voice and style. "
                        "Must include the speaker name, e.g. \"Rohit's voice is expressive...\". "
                        "If provided, the 'speaker' field is ignored. "
                        "This is also the preferred way to control pace — describe it in the caption."
                    ),
                },
                "repetition_penalty": {
                    "type": "number",
                    "description": (
                        "Penalises the model for repeating tokens (default 1.0 = no penalty). "
                        "Values in the range 1.1–1.3 reduce word repetition artifacts. "
                        "The /synthesize/stream endpoint uses 1.1 by default."
                    ),
                },
                "do_sample": {
                    "type": "boolean",
                    "description": "Enable sampling (default true). Greedy decoding (false) causes early EOS for non-English scripts — leave this true.",
                },
                "temperature": {
                    "type": "number",
                    "description": "Sampling temperature (default 1.0). Only effective when do_sample is true.",
                },
                "top_p": {
                    "type": "number",
                    "description": "Nucleus sampling threshold (default 1.0). Only effective when do_sample is true.",
                },
                "speed": {
                    "type": "number",
                    "description": "Playback speed multiplier via post-processing (default 1.0). Prefer describing pace in the caption for natural results.",
                },
                "volume_db": {
                    "type": "number",
                    "description": "Volume adjustment in dB (default 0.0). Positive = louder, negative = quieter.",
                },
            },
        )


registry.register("indic-parler", IndicParlerBackend())
