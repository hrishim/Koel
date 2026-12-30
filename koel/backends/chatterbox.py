"""
Chatterbox TTS backends — thin sidecar clients.

Three variants are registered:
  chatterbox-turbo        — 350M English, paralinguistic tags ([laugh] etc.), 1-step inference
  chatterbox              — 500M English, expressive control
  chatterbox-multilingual — 500M, 23+ languages

Each runs in an isolated subprocess (chatterbox-tts + transformers==5.2.0),
separated from the main venv which pins transformers==4.57.3.

Voice cloning: pass base64-encoded audio (WAV or MP3, ~10s) as options.audio_prompt.
Without it, the model uses its bundled default voice (conds.pt shipped with model weights).

The reference clip's language should match the synthesis language — voice cloning
quality degrades when they differ (accent artefacts).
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

_WORKER_SCRIPT = Path(__file__).parent.parent / "sidecar" / "chatterbox_worker.py"

_MULTILINGUAL_LANGUAGES = [
    "en", "zh", "ja", "ko", "fr", "de", "es", "ar", "pt", "it",
    "ru", "nl", "pl", "tr", "id", "vi", "th", "hi", "cs", "hu",
    "el", "fi", "uk",
]

_AUDIO_PROMPT_SCHEMA = {
    "type": "string",
    "description": (
        "Base64-encoded audio clip (~10s, WAV or MP3) to use as the voice reference for cloning. "
        "Without this, the model uses its built-in default voice (conds.pt). "
        "Reference clip language should match the synthesis language."
    ),
}

_EXAGGERATION_SCHEMA = {
    "type": "number",
    "description": "Expressiveness multiplier. Higher = more dramatic delivery.",
}

_CFG_WEIGHT_SCHEMA = {
    "type": "number",
    "description": "Adherence to the reference voice. Higher = closer match to the reference clip.",
}

_SPEED_SCHEMA = {
    "type": "number",
    "description": "Playback speed multiplier via post-processing (default 1.0).",
}


class _ChatterboxBackend(TTSBackend):

    def __init__(self, variant: str) -> None:
        self._variant = variant          # "turbo" | "standard" | "multilingual"
        self._proc: subprocess.Popen | None = None
        self._sample_rate: int | None = None
        self._lock = threading.Lock()

    @property
    def _log_prefix(self) -> str:
        return f"[chatterbox-{self._variant}]"

    # ── Lifecycle ─────────────────────────────────────────────────────────────

    def load(self, model_dir: str) -> None:
        from koel.config import settings

        python = settings.chatterbox_python
        print(f"{self._log_prefix} Spawning sidecar: {python} {_WORKER_SCRIPT} {self._variant} {model_dir}")

        self._proc = subprocess.Popen(
            [python, str(_WORKER_SCRIPT), self._variant, model_dir],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )

        def _fwd_stderr():
            for line in self._proc.stderr:
                sys.stderr.buffer.write(line)
                sys.stderr.buffer.flush()
        threading.Thread(target=_fwd_stderr, daemon=True).start()

        ready_raw = self._proc.stdout.readline()
        if not ready_raw:
            raise RuntimeError("Chatterbox sidecar exited before sending ready signal")
        ready = json.loads(ready_raw)
        if ready.get("status") != "ready":
            self._proc.kill()
            self._proc = None
            raise RuntimeError(f"Chatterbox sidecar startup failed: {ready}")

        self._sample_rate = ready["sample_rate"]
        self._loaded = True
        print(f"{self._log_prefix} Sidecar ready. Sample rate: {self._sample_rate}Hz")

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

    # ── Communication ─────────────────────────────────────────────────────────

    def _call_worker(self, request: dict) -> dict:
        with self._lock:
            line = (json.dumps(request) + "\n").encode()
            self._proc.stdin.write(line)
            self._proc.stdin.flush()
            response_raw = self._proc.stdout.readline()
            if not response_raw:
                raise RuntimeError("Chatterbox sidecar closed stdout unexpectedly")
            return json.loads(response_raw)

    # ── Synthesis ─────────────────────────────────────────────────────────────

    def synthesize(self, text: str, speaker: str | None, language: str | None,
                   options: dict[str, Any]) -> bytes:
        from koel.audio import apply_speed

        if not self._loaded:
            raise RuntimeError(f"Chatterbox ({self._variant}) backend is not loaded")

        request: dict[str, Any] = {
            "type": "synthesize",
            "text": text,
            "language": language,
            "options": {k: v for k, v in options.items() if k not in ("audio_prompt", "speed")},
        }

        audio_prompt = options.get("audio_prompt")
        if audio_prompt:
            request["audio_prompt_b64"] = audio_prompt

        resp = self._call_worker(request)
        if resp["status"] != "ok":
            raise RuntimeError(f"Chatterbox sidecar error: {resp.get('message')}")

        wav = base64.b64decode(resp["audio"])
        return apply_speed(wav, options.get("speed", 1.0))

    def get_info(self) -> ModelInfo:
        raise NotImplementedError


class _TurboBackend(_ChatterboxBackend):
    def __init__(self) -> None:
        super().__init__("turbo")

    def get_info(self) -> ModelInfo:
        return ModelInfo(
            name="chatterbox-turbo",
            loaded=self._loaded,
            languages=["en"],
            speakers=None,
            features=["audio_prompt", "paralinguistic_tags"],
            max_text_chars=500,
            max_chunks=4,
            max_total_chars=2000,
            recommended_timeout_s=60,
            vram_gb=4.0,
            options_schema={
                "audio_prompt": _AUDIO_PROMPT_SCHEMA,
                "exaggeration": {**_EXAGGERATION_SCHEMA, "description": _EXAGGERATION_SCHEMA["description"] + " Default: 0.0."},
                "cfg_weight": {**_CFG_WEIGHT_SCHEMA, "description": _CFG_WEIGHT_SCHEMA["description"] + " Default: 0.0."},
                "speed": _SPEED_SCHEMA,
            },
        )


class _StandardBackend(_ChatterboxBackend):
    def __init__(self) -> None:
        super().__init__("standard")

    def get_info(self) -> ModelInfo:
        return ModelInfo(
            name="chatterbox",
            loaded=self._loaded,
            languages=["en"],
            speakers=None,
            features=["audio_prompt"],
            max_text_chars=500,
            max_chunks=4,
            max_total_chars=2000,
            recommended_timeout_s=90,
            vram_gb=5.0,
            options_schema={
                "audio_prompt": _AUDIO_PROMPT_SCHEMA,
                "exaggeration": {**_EXAGGERATION_SCHEMA, "description": _EXAGGERATION_SCHEMA["description"] + " Default: 0.5."},
                "cfg_weight": {**_CFG_WEIGHT_SCHEMA, "description": _CFG_WEIGHT_SCHEMA["description"] + " Default: 0.5."},
                "speed": _SPEED_SCHEMA,
            },
        )


class _MultilingualBackend(_ChatterboxBackend):
    def __init__(self) -> None:
        super().__init__("multilingual")

    def get_info(self) -> ModelInfo:
        return ModelInfo(
            name="chatterbox-multilingual",
            loaded=self._loaded,
            languages=_MULTILINGUAL_LANGUAGES,
            speakers=None,
            features=["audio_prompt"],
            max_text_chars=500,
            max_chunks=4,
            max_total_chars=2000,
            recommended_timeout_s=90,
            vram_gb=5.0,
            options_schema={
                "audio_prompt": _AUDIO_PROMPT_SCHEMA,
                "exaggeration": {**_EXAGGERATION_SCHEMA, "description": _EXAGGERATION_SCHEMA["description"] + " Default: 0.5."},
                "cfg_weight": {**_CFG_WEIGHT_SCHEMA, "description": _CFG_WEIGHT_SCHEMA["description"] + " Default: 0.5."},
                "speed": _SPEED_SCHEMA,
            },
        )


registry.register("chatterbox-turbo", _TurboBackend())
registry.register("chatterbox", _StandardBackend())
registry.register("chatterbox-multilingual", _MultilingualBackend())
