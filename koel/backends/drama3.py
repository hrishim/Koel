"""
Fish Audio Drama 3 backend — thin client for a local audio.cpp server.

Drama 3 is a 35B mixture-of-experts TTS model (~3B active). Koel runs the pruned
English + Hindi GGUF build (~13.5 GB), which fits entirely on a 24 GB GPU.

Inference happens in audio.cpp's prebuilt `audiocpp_server`, started as a
subprocess on a free loopback port when the model is loaded and stopped when it
is unloaded. See scripts/setup_drama3.sh for installing the runtime and weights.

Voice cloning: pass a base64 clip as options.audio_prompt AND its exact transcript
as options.ref_text.

Koel must do the chunking. When audio.cpp was given a 3,500-character text to
split itself, whole sentences went missing from the audio; the same text sent as
separate chunks of up to 600 characters was complete.
"""

import atexit
import base64
import io
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import wave
from pathlib import Path
from typing import Any

from koel.backends import registry
from koel.backends.base import ModelInfo, TTSBackend

_PREFIX = "[drama3]"
_MODEL_ID = "drama3"
_STARTUP_TIMEOUT_S = 180
_REQUEST_TIMEOUT_S = 300

# Normal speech is ~15-19 characters per second. Much faster than that means the
# model skipped text, so the chunk is generated again with another seed.
_MAX_CHARS_PER_S = 24.0
_MAX_ATTEMPTS = 3

_DEFAULTS = {"temperature": 0.75, "top_p": 0.85, "top_k": 4097}


def _to_wav(data: bytes) -> bytes:
    """audio.cpp only accepts WAV references; convert MP3 and others to mono WAV."""
    from pydub import AudioSegment

    buf = io.BytesIO()
    AudioSegment.from_file(io.BytesIO(data)).set_channels(1).set_sample_width(2).export(buf, format="wav")
    return buf.getvalue()


def _duration_s(wav_bytes: bytes) -> float:
    with wave.open(io.BytesIO(wav_bytes)) as w:
        return w.getnframes() / w.getframerate()


def _library_path(runtime_dir: Path) -> str:
    """The prebuilt server ships its CUDA libraries but not libnccl; use the pip one."""
    dirs = [str(runtime_dir)]
    dirs += [str(p) for p in Path(sys.prefix).glob("lib/python*/site-packages/nvidia/nccl/lib")]
    if os.environ.get("LD_LIBRARY_PATH"):
        dirs.append(os.environ["LD_LIBRARY_PATH"])
    return ":".join(dirs)


class Drama3Backend(TTSBackend):

    def __init__(self) -> None:
        self._proc: subprocess.Popen | None = None
        self._url: str | None = None
        atexit.register(self.unload)

    # ── Lifecycle ─────────────────────────────────────────────────────────────

    def load(self, model_dir: str) -> None:
        from koel.config import settings

        runtime_dir = Path(settings.audiocpp_dir)
        server = runtime_dir / "audiocpp_server"
        if not server.exists():
            raise RuntimeError(f"audio.cpp server not found at {server}. Run scripts/setup_drama3.sh.")
        weights = sorted(Path(model_dir).glob("*.gguf"))
        if not weights:
            raise RuntimeError(f"No .gguf file found in {model_dir}. Run scripts/setup_drama3.sh.")

        tmp_dir = runtime_dir / "tmp"
        tmp_dir.mkdir(exist_ok=True)

        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]

        config = {
            "host": "127.0.0.1", "port": port, "device": 0, "backend": "cuda", "threads": 8,
            "models": [{
                "id": _MODEL_ID, "family": "fish_drama3", "path": str(weights[0]),
                "task": "clon", "mode": "offline",
                "session_options": {
                    "moe_cpu_expert_layers": "0",
                    "fish_drama3.perf_mode": "cuda_perf",
                    "fish_drama3.codec_backend": "same",
                    "fish_drama3.codec_window_frames": "32",
                    "fish_drama3.codec_overlap": "true",
                    "fish_drama3.context_length": "2048",
                },
            }],
        }
        with tempfile.NamedTemporaryFile("w", prefix="koel-drama3-", suffix=".json", delete=False) as f:
            json.dump(config, f)

        print(f"{_PREFIX} Starting {server} on port {port} with {weights[0].name}")
        try:
            self._proc = subprocess.Popen(
                [str(server), "--config", f.name],
                cwd=runtime_dir,
                # Own TMPDIR: audio.cpp uses a fixed folder name in /tmp, which fails
                # if another user has already created it.
                env={**os.environ, "LD_LIBRARY_PATH": _library_path(runtime_dir), "TMPDIR": str(tmp_dir)},
                stdin=subprocess.DEVNULL,
            )
            self._url = f"http://127.0.0.1:{port}"
            self._wait_ready()
        except Exception:
            self.unload()
            raise
        finally:
            os.unlink(f.name)

        self._loaded = True
        print(f"{_PREFIX} Ready")

    def _wait_ready(self) -> None:
        deadline = time.monotonic() + _STARTUP_TIMEOUT_S
        while time.monotonic() < deadline:
            if self._proc.poll() is not None:
                raise RuntimeError(f"audio.cpp server exited during startup (code {self._proc.returncode})")
            try:
                with urllib.request.urlopen(f"{self._url}/health", timeout=2) as r:
                    if json.load(r).get("status") == "ok":
                        return
            except (OSError, ValueError):
                pass
            time.sleep(0.5)
        raise RuntimeError(f"audio.cpp server was not ready after {_STARTUP_TIMEOUT_S} s")

    def unload(self) -> None:
        if self._proc is not None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.wait()
        self._proc = None
        self._url = None
        self._loaded = False

    # ── Synthesis ─────────────────────────────────────────────────────────────

    def _request(self, payload: dict[str, Any]) -> bytes:
        req = urllib.request.Request(
            f"{self._url}/v1/audio/speech",
            json.dumps(payload).encode(),
            {"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=_REQUEST_TIMEOUT_S) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            raise RuntimeError(f"Drama 3 error {e.code}: {e.read().decode(errors='replace')[:500]}")
        except OSError as e:
            if self._proc is None or self._proc.poll() is not None:
                self.unload()  # so that the next request starts it again
            raise RuntimeError(f"Drama 3 server request failed: {e}")

    def synthesize(self, text: str, speaker: str | None, language: str | None,
                   options: dict[str, Any]) -> bytes:
        if not self._loaded:
            raise RuntimeError("Drama 3 backend is not loaded")

        audio_prompt = options.get("audio_prompt")
        ref_text = options.get("ref_text")
        if not audio_prompt or not ref_text:
            raise RuntimeError("Drama 3 needs options.audio_prompt (base64 clip) and options.ref_text (its transcript)")
        try:
            reference = base64.b64encode(_to_wav(base64.b64decode(audio_prompt))).decode()
        except Exception as e:
            raise RuntimeError(f"Could not read audio_prompt: {e}")

        seed = int(options.get("seed", 42))
        best: bytes | None = None
        for attempt in range(_MAX_ATTEMPTS):
            wav = self._request({
                "model": _MODEL_ID,
                "input": text,
                "voice_ref": {"type": "base64", "data": reference},
                "reference_text": ref_text,
                "response_format": "wav",
                "seed": seed + attempt,
                "max_tokens": 1536,
                "options": {"text_chunk_size": 4000,
                            **{k: options.get(k, v) for k, v in _DEFAULTS.items()}},
            })
            if best is None or _duration_s(wav) > _duration_s(best):
                best = wav
            if len(text) <= _MAX_CHARS_PER_S * max(_duration_s(wav), 0.01):
                return wav
            print(f"{_PREFIX} {_duration_s(wav):.1f}s is too short for {len(text)} characters "
                  f"(seed {seed + attempt}, attempt {attempt + 1}/{_MAX_ATTEMPTS})")
        raise RuntimeError(
            f"Drama 3 skipped text in all {_MAX_ATTEMPTS} attempts "
            f"(longest take {_duration_s(best):.1f}s for {len(text)} characters)"
        )

    def get_info(self) -> ModelInfo:
        return ModelInfo(
            name="drama3",
            loaded=self._loaded,
            languages=["en", "hi"],
            speakers=None,
            features=["audio_prompt", "ref_text", "inline_cues"],
            max_text_chars=400,
            max_chunks=20,
            max_total_chars=8000,
            recommended_timeout_s=300,
            vram_gb=14.5,
            options_schema={
                "audio_prompt": {"type": "string", "description": "Required. Base64 reference clip (WAV or MP3); 10-30 s recommended."},
                "ref_text": {"type": "string", "description": "Required. Exact transcript of the reference clip."},
                "seed": {"type": "integer", "description": "Random seed (default 42)."},
                "temperature": {"type": "number", "description": "Sampling temperature (default 0.75)."},
                "top_p": {"type": "number", "description": "Nucleus sampling (default 0.85)."},
                "top_k": {"type": "integer", "description": "Default 4097 (no limit). Low values can cause silent takes."},
            },
        )


registry.register("drama3", Drama3Backend())
