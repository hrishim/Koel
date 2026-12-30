#!/usr/bin/env python3
"""
Chatterbox TTS sidecar worker.

Runs as a subprocess of the Koel server in its own virtual environment
(chatterbox-tts + transformers==5.2.0), isolated from the main venv
which requires transformers==4.57.3.

Usage: chatterbox_worker.py <variant> <model_dir>
  variant: turbo | standard | multilingual

Protocol: newline-delimited JSON on stdin/stdout. Stderr is forwarded to
the parent process and appears in the Koel server log.

  stdin requests:
    {"type": "synthesize", "text": "...", "language": "...", "audio_prompt_b64": "<base64 or null>", "options": {...}}
    {"type": "shutdown"}

  stdout responses:
    {"status": "ready",  "sample_rate": 24000}   (once, on startup)
    {"status": "ok",     "audio": "<base64 WAV>"}
    {"status": "error",  "message": "..."}

Voice reference: if audio_prompt_b64 is provided, it is decoded to a temp file
and passed to generate(). If absent, the model uses its bundled default voice
(conds.pt loaded automatically by from_local()).
"""

import base64
import io
import json
import sys
import tempfile
import wave
from pathlib import Path


def _log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def _respond(obj: dict) -> None:
    print(json.dumps(obj), flush=True)


def _numpy_to_wav(arr, sample_rate: int) -> bytes:
    import numpy as np
    pcm = (arr * 32768).clip(-32768, 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def _detect_audio_ext(data: bytes) -> str:
    """Detect WAV or MP3 from magic bytes; default to .wav."""
    if data[:3] == b'ID3' or (len(data) >= 2 and data[0] == 0xFF and (data[1] & 0xE0) == 0xE0):
        return ".mp3"
    return ".wav"


def load_model(variant: str, model_dir: str):
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    _log(f"[chatterbox-{variant}] Loading model from {model_dir} on {device}")

    ckpt = Path(model_dir)

    # Redirect stdout → stderr during load to prevent library noise (e.g.
    # "loaded PerthNet...") from landing on stdout and corrupting the JSON
    # protocol the parent process reads.
    sys.stdout = sys.stderr
    try:
        if variant == "turbo":
            from chatterbox.tts_turbo import ChatterboxTurboTTS
            model = ChatterboxTurboTTS.from_local(ckpt, device)
        elif variant == "standard":
            from chatterbox.tts import ChatterboxTTS
            model = ChatterboxTTS.from_local(ckpt, device)
        elif variant == "multilingual":
            from chatterbox.mtl_tts import ChatterboxMultilingualTTS
            model = ChatterboxMultilingualTTS.from_local(ckpt, device)
        else:
            raise ValueError(f"Unknown variant: {variant!r}")
    finally:
        sys.stdout = sys.__stdout__

    _log(f"[chatterbox-{variant}] Loaded. Sample rate: {model.sr}Hz")
    return model


def synthesize(model, variant: str, text: str, language: str | None,
               audio_prompt_path: str | None, options: dict) -> bytes:
    import torch

    kwargs: dict = {}

    if audio_prompt_path is not None:
        kwargs["audio_prompt_path"] = audio_prompt_path

    if variant == "turbo":
        kwargs["exaggeration"] = options.get("exaggeration", 0.0)
        kwargs["cfg_weight"] = options.get("cfg_weight", 0.0)
    elif variant == "standard":
        kwargs["exaggeration"] = options.get("exaggeration", 0.5)
        kwargs["cfg_weight"] = options.get("cfg_weight", 0.5)
    elif variant == "multilingual":
        kwargs["language_id"] = language or "en"
        kwargs["exaggeration"] = options.get("exaggeration", 0.5)
        kwargs["cfg_weight"] = options.get("cfg_weight", 0.5)

    with torch.no_grad():
        wav = model.generate(text, **kwargs)

    arr = wav.squeeze().cpu().numpy()
    return _numpy_to_wav(arr, model.sr)


def main():
    if len(sys.argv) < 3:
        _log("Usage: chatterbox_worker.py <variant> <model_dir>")
        _log("  variant: turbo | standard | multilingual")
        sys.exit(1)

    variant = sys.argv[1]
    model_dir = sys.argv[2]

    if variant not in ("turbo", "standard", "multilingual"):
        _log(f"Unknown variant: {variant!r}. Must be turbo, standard, or multilingual.")
        sys.exit(1)

    model = load_model(variant, model_dir)
    _respond({"status": "ready", "sample_rate": model.sr})

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue

        try:
            req = json.loads(line)
        except json.JSONDecodeError as e:
            _respond({"status": "error", "message": f"JSON decode error: {e}"})
            continue

        req_type = req.get("type")

        if req_type == "shutdown":
            break

        elif req_type == "synthesize":
            tmp_path = None
            try:
                audio_b64 = req.get("audio_prompt_b64")
                if audio_b64:
                    audio_bytes = base64.b64decode(audio_b64)
                    ext = _detect_audio_ext(audio_bytes)
                    with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
                        tmp.write(audio_bytes)
                        tmp_path = tmp.name
                    prompt_path = tmp_path
                else:
                    prompt_path = None  # use conds.pt default voice

                # Redirect stdout → stderr during synthesis to prevent tqdm
                # progress bars and chatterbox print() calls from landing on
                # stdout and corrupting the JSON protocol.
                sys.stdout = sys.stderr
                try:
                    wav_bytes = synthesize(
                        model, variant,
                        text=req["text"],
                        language=req.get("language"),
                        audio_prompt_path=prompt_path,
                        options=req.get("options", {}),
                    )
                finally:
                    sys.stdout = sys.__stdout__

                _respond({"status": "ok", "audio": base64.b64encode(wav_bytes).decode()})
            except Exception as e:
                if sys.stdout is not sys.__stdout__:
                    sys.stdout = sys.__stdout__
                _respond({"status": "error", "message": str(e)})
            finally:
                if tmp_path:
                    Path(tmp_path).unlink(missing_ok=True)

        else:
            _respond({"status": "error", "message": f"Unknown request type: {req_type!r}"})


if __name__ == "__main__":
    main()
