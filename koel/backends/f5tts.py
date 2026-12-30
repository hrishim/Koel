"""
F5-TTS backend — direct in-process.

F5-TTS is a flow-matching Diffusion Transformer TTS model with zero-shot voice
cloning. A reference audio clip is required; the model has no built-in voice.

GitHub:      https://github.com/SWivid/F5-TTS
HuggingFace: https://huggingface.co/SWivid/F5-TTS
"""

import base64
import os
import tempfile
from pathlib import Path
from typing import Any

from koel.backends.base import TTSBackend, ModelInfo
from koel.backends import registry


class F5TTSBackend(TTSBackend):
    """
    Backend for F5-TTS v1 Base.

    Zero-shot voice cloning via reference audio. No named speakers.
    options.audio_prompt (base64-encoded WAV or MP3, 3–12s) is required —
    the model has no built-in default voice.

    If options.ref_text is not provided, the reference audio is auto-transcribed
    using Whisper (openai/whisper-large-v3-turbo), which adds a few seconds on
    the first call. Providing ref_text skips Whisper entirely.
    """

    def __init__(self) -> None:
        self._model = None

    def load(self, model_dir: str) -> None:
        import torch
        from f5_tts.api import F5TTS

        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"[f5-tts] Loading model from {model_dir} on {device}")

        model_root = Path(model_dir)

        # Locate checkpoint — prefer F5TTS_v1_Base/ subdir, fall back to any safetensors
        ckpt_candidates = sorted(model_root.glob("F5TTS_v1_Base/model_*.safetensors"))
        if not ckpt_candidates:
            ckpt_candidates = sorted(model_root.glob("**/*.safetensors"))
        if not ckpt_candidates:
            raise RuntimeError(
                f"No .safetensors checkpoint found in {model_dir}. "
                "Run 'koel pull f5-tts' to download weights."
            )
        # Pick highest step count (last alphabetically among sorted names)
        ckpt_file = str(ckpt_candidates[-1])

        # Locate vocab file
        vocab_path = model_root / "F5TTS_v1_Base" / "vocab.txt"
        if not vocab_path.exists():
            vocab_candidates = list(model_root.glob("**/vocab.txt"))
            vocab_file = str(vocab_candidates[0]) if vocab_candidates else ""
        else:
            vocab_file = str(vocab_path)

        print(f"[f5-tts] Checkpoint: {ckpt_file}")
        print(f"[f5-tts] Vocab: {vocab_file or '(using package default)'}")

        self._model = F5TTS(
            model="F5TTS_v1_Base",
            ckpt_file=ckpt_file,
            vocab_file=vocab_file,
            device=device,
        )

        self._loaded = True
        print("[f5-tts] Loaded. Sample rate: 24000Hz")

    def unload(self) -> None:
        import torch
        self._model = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        self._loaded = False

    def _infer_segment(
        self,
        ref_bytes: bytes,
        ref_text: str,
        gen_text: str,
        options: dict[str, Any],
    ):
        """Run infer() for one segment. Returns (wav_numpy_1d, sample_rate)."""
        import numpy as np
        import soundfile as sf
        import torch
        import torchaudio

        suffix = ".wav" if ref_bytes[:4] == b"RIFF" else ".mp3"
        tmp_ref = None
        try:
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tf:
                tf.write(ref_bytes)
                tmp_ref = tf.name

            # torchaudio 2.6+ delegates torchaudio.load() to torchcodec, which
            # requires FFmpeg shared libraries that may not be available or compatible.
            # We patch torchaudio.load for the duration of the infer() call to use
            # soundfile instead, which reads from the same file without torchcodec.
            def _sf_load(path, *args, **kwargs):
                data, sr = sf.read(path, dtype="float32", always_2d=True)
                return torch.from_numpy(data.T), sr  # (channels, samples)

            _orig_load = torchaudio.load
            torchaudio.load = _sf_load
            try:
                wav, sr, _ = self._model.infer(
                    ref_file=tmp_ref,
                    ref_text=ref_text,
                    gen_text=gen_text,
                    nfe_step=int(options.get("nfe_step", 32)),
                    cfg_strength=float(options.get("cfg_strength", 2.0)),
                    speed=float(options.get("speed", 1.0)),
                    seed=options.get("seed"),
                    sway_sampling_coef=float(options.get("sway_sampling_coef", -1)),
                    target_rms=float(options.get("target_rms", 0.1)),
                    remove_silence=bool(options.get("remove_silence", False)),
                    show_info=lambda msg: None,
                    progress=None,
                )
            finally:
                torchaudio.load = _orig_load
        finally:
            if tmp_ref and os.path.exists(tmp_ref):
                os.unlink(tmp_ref)

        if wav is None or (hasattr(wav, "__len__") and len(wav) == 0):
            raise RuntimeError("F5-TTS produced no audio output")

        arr = np.asarray(wav, dtype=np.float32)
        if arr.ndim > 1:
            arr = arr.mean(axis=0)
        return arr, int(sr)

    def synthesize(self, text: str, speaker: str | None, language: str | None,
                   options: dict[str, Any]) -> bytes:
        from koel.audio import _numpy_to_wav
        import numpy as np

        if not self._loaded:
            raise RuntimeError("F5-TTS backend is not loaded")

        voices = options.get("voices")  # dict: name → {audio_prompt, ref_text}

        if voices:
            return self._synthesize_multistyle(text, voices, options)

        # --- single-voice path ---
        audio_prompt_b64 = options.get("audio_prompt")
        if not audio_prompt_b64:
            raise RuntimeError(
                "F5-TTS requires a reference audio clip. "
                "Pass a base64-encoded WAV or MP3 (3–12s) as options.audio_prompt."
            )

        try:
            ref_bytes = base64.b64decode(audio_prompt_b64)
        except Exception as e:
            raise RuntimeError(f"Failed to decode options.audio_prompt: {e}") from e

        ref_text = options.get("ref_text", "")

        arr, sr = self._infer_segment(ref_bytes, ref_text, text, options)
        return _numpy_to_wav(arr, sr)

    def _synthesize_multistyle(
        self,
        text: str,
        voices: dict[str, Any],
        options: dict[str, Any],
    ) -> bytes:
        """
        Multi-style synthesis. Text uses [voice_name] markers to switch voices.

        Example text:  "[excited] Welcome to the show! [calm] Today we cover three topics."
        Example voices: {"excited": {"audio_prompt": "<b64>", "ref_text": "..."},
                         "calm":    {"audio_prompt": "<b64>", "ref_text": "..."}}

        Segments without a leading marker use the first voice in the dict.
        """
        import re
        import numpy as np
        from koel.audio import _numpy_to_wav

        # Decode all reference clips upfront and validate
        voice_refs: dict[str, tuple[bytes, str]] = {}
        for name, vdef in voices.items():
            b64 = vdef.get("audio_prompt")
            if not b64:
                raise RuntimeError(f"voices['{name}'] is missing audio_prompt")
            try:
                ref_bytes = base64.b64decode(b64)
            except Exception as e:
                raise RuntimeError(f"Failed to decode voices['{name}'].audio_prompt: {e}") from e
            voice_refs[name] = (ref_bytes, vdef.get("ref_text", ""))

        default_voice = next(iter(voice_refs))

        # Split text into (voice_name, segment_text) pairs.
        # Markers: [voice_name] at any position in text.
        pattern = re.compile(r"\[(" + "|".join(re.escape(n) for n in voice_refs) + r")\]")
        parts = pattern.split(text)

        # parts alternates: [pre_text, voice1, segment1, voice2, segment2, ...]
        # The first element is text before any marker (may be empty).
        segments: list[tuple[str, str]] = []
        pre = parts[0].strip()
        if pre:
            segments.append((default_voice, pre))

        for i in range(1, len(parts) - 1, 2):
            voice_name = parts[i]
            segment_text = parts[i + 1].strip()
            if segment_text:
                segments.append((voice_name, segment_text))

        if not segments:
            raise RuntimeError("No text segments found after parsing style markers")

        arrays = []
        sr = None
        silence_samples = None

        for voice_name, seg_text in segments:
            ref_bytes, ref_text = voice_refs[voice_name]
            arr, seg_sr = self._infer_segment(ref_bytes, ref_text, seg_text, options)
            if sr is None:
                sr = seg_sr
                silence_samples = int(sr * 0.05)  # 50 ms gap between segments
            if silence_samples:
                arrays.append(np.zeros(silence_samples, dtype=np.float32))
            arrays.append(arr)

        combined = np.concatenate(arrays)
        return _numpy_to_wav(combined, sr)

    def get_info(self) -> ModelInfo:
        return ModelInfo(
            name="f5-tts",
            loaded=self._loaded,
            languages=["en", "zh"],
            speakers=None,
            features=["audio_prompt"],
            max_text_chars=1000,
            max_chunks=4,
            max_total_chars=4000,
            recommended_timeout_s=120,
            vram_gb=3.5,
            options_schema={
                "audio_prompt": {
                    "type": "string",
                    "description": (
                        "Required. Base64-encoded reference audio clip (WAV or MP3, 3–12s). "
                        "The model clones the voice from this clip. "
                        "F5-TTS has no built-in default voice."
                    ),
                },
                "ref_text": {
                    "type": "string",
                    "description": (
                        "Transcript of the reference audio clip. "
                        "If omitted, the reference is auto-transcribed using Whisper "
                        "(adds a few seconds on first call per unique reference clip). "
                        "Providing this skips Whisper and speeds up synthesis."
                    ),
                },
                "nfe_step": {
                    "type": "integer",
                    "description": (
                        "Number of diffusion steps (default 32). "
                        "Lower (e.g. 16) is faster at some quality cost; "
                        "higher (e.g. 64) gives better quality at the cost of speed."
                    ),
                },
                "cfg_strength": {
                    "type": "number",
                    "description": (
                        "Classifier-free guidance strength (default 2.0). "
                        "Controls how closely the output matches the reference voice. "
                        "Typical range 0.5–5.0."
                    ),
                },
                "speed": {
                    "type": "number",
                    "description": (
                        "Speech rate multiplier (default 1.0). Applied during generation, "
                        "not as post-processing — pitch is not affected."
                    ),
                },
                "seed": {
                    "type": "integer",
                    "description": "Random seed for reproducible output (default: random each call).",
                },
                "remove_silence": {
                    "type": "boolean",
                    "description": "Trim leading and trailing silence from output (default false).",
                },
                "sway_sampling_coef": {
                    "type": "number",
                    "description": (
                        "Sway sampling coefficient (default -1). "
                        "-1 uses model defaults; positive values introduce more expressiveness variation."
                    ),
                },
                "target_rms": {
                    "type": "number",
                    "description": "RMS normalisation target for output loudness (default 0.1).",
                },
                "voices": {
                    "type": "object",
                    "description": (
                        "Multi-style mode. Map of voice name → {audio_prompt, ref_text}. "
                        "Tag segments in text with [voice_name] to switch styles. "
                        "Segments before the first marker use the first voice in the dict. "
                        "When voices is set, options.audio_prompt is ignored. "
                        "Example: voices={\"calm\":{\"audio_prompt\":\"<b64>\"},\"excited\":{\"audio_prompt\":\"<b64>\"}} "
                        "with text \"[excited] Welcome! [calm] Today's topics are...\""
                    ),
                },
            },
        )


registry.register("f5-tts", F5TTSBackend())
