from typing import Any

from koel.backends.base import TTSBackend, ModelInfo
from koel.backends import registry


# 9 built-in speakers across languages
SPEAKERS = ["Vivian", "Serena", "Uncle_Fu", "Dylan", "Eric", "Ryan", "Aiden", "Ono_Anna", "Sohee"]
DEFAULT_SPEAKER = "Ryan"

SPEAKERS_BY_LANGUAGE = {
    "zh":  ["Vivian", "Serena", "Uncle_Fu", "Dylan", "Eric"],
    "en":  ["Ryan", "Aiden"],
    "ja":  ["Ono_Anna"],
    "ko":  ["Sohee"],
}

# Map ISO language codes to Qwen's full-name format
_LANGUAGE_MAP = {
    "zh": "Chinese",
    "en": "English",
    "ja": "Japanese",
    "ko": "Korean",
    "de": "German",
    "fr": "French",
    "ru": "Russian",
    "pt": "Portuguese",
    "es": "Spanish",
    "it": "Italian",
}


class QwenBackend(TTSBackend):
    """
    Backend for Qwen3-TTS-12Hz-1.7B-CustomVoice
    (https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice).

    Multilingual TTS with 9 built-in speakers across Chinese, English,
    Japanese, and Korean. Voice style and emotion are controlled via a
    natural-language 'instruct' option — similar to indic-parler's caption.

    Language can be specified as an ISO code (en, zh, ja, ko, de, fr, ru, pt,
    es, it) or as Qwen's full name ("English", "Chinese", etc.). Defaults to
    "Auto" for automatic detection.

    Loaded in bfloat16 with flash_attention_2 if available.
    """

    def __init__(self) -> None:
        self._model = None
        self._device = None

    def load(self, model_dir: str) -> None:
        import torch

        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"[qwen] Loading model from {model_dir} on {self._device}")

        from qwen_tts import Qwen3TTSModel

        kwargs: dict[str, Any] = {
            "device_map": self._device,
            "dtype": torch.bfloat16,
        }
        try:
            kwargs["attn_implementation"] = "flash_attention_2"
            self._model = Qwen3TTSModel.from_pretrained(model_dir, **kwargs)
            print("[qwen] Loaded with flash_attention_2")
        except Exception:
            # flash_attention_2 not available — fall back to default attention
            del kwargs["attn_implementation"]
            self._model = Qwen3TTSModel.from_pretrained(model_dir, **kwargs)
            print("[qwen] Loaded (flash_attention_2 unavailable, using default attention)")

        self._loaded = True
        print("[qwen] Loaded. Sample rate: 24000Hz")

    def unload(self) -> None:
        import torch
        self._model = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        self._loaded = False

    def synthesize(self, text: str, speaker: str | None, language: str | None, options: dict[str, Any]) -> bytes:
        from koel.audio import _numpy_to_wav, apply_speed, apply_volume

        if not self._loaded:
            raise RuntimeError("Qwen backend is not loaded")

        speaker = speaker or DEFAULT_SPEAKER
        if speaker not in SPEAKERS:
            raise RuntimeError(f"Unknown speaker '{speaker}'. Available: {', '.join(SPEAKERS)}")

        # Resolve language: ISO code → Qwen name, or pass through if already a full name
        qwen_language = _LANGUAGE_MAP.get(language or "", language) if language else "Auto"
        if qwen_language not in _LANGUAGE_MAP.values():
            qwen_language = "Auto"

        instruct = options.get("instruct", "")

        try:
            wavs, sr = self._model.generate_custom_voice(
                text=text,
                language=qwen_language,
                speaker=speaker,
                instruct=instruct,
                max_new_tokens=options.get("max_new_tokens", 2048),
                top_p=options.get("top_p", 0.9),
            )
        except Exception as e:
            raise RuntimeError(f"Qwen synthesis failed: {e}") from e

        if not wavs or wavs[0] is None or len(wavs[0]) == 0:
            raise RuntimeError("Qwen produced no audio output")

        wav = _numpy_to_wav(wavs[0], sample_rate=sr)
        wav = apply_speed(wav, options.get("speed", 1.0))
        wav = apply_volume(wav, options.get("volume_db", 0.0))
        return wav

    def get_info(self) -> ModelInfo:
        return ModelInfo(
            name="qwen3-tts",
            loaded=self._loaded,
            languages=list(_LANGUAGE_MAP.keys()),
            speakers=SPEAKERS,
            features=["instruct"],
            max_text_chars=750,
            max_chunks=1,
            max_total_chars=750,
            recommended_timeout_s=120,
            vram_gb=3.5,
            speakers_by_language=SPEAKERS_BY_LANGUAGE,
            options_schema={
                "instruct": {
                    "type": "string",
                    "description": (
                        "Natural-language instruction for voice style and emotion "
                        "(e.g. 'Speak with urgency', 'Very happy tone'). "
                        "Leave empty for neutral delivery."
                    ),
                },
                "speed": {
                    "type": "number",
                    "description": "Playback speed multiplier via post-processing (default 1.0).",
                },
                "volume_db": {
                    "type": "number",
                    "description": "Volume adjustment in dB (default 0.0).",
                },
                "top_p": {
                    "type": "number",
                    "description": "Top-p sampling (default 0.9).",
                },
                "max_new_tokens": {
                    "type": "integer",
                    "description": "Maximum tokens to generate (default 2048).",
                },
            },
        )


registry.register("qwen3-tts", QwenBackend())
