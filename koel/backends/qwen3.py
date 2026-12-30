from typing import Any

from koel.backends.base import TTSBackend, ModelInfo
from koel.backends import registry


# CustomVoice model speakers
SPEAKERS = ["Vivian", "Serena", "Uncle_Fu", "Dylan", "Eric", "Ryan", "Aiden", "Ono_Anna", "Sohee"]
DEFAULT_SPEAKER = "Ryan"

# Language name mapping: ISO code -> Qwen3-TTS language name
LANGUAGE_MAP = {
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
DEFAULT_LANGUAGE = "English"


class Qwen3Backend(TTSBackend):
    """
    Backend for Qwen3-TTS CustomVoice (https://huggingface.co/collections/Qwen/qwen3-tts).

    Uses the CustomVoice model variant which provides 9 preset speakers and
    instruction-based delivery control. No reference audio required.

    Speaker selection via 'speaker' field (Vivian, Serena, Uncle_Fu, Dylan, Eric,
    Ryan, Aiden, Ono_Anna, Sohee).

    Language can be specified as an ISO code (en, zh, ja, ko, de, fr, ru, pt, es, it)
    or as a full name (English, Chinese, etc.). Defaults to English.

    options:
      instruction (str): Natural language delivery instruction,
                         e.g. "Speak in an excited, energetic tone."
    """

    def __init__(self) -> None:
        self._model = None

    def load(self, model_dir: str) -> None:
        import torch
        from qwen_tts import Qwen3TTSModel

        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        print(f"[qwen3-tts] Loading model from {model_dir} on {device}")

        self._model = Qwen3TTSModel.from_pretrained(
            model_dir,
            device_map=device,
            dtype=torch.bfloat16,
        )
        self._loaded = True
        print("[qwen3-tts] Loaded.")

    def unload(self) -> None:
        import torch
        self._model = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        self._loaded = False

    def synthesize(self, text: str, speaker: str | None, language: str | None, options: dict[str, Any]) -> bytes:
        from koel.audio import _numpy_to_wav

        if not self._loaded:
            raise RuntimeError("Qwen3-TTS backend is not loaded")

        speaker = speaker or DEFAULT_SPEAKER
        if speaker not in SPEAKERS:
            raise RuntimeError(f"Unknown speaker '{speaker}'. Available: {', '.join(SPEAKERS)}")

        # Accept ISO code or full name for language
        lang_name = LANGUAGE_MAP.get(language or "", language or DEFAULT_LANGUAGE)
        if lang_name not in LANGUAGE_MAP.values():
            lang_name = DEFAULT_LANGUAGE

        instruct = options.get("instruction", "")

        wavs, sr = self._model.generate_custom_voice(
            text=text,
            language=lang_name,
            speaker=speaker,
            instruct=instruct,
        )

        return _numpy_to_wav(wavs[0], sample_rate=sr)

    def get_info(self) -> ModelInfo:
        return ModelInfo(
            name="qwen3-tts",
            loaded=self._loaded,
            languages=list(LANGUAGE_MAP.keys()),
            speakers=SPEAKERS,
            features=["instruction"],
            options_schema={
                "instruction": {
                    "type": "string",
                    "description": "Natural language delivery instruction, e.g. 'Speak in an excited tone'.",
                }
            },
        )


registry.register("qwen3-tts", Qwen3Backend())
