"""
F5-TTS Indian English backend — fine-tuned weights for Indian English accent.

Same architecture and interface as f5-tts (zero-shot voice cloning, multi-style
support, all inference options). Weights are the fine-tuned checkpoint at
models/f5-tts/indian_english_multi/; vocab is shared with the base model.
"""

from pathlib import Path
from typing import Any

from koel.backends.base import ModelInfo
from koel.backends.f5tts import F5TTSBackend
from koel.backends import registry


class F5TTSIndicEnBackend(F5TTSBackend):
    """
    Fine-tuned F5-TTS for Indian English accent.

    Identical interface to f5-tts: zero-shot voice cloning via audio_prompt,
    multi-style synthesis via voices dict, and all inference options (nfe_step,
    cfg_strength, speed, seed, remove_silence, sway_sampling_coef, target_rms).

    Weights live at models/f5-tts/indian_english_multi/; vocab is shared with
    the base F5-TTS model at models/f5-tts/F5TTS_v1_Base/vocab.txt.
    """

    def load(self, model_dir: str) -> None:
        import torch
        from f5_tts.api import F5TTS

        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"[f5-tts-indic-en] Loading model on {device}")

        # Weights live alongside the base f5-tts model, not in model_dir itself
        models_dir = Path(model_dir).parent
        indic_dir = models_dir / "f5-tts" / "indian_english_multi"

        ckpt_candidates = sorted(
            indic_dir.glob("model_*.safetensors"),
            key=lambda p: int(p.stem.split("_")[1]),
        )
        if not ckpt_candidates:
            raise RuntimeError(
                f"No .safetensors checkpoint found in {indic_dir}. "
                "Expected fine-tuned weights at models/f5-tts/indian_english_multi/."
            )
        ckpt_file = str(ckpt_candidates[-1])

        # Vocab is shared with the base model — fine-tuning does not change it
        vocab_path = models_dir / "f5-tts" / "F5TTS_v1_Base" / "vocab.txt"
        vocab_file = str(vocab_path) if vocab_path.exists() else ""

        print(f"[f5-tts-indic-en] Checkpoint: {ckpt_file}")
        print(f"[f5-tts-indic-en] Vocab: {vocab_file or '(using package default)'}")

        self._model = F5TTS(
            model="F5TTS_v1_Base",
            ckpt_file=ckpt_file,
            vocab_file=vocab_file,
            device=device,
        )

        self._loaded = True
        print("[f5-tts-indic-en] Loaded. Sample rate: 24000Hz")

    def get_info(self) -> ModelInfo:
        base = super().get_info()
        return ModelInfo(
            name="f5-tts-indic-en",
            loaded=self._loaded,
            languages=["en"],
            speakers=None,
            features=base.features,
            options_schema=base.options_schema,
            max_text_chars=base.max_text_chars,
            max_chunks=base.max_chunks,
            max_total_chars=base.max_total_chars,
            recommended_timeout_s=base.recommended_timeout_s,
            vram_gb=base.vram_gb,
        )


registry.register("f5-tts-indic-en", F5TTSIndicEnBackend())
