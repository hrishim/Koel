"""
F5-TTS Indian English backend — fine-tuned weights for Indian English accent.

Same architecture and interface as f5-tts (zero-shot voice cloning, multi-style
support, all inference options). Weights: huggingface.co/hrishim/f5-tts-indic-en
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

    Weights and vocab live at models/<model name>/.
    """

    def __init__(self, name: str, released_checkpoint: str) -> None:
        super().__init__()
        self._name = name
        self._released_checkpoint = released_checkpoint

    def load(self, model_dir: str) -> None:
        import torch
        from f5_tts.api import F5TTS

        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"[{self._name}] Loading model on {device}")

        # koel pull saves to model_dir; older installs keep the weights beside f5-tts
        own_dir = Path(model_dir)
        base_dir = own_dir.parent / "f5-tts"
        candidates = []
        for weights_dir in (own_dir, base_dir / "indian_english_multi"):
            candidates = sorted(
                weights_dir.glob("model_*.safetensors"),
                key=lambda p: int(p.stem.split("_")[1]),
            )
            if candidates:
                break
        if not candidates:
            raise RuntimeError(
                f"No model_*.safetensors checkpoint found in {own_dir}. "
                f"Download the weights with: koel pull {self._name}"
            )
        # Prefer the released checkpoint; otherwise use the one with the most steps
        ckpt_file = str(next((c for c in candidates if c.name == self._released_checkpoint), candidates[-1]))

        # Fine-tuning does not change the vocab, so the base model copy also works
        vocab_file = next(
            (str(v) for v in (own_dir / "vocab.txt", base_dir / "F5TTS_v1_Base" / "vocab.txt") if v.exists()),
            "",
        )

        print(f"[{self._name}] Checkpoint: {ckpt_file}")
        print(f"[{self._name}] Vocab: {vocab_file or '(using package default)'}")

        self._model = F5TTS(
            model="F5TTS_v1_Base",
            ckpt_file=ckpt_file,
            vocab_file=vocab_file,
            device=device,
        )

        self._loaded = True
        print(f"[{self._name}] Loaded. Sample rate: 24000Hz")

    def get_info(self) -> ModelInfo:
        base = super().get_info()
        return ModelInfo(
            name=self._name,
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


for _name, _checkpoint in (
    ("f5-tts-indic-en", "model_80000.safetensors"),
    ("f5-tts-indic-en-137k", "model_137200.safetensors"),
):
    registry.register(_name, F5TTSIndicEnBackend(_name, _checkpoint))
