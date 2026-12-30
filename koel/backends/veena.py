from typing import Any

from koel.backends.base import TTSBackend, ModelInfo
from koel.backends import registry


SPEAKERS = ["kavya", "agastya", "maitri", "vinaya"]
DEFAULT_SPEAKER = "maitri"

# Special token IDs used to frame the prompt
START_OF_SPEECH_TOKEN = 128257
END_OF_SPEECH_TOKEN   = 128258
START_OF_HUMAN_TOKEN  = 128259
END_OF_HUMAN_TOKEN    = 128260
START_OF_AI_TOKEN     = 128261
END_OF_AI_TOKEN       = 128262
AUDIO_CODE_BASE_OFFSET = 128266


class VeenaBackend(TTSBackend):
    """
    Backend for Veena (https://huggingface.co/maya-research/Veena).

    A 3B-parameter Llama-based TTS model for English, Hindi, and Hinglish.
    Audio output is decoded via the SNAC 24kHz neural codec.

    Speaker is selected via the 'speaker' field (kavya, agastya, maitri, vinaya).
    NOTE: Speaker conditioning is a known model-level limitation — maitri is reliably
    consistent; kavya, agastya, and vinaya may produce inconsistent voices across requests.
    This is an unresolved upstream issue (https://huggingface.co/maya-research/Veena/discussions/17).

    Keep inputs to one sentence (~150 chars); the model's generation window is ~8 seconds.

    Loaded with 4-bit quantization by default to reduce VRAM usage (~3GB vs 12GB).
    """

    def __init__(self) -> None:
        self._model = None
        self._tokenizer = None
        self._snac = None
        self._device = None

    def load(self, model_dir: str) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        from snac import SNAC

        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"[veena] Loading model from {model_dir} on {self._device}")

        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )

        try:
            self._model = AutoModelForCausalLM.from_pretrained(
                model_dir,
                quantization_config=quant_config,
                device_map="auto",
                trust_remote_code=True,
            )
            self._tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)

            # SNAC is downloaded to HF cache automatically on first use
            print("[veena] Loading SNAC codec (hubertsiuzdak/snac_24khz)...")
            self._snac = SNAC.from_pretrained("hubertsiuzdak/snac_24khz").eval()
            if self._device == "cuda":
                self._snac = self._snac.cuda()

        except torch.cuda.OutOfMemoryError:
            self._model = None
            self._tokenizer = None
            self._snac = None
            torch.cuda.empty_cache()
            raise RuntimeError("Not enough VRAM to load veena — free GPU memory and try again.")

        self._loaded = True
        print("[veena] Loaded. Sample rate: 24000Hz")

    def unload(self) -> None:
        import torch
        self._model = None
        self._tokenizer = None
        self._snac = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        self._loaded = False

    def synthesize(self, text: str, speaker: str | None, language: str | None, options: dict[str, Any]) -> bytes:
        import torch
        from koel.audio import _numpy_to_wav

        if not self._loaded:
            raise RuntimeError("Veena backend is not loaded")

        speaker = speaker or DEFAULT_SPEAKER
        if speaker not in SPEAKERS:
            raise RuntimeError(f"Unknown speaker '{speaker}'. Available: {', '.join(SPEAKERS)}")

        # Build prompt with speaker prefix
        prompt = f"<spk_{speaker}> {text}"
        prompt_tokens = self._tokenizer.encode(prompt, add_special_tokens=False)

        input_tokens = [
            START_OF_HUMAN_TOKEN,
            *prompt_tokens,
            END_OF_HUMAN_TOKEN,
            START_OF_AI_TOKEN,
            START_OF_SPEECH_TOKEN,
        ]
        input_ids = torch.tensor([input_tokens], device=self._model.device)

        seed = options.get("seed")
        if seed is not None:
            torch.manual_seed(int(seed))

        # Scale with text length. Empirically ~22 SNAC tokens per char at normal pace;
        # multiply by 28 (×1.3 safety margin) plus a fixed buffer.
        # The model stops at EOS naturally; this is just the safety ceiling.
        max_new_tokens = len(text) * 28 + 500

        with torch.no_grad():
            output = self._model.generate(
                input_ids,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=options.get("temperature", 0.4),
                top_p=options.get("top_p", 0.9),
                repetition_penalty=options.get("repetition_penalty", 1.05),
                pad_token_id=self._tokenizer.pad_token_id,
                eos_token_id=[END_OF_SPEECH_TOKEN, END_OF_AI_TOKEN],
            )

        # Only look at newly generated tokens; apply both lower and upper bounds
        generated_ids = output[0][len(input_tokens):].tolist()
        snac_tokens = [
            t for t in generated_ids
            if AUDIO_CODE_BASE_OFFSET <= t < (AUDIO_CODE_BASE_OFFSET + 7 * 4096)
        ]

        if not snac_tokens:
            raise RuntimeError("Veena produced no audio tokens — generation may have failed")
        if len(snac_tokens) % 7 != 0:
            # Trim to the last complete group of 7
            snac_tokens = snac_tokens[:len(snac_tokens) - (len(snac_tokens) % 7)]
        if not snac_tokens:
            raise RuntimeError("Veena produced too few audio tokens to decode")

        audio_np = self._decode_snac(snac_tokens)
        wav = _numpy_to_wav(audio_np, sample_rate=24000)

        from koel.audio import apply_speed, apply_volume
        wav = apply_speed(wav, options.get("speed", 1.0))
        wav = apply_volume(wav, options.get("volume_db", 0.0))
        return wav

    def _decode_snac(self, snac_tokens: list[int]):
        """De-interleave raw token IDs into 3-layer SNAC hierarchy and decode."""
        import torch

        # Per-position offsets: token at position i within each group of 7
        # encodes a code from codebook i (0-indexed), offset by i*4096
        offsets = [AUDIO_CODE_BASE_OFFSET + i * 4096 for i in range(7)]

        codes_lvl = [[], [], []]
        for i in range(0, len(snac_tokens), 7):
            codes_lvl[0].append(snac_tokens[i]   - offsets[0])
            codes_lvl[1].append(snac_tokens[i+1] - offsets[1])
            codes_lvl[1].append(snac_tokens[i+4] - offsets[4])
            codes_lvl[2].append(snac_tokens[i+2] - offsets[2])
            codes_lvl[2].append(snac_tokens[i+3] - offsets[3])
            codes_lvl[2].append(snac_tokens[i+5] - offsets[5])
            codes_lvl[2].append(snac_tokens[i+6] - offsets[6])

        dev = next(self._snac.parameters()).device
        hierarchical_codes = []
        for lvl_codes in codes_lvl:
            tensor = torch.tensor(lvl_codes, dtype=torch.int32, device=dev).unsqueeze(0)
            if torch.any((tensor < 0) | (tensor > 4095)):
                raise RuntimeError("SNAC token values out of valid range — generation may be corrupted")
            hierarchical_codes.append(tensor)

        with torch.inference_mode():
            audio = self._snac.decode(hierarchical_codes)

        return audio.squeeze().clamp(-1, 1).cpu().numpy()

    def get_info(self) -> ModelInfo:
        return ModelInfo(
            name="veena",
            loaded=self._loaded,
            languages=["en", "hi"],
            speakers=SPEAKERS,
            features=[],
            max_text_chars=120,
            max_chunks=15,
            max_total_chars=1800,
            recommended_timeout_s=300,
            vram_gb=3.0,
            options_schema={
                "temperature": {
                    "type": "number",
                    "description": "Sampling temperature (default 0.4). Lower = more consistent delivery, higher = more expressive but less predictable.",
                },
                "top_p": {
                    "type": "number",
                    "description": "Nucleus sampling threshold (default 0.9). Limits token selection to the top probability mass. Lower values make output more conservative.",
                },
                "repetition_penalty": {
                    "type": "number",
                    "description": "Penalises repeated tokens (default 1.05). Higher values reduce word/phrase repetition. Values above 1.2 may degrade naturalness.",
                },
                "speed": {
                    "type": "number",
                    "description": "Playback speed multiplier via post-processing (default 1.0). Also shifts pitch slightly.",
                },
                "volume_db": {
                    "type": "number",
                    "description": "Volume adjustment in dB (default 0.0). Positive = louder, negative = quieter.",
                },
                "crossfade_ms": {
                    "type": "integer",
                    "description": "Cross-fade duration in ms between chunks when text is split (default 50).",
                },
                "seed": {
                    "type": "integer",
                    "description": "Random seed for generation.",
                },
            },
        )


registry.register("veena", VeenaBackend())
