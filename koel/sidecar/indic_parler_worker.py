#!/usr/bin/env python3
"""
Indic Parler-TTS sidecar worker.

Runs as a subprocess of the Koel server in its own virtual environment
(parler-tts==0.2.2 + transformers==4.46.1), isolated from the main venv
which requires transformers==4.57.3 for qwen-tts.

Protocol: newline-delimited JSON on stdin/stdout. Stderr is forwarded to
the parent process and appears in the Koel server log.

  stdin requests:
    {"type": "synthesize",       "text": "...", "speaker": "...", "language": "...", "options": {...}}
    {"type": "synthesize_batch", "requests": [{"text": ..., "speaker": ..., "language": ..., "options": ...}, ...]}
    {"type": "shutdown"}

  stdout responses:
    {"status": "ready",  "sample_rate": 44100}           (once, on startup)
    {"status": "ok",     "audio":  "<base64 WAV>"}
    {"status": "ok",     "audios": ["<base64 WAV>", ...]}
    {"status": "error",  "message": "..."}
"""

import base64
import io
import json
import sys
import wave


# ---------------------------------------------------------------------------
# Constants (mirrors indic_parler.py)
# ---------------------------------------------------------------------------

DEFAULT_SPEAKER = "Divya"
DEFAULT_CAPTION_TEMPLATE = (
    "{speaker}'s voice is clear and expressive, "
    "with a moderate speed and pitch. "
    "The recording is of very high quality with no background noise."
)


# ---------------------------------------------------------------------------
# Audio helpers (inlined from koel.audio — no koel dependency in sidecar)
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def load_model(model_dir: str):
    import torch
    from parler_tts import ParlerTTSForConditionalGeneration
    from transformers import AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    _log(f"[indic-parler] Loading model from {model_dir} on {device}")

    model = ParlerTTSForConditionalGeneration.from_pretrained(
        model_dir, attn_implementation="eager"
    ).to(device)
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    desc_tokenizer = AutoTokenizer.from_pretrained(
        model.config.text_encoder._name_or_path
    )

    sample_rate = model.config.sampling_rate  # read before torch.compile wraps model

    if device == "cuda":
        _log("[indic-parler] Compiling model with torch.compile (mode=default)...")
        model = torch.compile(model, mode="default")
        _log("[indic-parler] Compilation done.")

    _log(f"[indic-parler] Loaded. Sample rate: {sample_rate}Hz")
    return model, tokenizer, desc_tokenizer, device, sample_rate


# ---------------------------------------------------------------------------
# Synthesis
# ---------------------------------------------------------------------------

def _build_caption(speaker, options: dict) -> str:
    if "caption" in options:
        return options["caption"]
    name = speaker or DEFAULT_SPEAKER
    return DEFAULT_CAPTION_TEMPLATE.format(speaker=name)


def _synthesize_one(model, tokenizer, desc_tokenizer, device,
                    text: str, speaker, options: dict):
    import torch

    caption = _build_caption(speaker, options)
    description_inputs = desc_tokenizer(caption, return_tensors="pt").to(device)
    prompt_inputs = tokenizer(text, return_tensors="pt").to(device)

    min_new_tokens = int(len(text) * 5)
    max_new_tokens = int(len(text) * 7.5) + 500

    with torch.no_grad():
        generation = model.generate(
            input_ids=description_inputs.input_ids,
            attention_mask=description_inputs.attention_mask,
            prompt_input_ids=prompt_inputs.input_ids,
            prompt_attention_mask=prompt_inputs.attention_mask,
            min_new_tokens=min_new_tokens,
            max_new_tokens=max_new_tokens,
            do_sample=options.get("do_sample", True),
            temperature=options.get("temperature", 1.0),
            top_p=options.get("top_p", 1.0),
            repetition_penalty=options.get("repetition_penalty", 1.0),
        )

    return generation.cpu().numpy().squeeze()


def _synthesize_batch(model, tokenizer, desc_tokenizer, device,
                      requests: list[dict]):
    import torch
    import numpy as np

    captions = [_build_caption(r.get("speaker"), r.get("options", {})) for r in requests]
    texts = [r["text"] for r in requests]

    description_inputs = desc_tokenizer(
        captions, return_tensors="pt", padding=True
    ).to(device)
    prompt_inputs = tokenizer(
        texts, return_tensors="pt", padding=True
    ).to(device)

    min_new_tokens = min(int(len(t) * 5) for t in texts)
    max_new_tokens = max(int(len(t) * 7.5) + 500 for t in texts)

    batch_options = requests[0].get("options", {})

    with torch.no_grad():
        outputs = model.generate(
            input_ids=description_inputs.input_ids,
            attention_mask=description_inputs.attention_mask,
            prompt_input_ids=prompt_inputs.input_ids,
            prompt_attention_mask=prompt_inputs.attention_mask,
            min_new_tokens=min_new_tokens,
            max_new_tokens=max_new_tokens,
            do_sample=batch_options.get("do_sample", True),
            temperature=batch_options.get("temperature", 1.0),
            top_p=batch_options.get("top_p", 1.0),
            repetition_penalty=batch_options.get("repetition_penalty", 1.0),
            return_dict_in_generate=True,
        )

    audio_values = outputs.sequences
    audios_length = outputs["audios_length"]

    arrays = []
    for i, req in enumerate(requests):
        audio_np = audio_values[i, :audios_length[i]].cpu().numpy()
        if i > 0:
            # 75ms onset silence for crossfade
            onset = np.zeros(int(44100 * 0.075), dtype=np.float32)
            audio_np = np.concatenate([onset, audio_np])
        arrays.append(audio_np)

    return arrays


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

def _log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def _respond(obj: dict) -> None:
    print(json.dumps(obj), flush=True)


def main():
    if len(sys.argv) < 2:
        _log("Usage: indic_parler_worker.py <model_dir>")
        sys.exit(1)

    model_dir = sys.argv[1]
    model, tokenizer, desc_tokenizer, device, sample_rate = load_model(model_dir)

    _respond({"status": "ready", "sample_rate": sample_rate})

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
            try:
                arr = _synthesize_one(
                    model, tokenizer, desc_tokenizer, device,
                    req["text"], req.get("speaker"), req.get("options", {}),
                )
                wav = _numpy_to_wav(arr, sample_rate)
                _respond({"status": "ok", "audio": base64.b64encode(wav).decode()})
            except Exception as e:
                _respond({"status": "error", "message": str(e)})

        elif req_type == "synthesize_batch":
            try:
                arrays = _synthesize_batch(
                    model, tokenizer, desc_tokenizer, device,
                    req["requests"],
                )
                audios = [base64.b64encode(_numpy_to_wav(a, sample_rate)).decode()
                          for a in arrays]
                _respond({"status": "ok", "audios": audios})
            except Exception as e:
                _respond({"status": "error", "message": str(e)})

        else:
            _respond({"status": "error", "message": f"Unknown request type: {req_type!r}"})


if __name__ == "__main__":
    main()
