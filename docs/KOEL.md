# Koel — Feature Document

## Overview

Koel is a local text-to-speech (TTS) server application that runs on consumer-grade GPU hardware and serves multiple TTS models through a unified API. Named after the Indian songbird known for its expressive voice, Koel is designed to be simple to deploy, easy to operate, and provide high-quality speech synthesis for home and small-team use.

---

## Target Users

- Home users and small teams running a local GPU server
- Developers building voice-enabled applications
- Content creators producing audio from pre-written scripts

---

## Core Features

### Multi-Model Support
- Serve multiple TTS models simultaneously or on-demand
- Initial supported models:
  - **[Indic Parler-TTS](https://huggingface.co/ai4bharat/indic-parler-tts)** (ai4bharat) — 21 Indian languages, emotion/style control via captions
  - **[Veena](https://huggingface.co/maya-research/Veena)** (maya-research) — English and Hindi, Indian-accented English, code-mixed support
  - **[Qwen3-TTS](https://huggingface.co/collections/Qwen/qwen3-tts)** — multilingual, Western-accented voices, Alibaba
  - **[Chatterbox](https://github.com/resemble-ai/chatterbox)** (Resemble AI) — English and multilingual, zero-shot voice cloning, paralinguistic tags
- Models can be switched or selected per request without restarting the server

### Unified REST API
- Single API endpoint for speech synthesis regardless of the underlying model
- Request parameters:
  - Input text
  - Model selection
  - Voice / speaker selection
  - Language selection (where applicable)
- Response: audio file (WAV or MP3)
- Designed to feel familiar — inspired by the simplicity of the Ollama API

### Voice & Style Control
- Where the underlying model supports it, expose:
  - Speaker/voice selection by name or ID
  - Style or emotion hints (e.g., for Indic Parler-TTS caption-based control)
  - Speaking rate / pace

---

## Deployment Features

### Easy Installation
- Single setup script for Ubuntu Linux
- Automatic dependency installation (Python, CUDA, model weights)
- No manual environment configuration required

### systemd Integration
- Runs as a managed systemd service
- Starts automatically on system boot
- Configurable auto-restart on crash
- Logs accessible via `journalctl`
- Standard controls: `systemctl start|stop|restart|status koel`

### GPU Support
- CUDA-accelerated inference on NVIDIA GPUs
- Targets RTX 3090 (24GB VRAM) as primary hardware

### CLI
- Command-line interface for:
  - Starting and stopping the server
  - Listing available models and voices
  - Synthesizing speech directly from the terminal
  - Checking server status

---

## Text Input Preparation

Each model has a different mechanism for controlling speech style, emotion, and delivery. The Koel API accommodates these differences through a common `text` field plus a model-specific `options` passthrough. This section documents how input should be prepared for each model.

### Indic Parler-TTS

Text is passed as-is. Style and emotion are controlled via a separate **caption** — a natural language description of how the speech should sound. The model reads both the text and the caption together to produce styled output.

```json
{
  "text": "मुझे बहुत खुशी है कि आप यहाँ हैं।",
  "options": {
    "caption": "A female speaker delivers the text in a warm, conversational tone at a moderate pace."
  }
}
```

The caption can describe speaker gender, emotion, pace, pitch, and recording quality. The model auto-detects language from the text — no language field is required.

> To be expanded: full list of supported caption attributes and example captions per emotion/style.

---

### Veena

Plain text input. Speaker is selected via the `speaker` field (kavya, agastya, maitri, vinaya). Emotion and style control is planned future work — not available in the current release.

> **Known limitation:** Speaker conditioning is unreliable in the base model. `maitri` produces a consistent female voice. `kavya`, `agastya`, and `vinaya` may produce varying voices across requests. This is an unresolved upstream model issue.

```json
{
  "model": "veena",
  "speaker": "maitri",
  "text": "Good morning. This is Financial Pulse, your daily briefing."
}
```

---

### Qwen3-TTS

Style and emotion are controlled via a natural language **instruction** passed alongside the text. The instruction describes how the speech should be delivered but is not itself spoken.

```json
{
  "text": "Welcome to the show! We have an incredible lineup for you tonight.",
  "options": {
    "instruction": "Speak in an excited, energetic tone like a live event announcer."
  }
}
```

Qwen3-TTS does not currently support inline emotion tags within the text itself.

> To be expanded: instruction prompt guidelines, voice cloning options, and supported languages.

---

### Chatterbox Turbo / Chatterbox / Chatterbox Multilingual

Three variants available: `chatterbox-turbo` (350M, English, 1-step inference), `chatterbox` (500M, English), and `chatterbox-multilingual` (500M, 23+ languages).

**Default voice:** All variants ship with a bundled default voice (`conds.pt`). No reference audio is required to get started.

**Voice cloning:** Pass a ~10 second audio clip as `options.audio_prompt` (base64-encoded WAV or MP3). The reference clip's language should match the synthesis language — mismatches cause accent artefacts.

```json
{
  "model": "chatterbox-turbo",
  "text": "Good morning. Today's briefing covers three key developments.",
  "options": {
    "audio_prompt": "<base64-encoded WAV or MP3>",
    "exaggeration": 0.5,
    "cfg_weight": 0.5
  }
}
```

**Paralinguistic tags** (Turbo only): Embed spoken sound effects directly in text using bracket tags. These are spoken, not described — they produce the actual sound.

```json
{
  "model": "chatterbox-turbo",
  "text": "I just saw the Q3 numbers. [laugh] Someone's getting a bonus. [chuckle] Maybe even me."
}
```

Supported tags: `[laugh]`, `[chuckle]`, `[cough]`, `[clear throat]`, `[sigh]`, `[shush]`, `[groan]`, `[sniff]`, `[gasp]`

**Options:**

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `audio_prompt` | string | — | Base64-encoded audio reference clip (WAV or MP3, ~10s) |
| `exaggeration` | number | 0.0 (Turbo), 0.5 (others) | Expressiveness. Higher = more dramatic delivery |
| `cfg_weight` | number | 0.0 (Turbo), 0.5 (others) | Voice adherence. Higher = closer match to reference clip |
| `speed` | number | 1.0 | Playback speed via post-processing |

> **Note:** `chatterbox-multilingual` requires the `language` field (ISO code, e.g. `"en"`, `"hi"`, `"fr"`). The 23 supported languages are: en, zh, ja, ko, fr, de, es, ar, pt, it, ru, nl, pl, tr, id, vi, th, hi, cs, hu, el, fi, uk.

> **Implementation note:** Chatterbox runs in an isolated sidecar venv (chatterbox-tts + transformers==5.2.0) to avoid a version conflict with the main venv's transformers==4.57.3. Set `KOEL_CHATTERBOX_PYTHON` to point to the sidecar venv's Python binary.

---

## Audio Quality Requirements

| Requirement | Description |
|-------------|-------------|
| Natural pauses | Appropriate phrasing and breath pauses |
| Expressiveness | Voice modulation suitable for spoken content |
| Speaker clarity | Distinct, consistent voices across a multi-speaker script |
| Audio format | WAV (lossless) and MP3 output |

---

## Non-Functional Requirements

| Property | Requirement |
|----------|-------------|
| Latency | Response begins streaming or is returned within a reasonable time for the script length |
| Reliability | Service recovers automatically from crashes |
| Isolation | Runs under a dedicated system user, not root |
| Portability | Deployable on any Ubuntu system with a CUDA-capable NVIDIA GPU |
| Extensibility | Adding a new TTS model should not require changes to the API layer |

---

## Candidate Models for Future Addition

Researched March 2026. All are open-source and available on HuggingFace.

### Qwen3-TTS VoiceDesign — `Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign`

**Priority: Medium.** Natural complement to the CustomVoice model we already ship.

- Same 10-language support as the CustomVoice variant (Chinese, English, Japanese, Korean, German, French, Russian, Portuguese, Spanish, Italian)
- Voice character is fully described in natural language via an `instruct` field — no preset speakers; the model creates a voice on the fly matching the description
- `instruct` controls emotion, tone, timbre, pitch, and speaking style in a single text description, e.g. `"Speak in an incredulous tone, but with a hint of panic beginning to creep into your voice."`
- Uses `generate_voice_design()` instead of `generate_custom_voice()` — separate method, same `qwen-tts` package
- No fixed speakers means no speaker consistency across requests — each call synthesizes a new voice matching the description
- Architecture: same 1.7B model family as CustomVoice, same VRAM footprint (~3.5 GB in bfloat16)
- HuggingFace: https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign

> **Difference from CustomVoice (the model Koel currently ships):** CustomVoice has 9 fixed, pre-baked speaker identities (Ryan, Aiden, Vivian, etc.) trained into the model weights — you pick one by name and optionally nudge its delivery with `instruct`. VoiceDesign has no preset speakers at all; the `instruct` field describes the voice itself (pitch, timbre, accent, personality) and the model synthesizes a novel voice matching that description on the fly. CustomVoice gives you consistent, named voices. VoiceDesign gives you unlimited voice variety at the cost of cross-call consistency.

---

### svara-TTS — `kenpath/svara-tts-v1`

**Priority: High.** Most compelling near-term addition.

- 19 Indic languages: Hindi, Bengali, Marathi, Telugu, Kannada, Bhojpuri, Magahi, Chhattisgarhi, Maithili, Assamese, Bodo, Dogri, Gujarati, Malayalam, Punjabi, Tamil, Nepali, Sanskrit, Indian English
- Prosody control via inline XML-style emotion tags in text: `<happy>`, `<sad>`, `<anger>`, `<fear>`
- Also supports speaking rate variation
- Architecture: 3B Llama backbone + SNAC codec (same family as Veena) — integration path is familiar
- GGUF quantizations available: Q4_K_M ~2.09 GB, Q8_0 ~3.52 GB
- Trained on 2,000+ hours (SYSPIN, Rasa, IndicTTS, SPICOR datasets)
- Limitation: 4 emotion tags only; one speaker per language-gender pair in v1 (no voice cloning)
- HuggingFace: https://huggingface.co/kenpath/svara-tts-v1

### IndicF5 — `ai4bharat/IndicF5`

**Priority: Medium.** Best voice quality; adds voice cloning capability.

- 11 Indic languages: Assamese, Bengali, Gujarati, Hindi, Kannada, Malayalam, Marathi, Odia, Punjabi, Tamil, Telugu
- Prosody control via zero-shot voice cloning — pass a reference audio clip and its transcript; the model matches that speaker's prosody, rate, and voice for new text
- Architecture: F5-TTS (flow-matching diffusion), ~350M parameters (estimated)
- Trained on 1,417 hours (Rasa, IndicTTS, LIMMITS, IndicVoices-R)
- Limitation: no text-based emotion or style prompts — expressiveness is entirely reference-audio-driven; requires a good reference clip
- HuggingFace: https://huggingface.co/ai4bharat/IndicF5

### VITS-Rasa — `ai4bharat/vits_rasa_13`

**Priority: Low.** Most explicit emotion API but older architecture.

- 13 Indic languages
- Prosody control via explicit `emotion_id` parameter: 6 Ekman emotions (happy, sad, angry, fear, disgust, surprise) and `speaker_id`
- Architecture: VITS fine-tuned on the Rasa expressive speech dataset (~500 hours, 20 speakers, 13 languages)
- Model size: ~80–150M parameters (estimated)
- Limitation: older VITS architecture — less natural-sounding than LLM or flow-matching models; fixed emotion categories with no intensity control; no voice cloning
- HuggingFace: https://huggingface.co/ai4bharat/vits_rasa_13

---

### Fish Speech S2 — `fishaudio/fish-speech-1.5`

**Priority: Medium.** Best-in-class zero-shot voice cloning; heaviest VRAM requirement.

- Multilingual: English, Chinese, Japanese, Korean, French, German, Arabic, Spanish, and more
- Zero-shot voice cloning from 10–30 seconds of reference audio — no fine-tuning required; captures timbre and speaking style
- Architecture: Dual-AR (4B slow + 400M fast), ModifiedDAC codec at ~21 Hz — 4.4B parameters total
- VRAM: ~17 GB during inference; 24 GB recommended — fills the RTX 3090; cannot coexist with other loaded models
- RTF: ~0.195 on H200; expect 0.3–0.5 on RTX 3090
- Limitation: VRAM footprint leaves no headroom on a 24 GB card; memory usage increased significantly in v1.5.1 vs v1.5.0
- HuggingFace: https://huggingface.co/fishaudio/fish-speech-1.5

**Multi-turn generation**

Fish Audio's cloud API exposes a multi-turn generation feature (https://speech.fish.audio/#multi-turn-generation) that preserves prosody, rhythm, and speaking style across successive synthesis calls — not just voice identity, which a static reference already covers. This is buildable with the open-source model: the `fish-speech-1.5` inference API supports passing multiple reference segments (audio + text pairs) at call time. Multi-turn is implemented by passing the previous turn's generated audio and transcript as an additional reference alongside the original voice reference.

Koel implementation approach:
- **Session store** (`koel/api/sessions.py`) — keyed by `session_id`, holds `list[tuple[wav_bytes, text]]` per session with a TTL (e.g. 1 hour); mirrors the existing `jobs.py` pattern
- **API** — optional `session_id` field on `/synthesize` and `/jobs`; absent = stateless single-turn, present = previous turns fetched and passed to the backend
- **Backend** — Fish Speech `synthesize()` accepts `prev_turns` via the `options` dict and includes them in the `references` list for inference
- **Context pruning** — cap accumulated context to ~30 seconds of audio to keep VRAM usage bounded

The session infrastructure would be reusable for other models, but Fish Speech is the primary beneficiary given how it uses multi-reference context to improve output consistency.

---

### F5-TTS / E2-TTS — `SWivid/F5-TTS`

**Priority: Medium.** Very fast, lightweight, zero-shot voice cloning; good English quality.

- English-first; community fine-tunes exist for other languages
- Zero-shot voice cloning from a short reference clip — no speaker embeddings or transcripts required (E2-TTS variant)
- Architecture: F5-TTS uses flow-matching Diffusion Transformer (~155M params); E2-TTS uses 335M param transformer with U-Net skip connections and BigVGAN vocoder
- VRAM: 6–8 GB for inference — very comfortable on RTX 3090; leaves room for other loaded models
- RTF: ~0.04–0.15 — among the fastest diffusion-based TTS models
- Limitation: inference speed bottlenecked by ODE solver (32 NFE for E2-TTS); English-centric base model
- HuggingFace: https://huggingface.co/SWivid/F5-TTS

---

### GPT-SoVITS v2 / v3 — `RVC-Boss/GPT-SoVITS`

**Priority: Medium.** Best for voice cloning from minimal data; strong community support.

- Multilingual with community language packs; primary focus Chinese and English
- Zero-shot TTS from 5-second reference; few-shot fine-tuning from 1–30 minutes of audio
- v2: tolerant of average-quality training data; v3/v4: higher timbre similarity and emotional expressiveness but requires cleaner training audio
- Architecture: GPT model for semantic/prosody + SoVITS (improved VITS) for acoustic features; ~4.5 GB on disk
- VRAM: 6 GB minimum, 12 GB recommended for training; inference well within RTX 3090 headroom
- RTF: ~0.014–0.028 on RTX 4090 (expect ~0.03–0.06 on RTX 3090) — very fast
- Limitation: GPT and SoVITS training stages cannot run simultaneously on a single GPU; reference audio must be 3–10 seconds for inference
- GitHub: https://github.com/RVC-Boss/GPT-SoVITS

---

