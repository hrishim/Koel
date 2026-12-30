# Koel

<p align="center">
  <img src="assets/koel.png" alt="Koel mascot" width="300"/>
</p>

Koel is a local text-to-speech server that runs on consumer GPU hardware. It serves multiple TTS models through a single unified REST API — switch models per request, control voice and style, and get back WAV or MP3 audio. Designed for home servers and small teams who want high-quality speech synthesis without sending data to the cloud.

---

## Table of Contents

- [Quick Start](#quick-start)
- [Installation](#installation)
  - [Docker (recommended)](#docker-recommended)
  - [From Source](#from-source)
  - [Network Access and Port](#network-access-and-port)
  - [Test Hardware](#test-hardware)
- [Models](#models)
  - [Indic Parler-TTS](#indic-parler-tts)
  - [Veena](#veena)
  - [Qwen3-TTS](#qwen3-tts)
  - [Chatterbox Turbo](#chatterbox-turbo)
  - [Chatterbox](#chatterbox)
  - [Chatterbox Multilingual](#chatterbox-multilingual)
  - [F5-TTS](#f5-tts)
  - [F5-TTS Indic-EN](#f5-tts-indic-en)
  - [Drama 3](#drama-3)
- [API Reference](#api-reference)
  - [Endpoints](#endpoints)
  - [GET /models](#get-models)
  - [GET /models/{name}/info](#get-modelsnameinfo)
  - [POST /models/{name}/load](#post-modelsnameload)
  - [POST /models/{name}/unload](#post-modelsnameunload)
  - [POST /synthesize](#post-synthesize)
  - [POST /synthesize/stream](#post-synthesizestream)
  - [POST /jobs (async)](#post-jobs-async)
  - [Model-specific options](#model-specific-options)
  - [CLI](#cli)
- [Known Limitations](#known-limitations)

---

## Quick Start

Choose one path and follow it start to finish. Docker is recommended for most users.

### Docker (recommended)

**Prerequisites:** Docker with [nvidia-container-toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html), NVIDIA GPU with CUDA 12.x, Python 3.x with pip.

```bash
# 1. Clone the repository
git clone https://github.com/hrishim/koel.git
cd koel

# 2. Install the Koel CLI
pip install -e "."

# 3. Download model weights (~25 GB total, stored at ~/.koel/models)
koel pull indic-parler
koel pull veena
koel pull qwen3-tts
koel pull chatterbox-turbo
koel pull f5-tts

# 4. Start the server
docker compose -f docker/docker-compose.yml up -d

# 5. Verify
curl http://localhost:8880/health
# {"status":"ok"}

# 6. Synthesize with a named voice
curl -s -X POST http://localhost:8880/synthesize \
  -H "Content-Type: application/json" \
  -d '{"model": "indic-parler", "speaker": "Thoma", "text": "Hello, this is Koel."}' \
  --output hello.wav

# 7. Synthesize with voice cloning (Chatterbox Turbo)
curl -s -X POST http://localhost:8880/synthesize \
  -H "Content-Type: application/json" \
  -d "{\"model\": \"chatterbox-turbo\", \"text\": \"Good morning. Today we are tracking a dynamic start to the day.\"}" \
  --output chatterbox.wav

# 8. Stream a long script
curl -s -X POST http://localhost:8880/synthesize/stream \
  -H "Content-Type: application/json" \
  -d "{\"model\":\"indic-parler\",\"speaker\":\"Thoma\",\"text\":$(cat test_samples/script_long.txt | python3 -c 'import json,sys; print(json.dumps(sys.stdin.read()))'),\"options\":{\"caption\":\"Thoma's voice is authoritative and clear, with a measured pace and the gravitas of a seasoned news anchor. Studio quality recording.\"}}" \
  --output podcast.mp3 && ffplay -nodisp -autoexit podcast.mp3
```

---

### From Source (no Docker)

**Prerequisites:** Python 3.12, NVIDIA GPU with CUDA 12.x, `sox` and `ffmpeg` (`sudo apt install sox ffmpeg`).

```bash
# 1. Clone the repository
git clone https://github.com/hrishim/koel.git
cd koel

# 2. Create and activate a virtual environment
python3.12 -m venv .venv
source .venv/bin/activate

# 3. Install Koel and all dependencies
pip install -e ".[all]"

# 4. Remove torchcodec — f5-tts pulls it in from PyPI but it is incompatible
#    with the system FFmpeg. Koel's F5-TTS backend does not need it.
pip uninstall torchcodec -y

# 6. Set up sidecar venvs for models with conflicting dependencies
bash scripts/setup_parler_venv.sh
bash scripts/setup_chatterbox_venv.sh
export KOEL_CHATTERBOX_PYTHON=~/.koel/chatterbox_venv/bin/python

# 7. Download model weights (~25 GB, stored at ~/.koel/models)
koel pull indic-parler
koel pull veena
koel pull qwen3-tts
koel pull chatterbox-turbo
koel pull f5-tts

# 8. Start the server
KOEL_CHATTERBOX_PYTHON=~/.koel/chatterbox_venv/bin/python \
  uvicorn koel.api.main:app --host 0.0.0.0 --port 8880

# 9. Verify
curl http://localhost:8880/health
# {"status":"ok"}
```

[Back to Table of Contents](#table-of-contents)

---

## Installation

### Docker (recommended)

**Prerequisites**

- Docker with the [nvidia-container-toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html) installed
- An NVIDIA GPU with CUDA 12.x

**Steps**

```bash
# Clone the repository
git clone https://github.com/YOUR_USERNAME/koel.git
cd koel

# Install the CLI into your local Python environment
pip install -e "."

# Download model weights
koel pull indic-parler
koel pull veena
koel pull qwen3-tts
koel pull chatterbox-turbo
koel pull f5-tts

# Start the server
docker compose -f docker/docker-compose.yml up -d

# Verify
curl http://localhost:8880/health
# {"status":"ok"}
```

By default, model weights are read from `~/.koel/models`. To use a different location:

```bash
KOEL_MODELS_DIR=/path/to/models docker compose -f docker/docker-compose.yml up -d
```

---

### From Source

For contributors or users who want to modify Koel.

**Prerequisites**

- Python 3.12
- NVIDIA GPU with CUDA 12.x drivers
- `sox` and `ffmpeg` installed (`sudo apt install sox ffmpeg`)

**Steps**

```bash
git clone https://github.com/YOUR_USERNAME/koel.git
cd koel

python3.12 -m venv .venv
source .venv/bin/activate

pip install -e ".[all]"

# Set up sidecar venvs for models with conflicting dependencies.
# indic-parler requires transformers==4.46.1; chatterbox-tts requires
# transformers==5.2.0. Both conflict with the main venv's transformers==4.57.3.
# Each runs in an isolated subprocess with its own venv.
bash scripts/setup_parler_venv.sh
bash scripts/setup_chatterbox_venv.sh

koel pull indic-parler
koel pull veena
koel pull qwen3-tts
koel pull chatterbox-turbo

# Start the server (KOEL_CHATTERBOX_PYTHON tells Koel where the chatterbox venv is)
KOEL_CHATTERBOX_PYTHON=~/.koel/chatterbox_venv/bin/python \
  uvicorn koel.api.main:app --host 0.0.0.0 --port 8880
```

To run as a systemd service (handles sidecar venvs and env vars automatically):

```bash
sudo bash scripts/setup.sh

# The setup script downloads all models. To add weights later:
KOEL_MODELS_DIR=/opt/koel/models koel pull chatterbox-turbo

sudo systemctl start koel

# Verify
curl http://localhost:8880/health
# {"status":"ok"}
```

**Environment variables**

| Variable | Default | Description |
|---|---|---|
| `KOEL_MODELS_DIR` | `~/.koel/models` | Directory where model weights are stored |
| `KOEL_PARLER_PYTHON` | `~/.koel/parler_venv/bin/python` | Python binary for the indic-parler sidecar venv |
| `KOEL_CHATTERBOX_PYTHON` | `~/.koel/chatterbox_venv/bin/python` | Python binary for the chatterbox sidecar venv |
| `KOEL_AUDIOCPP_DIR` | `~/.koel/audiocpp` | Directory of the prebuilt audio.cpp server used by `drama3` |
| `KOEL_PRELOAD_MODELS` | `""` | Comma-separated model names to load at startup |
| `KOEL_MODEL_IDLE_TIMEOUT_S` | `300` | Seconds of inactivity before a model is auto-unloaded (`0` = disabled) |
| `KOEL_PORT` | `8880` | Server port |

---

### Network Access and Port

Koel binds to `0.0.0.0` by default, meaning it is reachable from any machine on your local network — no extra configuration needed. The default port is `8880`.

To change the port, set `KOEL_PORT` before starting:

```bash
# systemd: add to /etc/koel.env
KOEL_PORT=9000

# Docker
KOEL_PORT=9000 docker compose -f docker/docker-compose.yml up -d

# Direct uvicorn
KOEL_PORT=9000 uvicorn koel.api.main:app --host 0.0.0.0 --port 9000
```

If Ubuntu's firewall (`ufw`) is active, open the port explicitly:

```bash
sudo ufw allow 8880/tcp
```

There is no authentication on the API. Anyone who can reach the port can use the service. For exposure beyond your local network, place Koel behind a reverse proxy (nginx, Caddy) and add authentication at that layer.

---

### Test Hardware

| Component | Version |
|---|---|
| OS | Ubuntu 22.04 |
| GPU | NVIDIA RTX 3090 (24 GB VRAM) |
| CUDA | 12.x |
| Python | 3.12 |

[Back to Table of Contents](#table-of-contents)

---

## Models

### Indic Parler-TTS

Multilingual TTS covering 21 Indic languages and English. Voice and style are controlled via a natural-language **caption** describing how the speech should sound. 69 speakers across all languages.

[HuggingFace model page](https://huggingface.co/ai4bharat/indic-parler-tts)

**Supported languages:** Assamese, Bengali, Bodo, Chhattisgarhi, Dogri, English, Gujarati, Hindi, Kannada, Konkani, Maithili, Malayalam, Manipuri, Marathi, Nepali, Odia, Punjabi, Sanskrit, Santali, Sindhi, Tamil, Telugu, Urdu

**Speakers**

| Language | Speakers |
|---|---|
| English | Thoma, Mary, Swapna, Dinesh, Meera, Jatin, Aakash, Sneha, Kabir, Tisha, Chingkhei, Thoiba, Priya, Tarun, Gauri, Nisha, Raghav, Kavya, Ravi, Vikas, Riya |
| Hindi | Rohit, Divya, Aman, Rani |
| Tamil | Kavitha, Jaya |
| Sanskrit | Aryan |

For speakers in other languages (Assamese, Bengali, Bodo, Gujarati, Kannada, Malayalam, Manipuri, Marathi, Nepali, Odia, Punjabi, Telugu, and more) see the [HuggingFace model page](https://huggingface.co/ai4bharat/indic-parler-tts).

**Writing captions**

The caption is a natural-language description of the desired voice and recording. The speaker name must appear in it.

```json
{
  "model": "indic-parler",
  "speaker": "Thoma",
  "text": "Markets opened higher this morning driven by gains in steel stocks."
}
```

To override style entirely, pass a `caption` in `options` — the `speaker` field is then ignored:

```json
{
  "model": "indic-parler",
  "text": "Markets opened higher this morning.",
  "options": {
    "caption": "Thoma's voice is authoritative and clear, with a measured pace and the gravitas of a seasoned news anchor. Studio quality recording."
  }
}
```

Caption attributes that affect output: speaker name, pitch (`high-pitched`, `low-pitched`, `moderate pitch`), pace (`slow`, `fast`, `normal speed`), expressivity (`expressive`, `monotone`), recording quality (`very clear audio`, `high-quality recording`).

**Storytelling voice**

Words like `warm`, `expressive`, `unhurried`, `rich`, `soothing`, and `narrative` shift the model away from its default news-anchor delivery toward a storytelling register. Example:

```
"Thoma speaks with a warm, unhurried tone, drawing the listener in like a seasoned storyteller around a fire. High quality recording."
```

> **Note:** Storytelling captions have not been systematically tested. Results will vary by text and speaker. Experiment with caption wording to find what works best for your content.

**Long-form synthesis (scripts, stories)**

```bash
python scripts/test_indic_parler_long.py test_samples/short_story.txt --speaker Thoma --caption "Thoma speaks with a warm, unhurried tone, drawing the listener in like a seasoned storyteller around a fire. High quality recording." --output out.mp3
```

**Text length**

Texts up to 1400 characters are accepted. Koel automatically splits them into chunks of up to 350 characters, processes all chunks in one batched GPU call, and joins the audio with a crossfade. Texts over 1400 characters are rejected with HTTP 400. For texts of arbitrary length use the `/synthesize/stream` endpoint.

---

### Veena

A 3B-parameter Llama-based TTS model for English, Hindi, and Hinglish (code-mixed Hindi-English). Four named speakers. Loaded with 4-bit quantization (~3 GB VRAM).

[HuggingFace model page](https://huggingface.co/maya-research/Veena)

**Speakers:** `kavya`, `agastya`, `maitri`, `vinaya`

**Example**

```json
{
  "model": "veena",
  "speaker": "maitri",
  "text": "Good morning. This is your daily financial briefing."
}
```

**Text length**

The model's generation window is approximately 8.5 seconds (~120 characters). Koel automatically splits longer texts into 120-character chunks and joins the audio with a crossfade, so you can pass paragraphs without manual splitting. Texts up to 1800 characters are accepted. Texts over 1800 characters are rejected with HTTP 400. For texts of arbitrary length use the [async job API](#post-jobs-async).

**Long-form synthesis (scripts, stories)**

```bash
python scripts/test_veena_long.py test_samples/short_story.txt --speaker maitri --output out.mp3
```

---

### Qwen3-TTS

A 1.7B-parameter multilingual TTS model with 9 built-in speakers. Produces clear, natural Western-accented speech. Loaded in bfloat16 with flash_attention_2 (~3.5 GB VRAM).

[HuggingFace model page](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice)

**Supported languages:** English, Chinese, Japanese, Korean, German, French, Russian, Portuguese, Spanish, Italian. Pass as ISO code (`en`, `zh`, `ja`, `ko`, `de`, `fr`, `ru`, `pt`, `es`, `it`) or omit for automatic detection.

**Speakers**

| Language | Speakers |
|---|---|
| English | Ryan, Aiden |
| Chinese | Vivian, Serena, Uncle_Fu, Dylan, Eric |
| Japanese | Ono_Anna |
| Korean | Sohee |

**Example**

```json
{
  "model": "qwen3-tts",
  "speaker": "Ryan",
  "language": "en",
  "text": "Good morning. Markets opened higher today driven by strong gains in the technology sector."
}
```

**Long-form synthesis**

Use the async job API for scripts longer than 750 characters. See [POST /jobs (async)](#post-jobs-async) for the full workflow, or use the helper script:

```bash
python scripts/test_qwen_long.py myscript.txt
python scripts/test_qwen_long.py myscript.txt --speaker Aiden --instruct "Very calm and soothing."
```

---

### Chatterbox Turbo

A 350M-parameter English TTS model with zero-shot voice cloning and native paralinguistic tags. Ships with a built-in default voice — no reference audio required to get started. 1-step inference for low latency (~4 GB VRAM).

[GitHub](https://github.com/resemble-ai/chatterbox) | [HuggingFace](https://huggingface.co/ResembleAI/chatterbox-turbo)

**Default voice**

```json
{
  "model": "chatterbox-turbo",
  "text": "Good morning and welcome to Financial Pulse."
}
```

**Voice cloning**

Pass a ~10 second reference clip as `options.audio_prompt` (base64-encoded WAV or MP3). The model extracts voice characteristics from the clip and applies them to the synthesis. No transcript of the reference clip is required.

```python
import base64, httpx

with open("my_voice_ref.wav", "rb") as f:
    audio_b64 = base64.b64encode(f.read()).decode()

r = httpx.post("http://localhost:8880/synthesize", json={
    "model": "chatterbox-turbo",
    "text": "Good morning. Markets opened higher today.",
    "options": {"audio_prompt": audio_b64}
})
with open("output.wav", "wb") as f:
    f.write(r.content)
```

> **Note:** Reference clip language should match the synthesis language. Mismatches cause accent artefacts from the reference language bleeding into the output.

**Paralinguistic tags**

Embed spoken sound effects directly in the text. These produce the actual sound, not a description of it.

```json
{
  "model": "chatterbox-turbo",
  "text": "Today's numbers are remarkable. [chuckle] I don't know where to begin. [laugh] Someone's getting a bonus."
}
```

Supported tags: `[laugh]`, `[chuckle]`, `[cough]`, `[clear throat]`, `[sigh]`, `[shush]`, `[groan]`, `[sniff]`, `[gasp]`

**Text length**

Texts up to 2000 characters are accepted. Koel automatically splits them into chunks of up to 500 characters and joins the audio with a crossfade. Each chunk uses the same voice reference, so cloned voice consistency is maintained across chunks. Texts over 2000 characters are rejected with HTTP 400. For longer texts use the [async job API](#post-jobs-async) or the helper script:

```bash
python scripts/test_chatterbox_long.py myscript.txt
python scripts/test_chatterbox_long.py myscript.txt --audio-prompt my_voice.wav
```

---

### Chatterbox

A 500M-parameter English TTS model with zero-shot voice cloning. Same interface as Chatterbox Turbo but with finer-grained expressiveness control (`exaggeration` and `cfg_weight` default to 0.5 rather than 0.0) and multi-step inference (~5 GB VRAM). Does not support paralinguistic tags.

[HuggingFace](https://huggingface.co/ResembleAI/chatterbox)

```json
{
  "model": "chatterbox",
  "text": "Good morning. Today we are tracking a dynamic start across Indian equities.",
  "options": {
    "exaggeration": 0.6,
    "cfg_weight": 0.5
  }
}
```

**Text length**

Texts up to 2000 characters are accepted. Koel automatically splits them into chunks of up to 500 characters and joins the audio with a crossfade. Each chunk uses the same voice reference, so cloned voice consistency is maintained across chunks. Texts over 2000 characters are rejected with HTTP 400. For longer texts use the [async job API](#post-jobs-async) or the helper script:

```bash
python scripts/test_chatterbox_long.py myscript.txt --model chatterbox
python scripts/test_chatterbox_long.py myscript.txt --model chatterbox --audio-prompt my_voice.wav
```

---

### Chatterbox Multilingual

A 500M-parameter multilingual TTS model with zero-shot voice cloning. Same voice cloning interface as the other Chatterbox variants. Requires a `language` field (~5 GB VRAM).

[HuggingFace](https://huggingface.co/ResembleAI/chatterbox)

**Supported languages (23):** `en`, `zh`, `ja`, `ko`, `fr`, `de`, `es`, `ar`, `pt`, `it`, `ru`, `nl`, `pl`, `tr`, `id`, `vi`, `th`, `hi`, `cs`, `hu`, `el`, `fi`, `uk`

```json
{
  "model": "chatterbox-multilingual",
  "language": "hi",
  "text": "नमस्ते। आज के बाजार में तेजी देखी जा रही है।"
}
```

**Text length**

Texts up to 2000 characters are accepted. Koel automatically splits them into chunks of up to 500 characters and joins the audio with a crossfade. Each chunk uses the same voice reference, so cloned voice consistency is maintained across chunks. Texts over 2000 characters are rejected with HTTP 400. For longer texts use the [async job API](#post-jobs-async) or the helper script:

```bash
python scripts/test_chatterbox_long.py myscript.txt --model chatterbox-multilingual --language en
python scripts/test_chatterbox_long.py myscript.txt --model chatterbox-multilingual --language hi --audio-prompt my_voice.wav
```

---

### F5-TTS

A flow-matching Diffusion Transformer TTS model with zero-shot voice cloning. Produces natural English and Chinese speech from a short reference audio clip. **No named speakers** — a reference clip is always required (~3.5 GB VRAM).

[GitHub](https://github.com/SWivid/F5-TTS) | [HuggingFace](https://huggingface.co/SWivid/F5-TTS)

**Supported languages:** English (`en`), Chinese (`zh`). Community fine-tunes cover additional languages but are not bundled.

**Voice cloning**

Pass a 3–12 second reference clip as `options.audio_prompt` (base64-encoded WAV or MP3). The model clones the voice from the clip and applies it to the synthesis text.

```python
import base64, httpx

with open("my_voice_ref.wav", "rb") as f:
    audio_b64 = base64.b64encode(f.read()).decode()

r = httpx.post("http://localhost:8880/synthesize", json={
    "model": "f5-tts",
    "text": "Good morning. Today we are tracking a dynamic start to the day.",
    "options": {
        "audio_prompt": audio_b64,
        "ref_text": "This is a short sentence spoken by the reference voice."
    }
})
with open("output.wav", "wb") as f:
    f.write(r.content)
```

If `ref_text` is omitted, F5-TTS auto-transcribes the reference clip using Whisper. This adds a few seconds on the first call but is cached for subsequent calls with the same clip.

**Multi-style synthesis**

Pass multiple named reference clips via `options.voices` and tag segments in the text with `[voice_name]` markers. Each segment is synthesised with its assigned reference voice and the results are joined in order. Useful for giving different parts of a script a different emotional register or energy level.

```python
import base64, httpx

def b64(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()

r = httpx.post("http://localhost:8880/synthesize", json={
    "model": "f5-tts",
    "text": "[excited] Welcome to the show! Great to have you here. [calm] Today we cover three topics: markets, policy, and tech.",
    "options": {
        "voices": {
            "excited": {"audio_prompt": b64("ref_excited.wav"), "ref_text": "Wow, this is amazing!"},
            "calm":    {"audio_prompt": b64("ref_calm.wav"),    "ref_text": "Let me explain this clearly."}
        }
    }
}, timeout=120)
with open("output.wav", "wb") as f:
    f.write(r.content)
```

- Segments before the first marker use the first voice in the dict.
- `ref_text` per voice is optional — omit it to auto-transcribe with Whisper.
- When `voices` is set, `options.audio_prompt` is ignored.

**Text length**

Texts up to 4000 characters are accepted. Koel splits them into chunks of up to 1000 characters and joins the audio with a crossfade. Each chunk uses the same reference voice, so cloned voice consistency is maintained. For longer texts use the [async job API](#post-jobs-async).

---

### F5-TTS Indic-EN

A fine-tuned variant of F5-TTS targeting Indian English accent. Uses the same flow-matching Diffusion Transformer architecture as `f5-tts` with weights fine-tuned on Indian English speech. The interface is identical — zero-shot voice cloning from a reference clip, multi-style synthesis, and all the same inference options. **No named speakers** — a reference clip is always required (~3.5 GB VRAM).

**Supported languages:** English (`en`).

**Voice cloning**

```python
import base64, httpx

with open("my_voice_ref.wav", "rb") as f:
    audio_b64 = base64.b64encode(f.read()).decode()

r = httpx.post("http://localhost:8880/synthesize", json={
    "model": "f5-tts-indic-en",
    "text": "Good morning. Today we are tracking a dynamic start to the day.",
    "options": {
        "audio_prompt": audio_b64,
        "ref_text": "This is a short sentence spoken by the reference voice."
    }
})
with open("output.wav", "wb") as f:
    f.write(r.content)
```

If `ref_text` is omitted, the reference clip is auto-transcribed using Whisper. This adds a few seconds on the first call but is cached for subsequent calls with the same clip.

**Multi-style synthesis**

Same as `f5-tts` — pass named reference clips via `options.voices` and tag segments in the text with `[voice_name]` markers. See the [F5-TTS multi-style example](#f5-tts) above for the full pattern.

**Text length**

Texts up to 4000 characters are accepted. Koel splits them into chunks of up to 1000 characters and joins the audio with a crossfade. For longer texts use the [async job API](#post-jobs-async).

**Weights**

Download them with `koel pull f5-tts-indic-en` (1.35 GB, from [hrishim/f5-tts-indic-en](https://huggingface.co/hrishim/f5-tts-indic-en)). They were fine-tuned on the IndicTTS database from IIT Madras. The base `f5-tts` weights are not needed.

A second version from the end of training is available as the model `f5-tts-indic-en-137k` (`koel pull f5-tts-indic-en-137k`). It takes the same options. `f5-tts-indic-en` is recommended: in a small test it kept closer to the text.

To use your own F5-TTS v1 fine-tune instead, put it in `models/f5-tts-indic-en/` as `model_<steps>.safetensors` with its `vocab.txt`, and remove `model_80000.safetensors`.

[Back to Table of Contents](#table-of-contents)

---

### Drama 3

Fish Audio's Drama 3 with zero-shot voice cloning, in a pruned 4-bit build for English, Hindi and Hinglish (~14 GB VRAM, 44.1 kHz). Runs in the [audio.cpp](https://github.com/0xShug0/audio.cpp) server, which Koel starts and stops with the model. About 4x real time on an RTX 3090.

[Model](https://huggingface.co/fishaudio/drama-3) | [Build used here](https://huggingface.co/ps-naman/drama-3-en-hi-gguf)

Install the runtime and weights with `scripts/setup_drama3.sh`.

A reference clip and its exact transcript are both required:

```python
r = httpx.post("http://localhost:8880/jobs", json={
    "model": "drama3",
    "text": script,
    "output_format": "mp3",
    "options": {"audio_prompt": audio_b64, "ref_text": "Exact words spoken in the clip.", "seed": 42}
})
```

Text is split into chunks of up to 400 characters. If a chunk's audio is too short for its text, it is generated again with the next seed; after three failed attempts the request fails instead of returning audio with missing words.

Built with Fish Audio. The weights are under the Fish Audio Community License.

---

## API Reference

The server listens on port `8880` by default.

### Endpoints

| Method | Path | Description |
|---|---|---|
| GET | `/health` | Returns `{"status": "ok"}` if the server is running |
| GET | `/models` | List all registered models and their load status |
| GET | `/models/{name}/info` | Full capability info for a specific model |
| POST | `/models/{name}/load` | Load a model into GPU memory |
| POST | `/models/{name}/unload` | Unload a model from GPU memory |
| POST | `/synthesize` | Synthesize speech |
| POST | `/synthesize/stream` | Stream synthesis for long documents (MP3, indic-parler only) |
| POST | `/jobs` | Submit a long-running synthesis job (any model, no length limit) |
| GET | `/jobs/{job_id}` | Poll job status and progress |
| GET | `/jobs/{job_id}/audio` | Download completed job audio |

---

### GET /models

Returns the list of all registered models and their current state.

```bash
curl http://localhost:8880/models
```

Each entry includes `name`, `loaded`, `languages`, `speakers`, `features`, `max_text_chars`, `max_total_chars`, `vram_gb`, and `options_schema`.

---

### GET /models/{name}/info

Returns full capability metadata for a single model. Same fields as the `/models` list entries.

```bash
curl http://localhost:8880/models/veena/info
```

- `404 Not Found` — model name not recognised

---

### POST /models/{name}/load

Loads a model into GPU memory. If there is insufficient free VRAM, Koel automatically unloads least-recently-used models to make room. If there is still not enough after unloading all Koel models (e.g. another service like ollama is using the GPU), the request fails.

```bash
curl -X POST http://localhost:8880/models/veena/load
```

- `200 OK` — `{"status": "loaded"}` or `{"status": "already loaded"}`
- `404 Not Found` — model name not recognised
- `503 Service Unavailable` — insufficient GPU memory after unloading all Koel models

---

### POST /models/{name}/unload

Unloads a model from GPU memory, freeing VRAM. The model can be reloaded on demand.

```bash
curl -X POST http://localhost:8880/models/veena/unload
```

- `200 OK` — `{"status": "unloaded"}`
- `404 Not Found` — model name not recognised

---

### POST /synthesize

**Request body**

```json
{
  "model": "chatterbox-turbo",
  "text": "The text to synthesize.",
  "speaker": null,
  "language": null,
  "output_format": "wav",
  "options": {}
}
```

| Field | Type | Required | Description |
|---|---|---|---|
| `model` | string | Yes | Model name: `indic-parler`, `veena`, `qwen3-tts`, `chatterbox-turbo`, `chatterbox`, `chatterbox-multilingual`, `f5-tts`, `f5-tts-indic-en`, `f5-tts-indic-en-137k`, or `drama3` |
| `text` | string | Yes | Text to synthesize |
| `speaker` | string | No | Speaker name. Used by `indic-parler`, `veena`, and `qwen3-tts`. Not applicable to Chatterbox models (use `options.audio_prompt` for voice cloning) |
| `language` | string | No | ISO language code. Used by `qwen3-tts` and `chatterbox-multilingual`. Ignored by other models |
| `output_format` | string | No | `wav` (default) or `mp3` |
| `options` | object | No | Model-specific options — see below |

**Response**

- `200 OK` — audio file (`audio/wav` or `audio/mpeg`)
- `400 Bad Request` — invalid speaker, text too long, or malformed request
- `404 Not Found` — model name not recognised
- `500 Internal Server Error` — synthesis failed
- `503 Service Unavailable` — insufficient GPU memory to load the model (another service may be using the GPU)

**Response headers**

| Header | When present | Value |
|---|---|---|
| `X-Koel-Warning` | Text exceeds soft limit | Human-readable warning string |

---

### POST /synthesize/stream

Streams synthesis for long documents as a continuous MP3 audio stream. Only supported for `indic-parler`. There is no text length limit.

Text is split at paragraph boundaries (blank lines), then at sentence boundaries for oversized paragraphs. Each section is synthesized and streamed as it completes — the client receives audio progressively without waiting for the full document.

**Request body**

Same fields as `/synthesize`. `output_format` is ignored — the response is always MP3.

**Response**

- `200 OK` — `audio/mpeg` stream
- `400 Bad Request` — unsupported model or no speakable text found

**Example**

```bash
curl -s -X POST http://localhost:8880/synthesize/stream \
  -H "Content-Type: application/json" \
  -d "{\"model\":\"indic-parler\",\"speaker\":\"Thoma\",\"text\":$(cat test_samples/script_long.txt | python3 -c 'import json,sys; print(json.dumps(sys.stdin.read()))'),\"options\":{\"caption\":\"Thoma's voice is authoritative and clear, with a measured pace and the gravitas of a seasoned news anchor. Studio quality recording.\"}}" \
  --output podcast.mp3
```

---

### POST /jobs (async)

Submits a long-running synthesis job and returns immediately. The server processes all chunks in the background. Works with any model. There is no text length limit — text is split into model-appropriate chunks automatically.

Completed jobs are stored on disk for 1 day. Old jobs are cleaned up lazily on the next job submission.

**Submit a job**

```bash
curl -s -X POST http://localhost:8880/jobs \
  -H "Content-Type: application/json" \
  -d '{"model":"veena","speaker":"maitri","text":"Your long script here...","output_format":"mp3"}'
```

Response (`202 Accepted`):
```json
{"job_id": "abc-123", "status": "queued", "chunks_total": 48}
```

**Poll progress**

```bash
curl http://localhost:8880/jobs/abc-123
```

```json
{"job_id": "abc-123", "status": "processing", "chunks_done": 12, "chunks_total": 48}
```

Status values: `queued` → `processing` → `done` | `failed`

**Download audio**

```bash
curl http://localhost:8880/jobs/abc-123/audio -o output.mp3
```

Returns `409` if still processing, `410` if the file has expired.

**Python helper scripts**

```bash
# Veena
python scripts/test_veena_long.py myscript.txt --speaker maitri --output out.mp3

# Qwen3-TTS (defaults to Ryan speaker, news reader instruct)
python scripts/test_qwen_long.py myscript.txt --output out.mp3
python scripts/test_qwen_long.py myscript.txt --speaker Aiden --instruct "Very calm and soothing."

# Chatterbox (defaults to chatterbox-turbo, bundled default voice)
python scripts/test_chatterbox_long.py myscript.txt --output out.mp3
python scripts/test_chatterbox_long.py myscript.txt --model chatterbox --audio-prompt my_voice.wav
python scripts/test_chatterbox_long.py myscript.txt --model chatterbox-multilingual --language en
```

---

### Model-specific options

These options are passed in the `options` field of the request body. All are optional — unset options use the defaults shown below.

**indic-parler**

| Option | Type | Default | What it controls |
|---|---|---|---|
| `caption` | string | — | Full natural-language voice description. Must include the speaker name. Overrides the `speaker` field entirely. Use this to control tone, pace, pitch, and recording quality in natural language. |
| `repetition_penalty` | number | `1.0` (`1.1` for `/synthesize/stream`) | Penalises the model for repeating tokens. **Start here if you hear word or phrase repetition.** Values in `1.1`–`1.3` reduce artifacts; above `1.5` may degrade naturalness. |
| `do_sample` | boolean | `false` | Enables stochastic sampling. By default the model uses greedy decoding (deterministic). Set to `true` to enable `temperature` and `top_p` and get more varied output. |
| `temperature` | number | `1.0` | Controls randomness when `do_sample` is `true`. Lower = more conservative and consistent delivery; higher = more expressive but less predictable. Only effective with `do_sample: true`. |
| `top_p` | number | `1.0` | Nucleus sampling — limits token selection to the top probability mass when `do_sample` is `true`. Lower values (e.g. `0.9`) make output more conservative. Only effective with `do_sample: true`. |
| `chunk_size` | integer | `350` | Maximum characters per synthesis chunk (range `100`–`500`). Smaller chunks are faster but may sound more clipped at boundaries; larger chunks produce more natural flow but increase VRAM usage per call. |
| `speed` | number | `1.0` | Post-processing speed multiplier. Prefer describing pace in the caption (`"slow"`, `"fast"`) for natural results; use this for precise numerical control. |
| `volume_db` | number | `0.0` | Post-processing volume adjustment in dB. Positive = louder, negative = quieter. |

**veena**

| Option | Type | Default | What it controls |
|---|---|---|---|
| `temperature` | number | `0.4` | Controls delivery variation. Lower = more consistent and flat; higher = more expressive but less predictable. **Start here to tune naturalness.** |
| `top_p` | number | `0.9` | Nucleus sampling threshold. Limits generation to the top probability mass. Lower values (e.g. `0.7`) make delivery more conservative. |
| `repetition_penalty` | number | `1.05` | Penalises repeated tokens. Slightly above `1.0` by default to prevent loops. Increase to `1.1`–`1.2` if you hear repeated words; above `1.2` may degrade quality. |
| `speed` | number | `1.0` | Post-processing speed multiplier. Also shifts pitch slightly. |
| `volume_db` | number | `0.0` | Post-processing volume adjustment in dB. **Has no audible effect on Veena output** — do not rely on this. |
| `seed` | integer | — | Random seed for reproducible output. Useful for A/B testing parameter changes against a fixed baseline. |
| `crossfade_ms` | integer | `50` | Cross-fade duration in milliseconds between chunks when text is split. Increase to smooth joins; decrease for tighter cuts. |

**qwen3-tts**

| Option | Type | Default | What it controls |
|---|---|---|---|
| `instruct` | string | `""` | Natural-language instruction for voice style or emotion (e.g. `"Very happy."`, `"Speak with urgency."`). **Unreliable in practice** — the CustomVoice model was designed for consistent neutral delivery and does not respond predictably to emotion instructions. Omit for best results. |
| `top_p` | number | `0.9` | Nucleus sampling threshold. |
| `speed` | number | `1.0` | Post-processing speed multiplier. |
| `volume_db` | number | `0.0` | Post-processing volume adjustment in dB. |
| `max_new_tokens` | integer | `2048` | Maximum tokens to generate. |

**chatterbox-turbo / chatterbox / chatterbox-multilingual**

| Option | Type | Default | What it controls |
|---|---|---|---|
| `audio_prompt` | string | — | Base64-encoded audio clip (~10s WAV or MP3) to use as the voice reference for cloning. Without this, the model uses its built-in default voice. Reference clip language should match the synthesis language. |
| `exaggeration` | number | `0.0` (Turbo) / `0.5` (others) | Expressiveness multiplier. Higher = more dramatic delivery. |
| `cfg_weight` | number | `0.0` (Turbo) / `0.5` (others) | Adherence to the reference voice. Higher = output sounds closer to the reference clip. |
| `speed` | number | `1.0` | Post-processing speed multiplier. |

**f5-tts / f5-tts-indic-en**

Both models share the same options. `f5-tts-indic-en` accepts a reference clip recorded in any accent — the fine-tuned weights bias the output toward Indian English regardless of the reference.

| Option | Type | Default | What it controls |
|---|---|---|---|
| `audio_prompt` | string | — | **Required.** Base64-encoded reference audio clip (WAV or MP3, 3–12s). The model clones the voice from this clip. Neither F5-TTS variant has a built-in default voice. |
| `ref_text` | string | `""` | Transcript of the reference audio. If omitted, auto-transcribed via Whisper (adds a few seconds on first call). Providing it skips Whisper and speeds up synthesis. |
| `nfe_step` | integer | `32` | Number of diffusion steps. Lower (e.g. `16`) is faster at some quality cost; higher (e.g. `64`) gives better quality. |
| `cfg_strength` | number | `2.0` | Classifier-free guidance strength. Controls how closely the output matches the reference voice. Typical range `0.5`–`5.0`. |
| `speed` | number | `1.0` | Speech rate multiplier. Applied during generation, not post-processing — pitch is not affected. |
| `seed` | integer | — | Random seed for reproducible output. |
| `remove_silence` | boolean | `false` | Trim leading and trailing silence from output. |
| `sway_sampling_coef` | number | `-1` | Sway sampling coefficient. `-1` uses model defaults; positive values introduce more expressiveness variation. |
| `target_rms` | number | `0.1` | RMS normalisation target for output loudness. |
| `voices` | object | — | Multi-style mode. Map of voice name → `{audio_prompt, ref_text}`. Tag segments in text with `[voice_name]` to switch styles. When set, `options.audio_prompt` is ignored. |

---

### CLI

```bash
# Check server status
koel status

# List models
koel models

# Synthesize to file
koel speak --model indic-parler --speaker Thoma "Hello from Koel." --out hello.wav

# Synthesize with Chatterbox Turbo (default voice)
koel speak --model chatterbox-turbo "Good morning. Today's briefing covers three key stories."

# Synthesize and play directly
koel speak --model veena --speaker maitri "Good morning."

# Download model weights
koel pull indic-parler
koel pull chatterbox-turbo

# Load / unload a model
koel load chatterbox-turbo
koel unload chatterbox-turbo
```

[Back to Table of Contents](#table-of-contents)

---

## Known Limitations

**Veena — speaker inconsistency**
Only `maitri` produces a reliably consistent voice across requests. `kavya`, `agastya`, and `vinaya` produce distinct voices but the mapping is not always consistent between requests. This is an unresolved upstream model issue ([discussion](https://huggingface.co/maya-research/Veena/discussions/17)).

**Veena — volume control**
The `volume_db` option has no audible effect on Veena output. Use `speed` or adjust volume in post-processing downstream.

**Indic Parler-TTS — Flash Attention 2 not supported**
The model uses T5EncoderModel as its text encoder. T5 does not support Flash Attention 2. The model always runs with `attn_implementation="eager"`.

**Qwen3-TTS — instruct not reliable**
The `instruct` option (emotion/style control) does not work predictably with the CustomVoice model variant. The model was designed for consistent, neutral delivery with its named speakers. Emotion control is an unsupported feature for this variant per upstream discussions.

**Chatterbox — voice cloning language matching**
Voice cloning quality degrades when the reference clip's language differs from the synthesis language. You will hear accent artefacts from the reference language bleeding through. Use a reference clip recorded in the same language as the text you are synthesizing.

**Chatterbox — Perth watermarking**
All Chatterbox output carries an imperceptible neural watermark inserted by Resemble AI's Perth technology. The watermark survives MP3 compression and cannot be disabled. It does not affect perceived audio quality.

**F5-TTS / F5-TTS Indic-EN — reference audio required**
Neither F5-TTS variant has a built-in default voice. Every synthesis request must include a reference audio clip via `options.audio_prompt`. There is no fallback.

**F5-TTS / F5-TTS Indic-EN — Whisper latency on first call**
If `ref_text` is not provided, the reference clip is auto-transcribed using Whisper. The Whisper model is downloaded on first use and cached. Subsequent calls with the same reference clip skip transcription. To avoid this entirely, always provide `ref_text`.

**F5-TTS — model weights license**
The F5-TTS base model weights are licensed under CC-BY-NC-4.0 (non-commercial use only) due to the Emilia training dataset. The model code is MIT-licensed. Check the [HuggingFace model page](https://huggingface.co/SWivid/F5-TTS) before using in a commercial context. The `f5-tts-indic-en` fine-tuned weights inherit the same CC-BY-NC-4.0 restriction.

**Single GPU**
All models share the same GPU. Koel serializes inference requests and handles out-of-memory conditions gracefully (HTTP 500 with a clear message), but does not preempt or schedule across other GPU processes such as Ollama.

[Back to Table of Contents](#table-of-contents)
