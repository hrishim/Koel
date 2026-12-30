# Koel — Implementation Document

## Technology Stack

| Layer | Choice | Rationale |
|---|---|---|
| Language | Python 3.11+ | Required by all target TTS models |
| API framework | FastAPI | Async, fast, auto-generates OpenAPI docs |
| Container | Docker + nvidia-container-toolkit | GPU passthrough, dependency isolation |
| Service manager | systemd (managing Docker) | Auto-restart, boot start, journalctl logs |
| Distribution | GitHub Container Registry (ghcr.io) | Free, tied to repo, no separate account |
| CI/CD | GitHub Actions | Build and push image on release tags |
| Audio processing | pydub / soundfile | WAV assembly, MP3 encoding, pause insertion |
| HTTP client (CLI) | httpx | Sync client for CLI requests to the server |

---

## Repository Structure

```
koel/
├── koel/
│   ├── api/
│   │   ├── main.py            # FastAPI app, lifespan, middleware
│   │   ├── schemas.py         # Pydantic request/response models
│   │   └── routes.py          # Route handlers
│   ├── backends/
│   │   ├── base.py            # Abstract TTSBackend + ModelInfo dataclass
│   │   ├── registry.py        # Backend registry (load, unload, route)
│   │   ├── indic_parler.py
│   │   ├── veena.py
│   │   └── qwen3.py
│   ├── audio.py               # WAV assembly, silence gaps, MP3 encoding
│   └── config.py              # Settings (env vars, paths, defaults)
├── cli/
│   └── koel.py                # CLI (click), thin HTTP client
├── docker/
│   ├── Dockerfile
│   └── docker-compose.yml
├── scripts/
│   ├── setup.sh               # Host bootstrapper
│   └── download_models.sh     # Weight downloader
├── systemd/
│   └── koel.service
├── .github/
│   └── workflows/
│       └── publish.yml
├── pyproject.toml
├── KOEL.md
├── KOEL_IMPL.md
└── README.md
```

---

## Configuration

`koel/config.py` reads from environment variables (set in `docker-compose.yml` or `.env`).

```python
from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    models_dir: str = "/models"           # Host-mounted weight directory
    host: str = "0.0.0.0"
    port: int = 8000
    default_output_format: str = "wav"
    default_pause_ms: int = 500           # Silence between multi-speaker segments
    preload_models: list[str] = []        # Models to load at startup, e.g. ["veena"]

settings = Settings()
```

Model weights are expected at `{models_dir}/{model_name}/` e.g. `/models/indic-parler/`.

---

## API Schemas

```python
# koel/api/schemas.py
from pydantic import BaseModel
from typing import Any

class SynthesizeRequest(BaseModel):
    model: str
    text: str
    speaker: str | None = None
    language: str | None = None
    output_format: str = "wav"            # "wav" or "mp3"
    options: dict[str, Any] = {}

class ModelInfo(BaseModel):
    name: str
    loaded: bool
    languages: list[str] | None           # None = language selection not applicable
    speakers: list[str] | None            # None = no named speakers
    features: list[str]                   # e.g. ["caption", "emotion_tags", "instruction"]
    options_schema: dict[str, Any]        # JSON Schema describing valid options keys
```

---

## API Routes

```
POST /synthesize            Single synthesis request (chunked automatically if text is long)
GET  /models                List all known models and their load status
GET  /models/{name}/info  Capability metadata for a specific model
POST /models/{name}/load  Load a model into GPU memory
POST /models/{name}/unload  Release a model from GPU memory
GET  /health              Liveness check
```

### Route handlers (koel/api/routes.py)

```python
@router.post("/synthesize")
async def synthesize(req: SynthesizeRequest) -> Response:
    backend = registry.get(req.model)          # raises 404 if unknown
    if not backend.is_loaded():
        backend.load(model_dir(req.model))     # lazy load if not already loaded
    wav_bytes = await run_in_threadpool(
        backend.synthesize,
        req.text, req.speaker, req.language, req.options
    )
    audio_bytes = encode(wav_bytes, req.output_format)
    media_type = "audio/wav" if req.output_format == "wav" else "audio/mpeg"
    return Response(content=audio_bytes, media_type=media_type)

```

`run_in_threadpool` (from `starlette.concurrency`) offloads the blocking GPU inference call off the async event loop.

---

## Backend Interface

```python
# koel/backends/base.py
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

@dataclass
class ModelInfo:
    name: str
    languages: list[str] | None
    speakers: list[str] | None
    features: list[str]
    options_schema: dict[str, Any] = field(default_factory=dict)

class TTSBackend(ABC):

    _loaded: bool = False

    def is_loaded(self) -> bool:
        return self._loaded

    @abstractmethod
    def load(self, model_dir: str) -> None:
        """Load weights into memory. Set self._loaded = True on success."""

    @abstractmethod
    def unload(self) -> None:
        """Release GPU/CPU memory. Set self._loaded = False."""

    @abstractmethod
    def synthesize(
        self,
        text: str,
        speaker: str | None,
        language: str | None,
        options: dict[str, Any],
    ) -> bytes:
        """
        Synthesize speech. Returns raw WAV bytes.
        Unknown options keys should be silently ignored.
        """

    @abstractmethod
    def get_info(self) -> ModelInfo:
        """Return capability metadata. Must work even before load() is called."""
```

---

## Backend Registry

```python
# koel/backends/registry.py
from koel.backends.base import TTSBackend
from fastapi import HTTPException

_registry: dict[str, TTSBackend] = {}

def register(name: str, backend: TTSBackend) -> None:
    _registry[name] = backend

def get(name: str) -> TTSBackend:
    if name not in _registry:
        raise HTTPException(status_code=404, detail=f"Model '{name}' not found")
    return _registry[name]

def all_backends() -> dict[str, TTSBackend]:
    return dict(_registry)
```

Backends self-register at import time. `main.py` imports all backend modules at startup to trigger registration:

```python
# koel/api/main.py
from koel.backends import indic_parler, veena, qwen3  # triggers register() calls

# At the bottom of each backend file:
registry.register("indic-parler", IndicParlerBackend())
registry.register("veena", VeenaBackend())
registry.register("qwen3-tts", Qwen3Backend())
```

---

## Backend Implementations

### Indic Parler-TTS (`koel/backends/indic_parler.py`)

Uses `parler_tts` library. Takes text + description (caption) as inputs. Speaker is
selected by including the speaker name in the natural-language caption — there are no
separate model weights per speaker.

**69 speakers across 21 Indic languages.** The model recommends specific speakers per
language for best quality. Recommended speakers are listed on the
[HuggingFace model page](https://huggingface.co/ai4bharat/indic-parler-tts#%F0%9F%8E%AF-using-a-specific-speaker).
Key recommendations:

| Language | Recommended speakers |
|---|---|
| English | Thoma, Mary |
| Hindi | Rohit, Divya |
| Tamil | Jaya |

Any speaker in the full list will work, but quality and naturalness are highest with
the recommended speaker for each language.

**Text length limit and auto-chunking:** Per-chunk limit is 350 characters (reduced from
500 — quality degrades in batch mode above that). The API automatically chunks longer
texts and synthesises all chunks in a single batched `model.generate()` call (up to 4
chunks = 1400 chars total). Texts exceeding 1400 chars are rejected with HTTP 400.

**Flash Attention 2:** Not usable with this model. indic-parler uses T5EncoderModel as
its text encoder, and T5 does not support FA2. When `attn_implementation="flash_attention_2"`
is passed to `from_pretrained`, transformers propagates it to all sub-models including the
T5 encoder, raising `ValueError: T5EncoderModel does not support Flash Attention 2.0`.
The model always runs with `attn_implementation="eager"`.

```python
class IndicParlerBackend(TTSBackend):

    DEFAULT_CAPTION = "A female speaker delivers the text clearly at a moderate pace."

    def load(self, model_dir: str) -> None:
        from parler_tts import ParlerTTSForConditionalGeneration
        from transformers import AutoTokenizer
        self._model = ParlerTTSForConditionalGeneration.from_pretrained(model_dir).to("cuda")
        self._tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self._loaded = True

    def synthesize(self, text, speaker, language, options) -> bytes:
        caption = options.get("caption", self.DEFAULT_CAPTION)
        input_ids = self._tokenizer(caption, return_tensors="pt").input_ids.to("cuda")
        prompt_ids = self._tokenizer(text, return_tensors="pt").input_ids.to("cuda")
        generation = self._model.generate(input_ids=input_ids, prompt_input_ids=prompt_ids)
        audio_arr = generation.cpu().numpy().squeeze()
        return _numpy_to_wav(audio_arr, self._model.config.sampling_rate)

    def get_info(self) -> ModelInfo:
        return ModelInfo(
            name="indic-parler",
            languages=["as","bn","brx","doi","en","gu","hi","kn","kok","mai",
                       "ml","mni","mr","ne","or","sa","sat","sd","ta","te","ur"],
            speakers=None,               # speaker described via caption, not by name
            features=["caption"],
            options_schema={
                "caption": {
                    "type": "string",
                    "description": "Natural language description of the desired voice and style.",
                }
            },
        )
```

### Veena (`koel/backends/veena.py`)

Built on Llama architecture. Uses the `transformers` library. Named speakers (4 voice artists). Emotion tags embedded in text are passed through as-is — the model handles them natively.

```python
class VeenaBackend(TTSBackend):

    SPEAKERS = ["Aditi", "Rohit", "Priya", "Vikram"]   # confirm exact names from HF model card
    DEFAULT_SPEAKER = "Aditi"

    def load(self, model_dir: str) -> None:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self._tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self._model = AutoModelForCausalLM.from_pretrained(
            model_dir, torch_dtype=torch.float16
        ).to("cuda")
        self._loaded = True

    def synthesize(self, text, speaker, language, options) -> bytes:
        speaker = speaker or self.DEFAULT_SPEAKER
        # Veena encodes speaker via a prompt prefix — exact format TBD from model card
        prompt = f"<|speaker:{speaker}|>{text}"
        inputs = self._tokenizer(prompt, return_tensors="pt").to("cuda")
        with torch.no_grad():
            output = self._model.generate(**inputs, max_new_tokens=2048)
        # Veena outputs audio tokens decoded via SNAC codec
        audio_arr = _decode_snac(output, self._model)
        return _numpy_to_wav(audio_arr, sample_rate=24000)

    def get_info(self) -> ModelInfo:
        return ModelInfo(
            name="veena",
            languages=["en", "hi"],
            speakers=self.SPEAKERS,
            features=["emotion_tags"],
            options_schema={},            # emotion control is via inline tags in text, not options
        )
```

> Note: Exact prompt format and SNAC decoding procedure must be confirmed from the Veena model card and any published inference code before implementing.

### Qwen3-TTS (`koel/backends/qwen3.py`)

Uses the `qwen-tts` Python package. Accepts text + optional natural language instruction.

```python
class Qwen3Backend(TTSBackend):

    def load(self, model_dir: str) -> None:
        from qwen_tts import QwenTTS
        self._tts = QwenTTS.from_pretrained(model_dir, device="cuda")
        self._loaded = True

    def synthesize(self, text, speaker, language, options) -> bytes:
        instruction = options.get("instruction", None)
        result = self._tts.synthesize(text, instruction=instruction, language=language)
        return _numpy_to_wav(result.audio, result.sample_rate)

    def get_info(self) -> ModelInfo:
        return ModelInfo(
            name="qwen3-tts",
            languages=["zh","en","ja","ko","de","fr","ru","pt","es","it"],
            speakers=None,
            features=["instruction"],
            options_schema={
                "instruction": {
                    "type": "string",
                    "description": "Natural language delivery instruction, e.g. 'Speak slowly and calmly'.",
                }
            },
        )
```

> Note: Exact `qwen-tts` API must be confirmed from the package docs before implementing. The above is illustrative.

---

## Audio Assembly

```python
# koel/audio.py
import io, wave
import numpy as np

def encode(wav_bytes: bytes, output_format: str) -> bytes:
    """Convert WAV bytes to the requested output format."""
    if output_format == "wav":
        return wav_bytes
    if output_format == "mp3":
        from pydub import AudioSegment
        seg = AudioSegment.from_wav(io.BytesIO(wav_bytes))
        buf = io.BytesIO()
        seg.export(buf, format="mp3")
        return buf.getvalue()
    raise ValueError(f"Unsupported format: {output_format}")

def _wav_to_numpy(wav_bytes: bytes) -> tuple[np.ndarray, int]:
    buf = io.BytesIO(wav_bytes)
    with wave.open(buf) as wf:
        sr = wf.getframerate()
        frames = wf.readframes(wf.getnframes())
        arr = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    return arr, sr

def _numpy_to_wav(arr: np.ndarray, sample_rate: int) -> bytes:
    pcm = (arr * 32768).clip(-32768, 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()
```

---

## Docker

### Dockerfile

```dockerfile
FROM nvidia/cuda:12.4.1-runtime-ubuntu22.04

RUN apt-get update && apt-get install -y \
    python3.11 python3-pip ffmpeg \
    && rm -rf /var/lib/apt/lists/*

RUN useradd -m -u 1000 koel
WORKDIR /app

COPY pyproject.toml .
RUN pip install --no-cache-dir -e ".[all]"

COPY koel/ ./koel/

USER koel

EXPOSE 8000
CMD ["uvicorn", "koel.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

### docker-compose.yml

```yaml
services:
  koel:
    image: ghcr.io/<owner>/koel:latest
    runtime: nvidia
    environment:
      - NVIDIA_VISIBLE_DEVICES=all
      - KOEL_MODELS_DIR=/models
      - KOEL_PRELOAD_MODELS=veena          # comma-separated, optional
    volumes:
      - /opt/koel/models:/models:ro
    ports:
      - "8000:8000"
    restart: unless-stopped
```

---

## systemd Unit

```ini
# systemd/koel.service
[Unit]
Description=Koel TTS Server
After=docker.service network-online.target
Requires=docker.service

[Service]
Type=simple
WorkingDirectory=/opt/koel
ExecStart=/usr/bin/docker compose up --remove-orphans
ExecStop=/usr/bin/docker compose down
Restart=on-failure
RestartSec=10
User=koel
StandardOutput=journal
StandardError=journal

[Install]
WantedBy=multi-user.target
```

---

## CLI

The CLI is a thin HTTP client. It does not import any model code. Install via `pip install koel` exposes the `koel` command.

```python
# cli/koel.py
import click, httpx, sys

BASE_URL = "http://localhost:8000"

@click.group()
def cli(): pass

@cli.command()
def status():
    """Check if the Koel server is running."""
    try:
        r = httpx.get(f"{BASE_URL}/health", timeout=3)
        click.echo("Server is running." if r.status_code == 200 else "Server error.")
    except httpx.ConnectError:
        click.echo("Server is not running.", err=True)
        sys.exit(1)

@cli.command()
def models():
    """List available models and their load status."""
    r = httpx.get(f"{BASE_URL}/models")
    r.raise_for_status()
    for m in r.json():
        status = "loaded" if m["loaded"] else "not loaded"
        click.echo(f"  {m['name']:20s}  {status}")

@cli.command()
@click.option("--model", "-m", required=True, help="Model name")
@click.option("--speaker", "-s", default=None)
@click.option("--language", "-l", default=None)
@click.option("--out", "-o", default=None, help="Output file (WAV). Plays audio if omitted.")
@click.option("--format", "fmt", default="wav", type=click.Choice(["wav", "mp3"]))
@click.argument("text")
def speak(model, speaker, language, out, fmt, text):
    """Synthesize speech from TEXT."""
    payload = {"model": model, "text": text, "output_format": fmt}
    if speaker: payload["speaker"] = speaker
    if language: payload["language"] = language
    r = httpx.post(f"{BASE_URL}/synthesize", json=payload, timeout=120)
    r.raise_for_status()
    if out:
        with open(out, "wb") as f:
            f.write(r.content)
        click.echo(f"Saved to {out}")
    else:
        _play(r.content, fmt)

@cli.command()
@click.argument("model_name")
def pull(model_name):
    """Download weights for a model."""
    # Calls download_models.sh or equivalent Python downloader
    click.echo(f"Downloading {model_name}...")
```

---

## Setup Script

```bash
#!/usr/bin/env bash
# scripts/setup.sh
set -euo pipefail

echo "==> Installing Docker..."
apt-get update
apt-get install -y docker.io docker-compose-v2

echo "==> Installing NVIDIA Container Toolkit..."
apt-get install -y nvidia-container-toolkit
nvidia-ctk runtime configure --runtime=docker
systemctl restart docker

echo "==> Creating directories..."
mkdir -p /opt/koel/models
useradd -r -s /bin/false koel 2>/dev/null || true
chown koel:koel /opt/koel/models

echo "==> Pulling Koel image..."
docker pull ghcr.io/<owner>/koel:latest

echo "==> Installing systemd service..."
cp systemd/koel.service /etc/systemd/system/koel.service
cp docker/docker-compose.yml /opt/koel/docker-compose.yml
systemctl daemon-reload
systemctl enable koel
systemctl start koel

echo "==> Done. Run 'koel status' to verify."
```

---

## Model Weight Directory Layout

```
/opt/koel/models/
├── indic-parler/        # HF model snapshot (from huggingface-cli download)
│   ├── config.json
│   ├── model.safetensors
│   └── tokenizer.json
├── veena/
│   ├── config.json
│   └── model.safetensors
└── qwen3-tts/
    ├── config.json
    └── model.safetensors
```

Weights are downloaded using `huggingface-cli download <org>/<repo> --local-dir /opt/koel/models/<name>`.

---

## CI/CD

```yaml
# .github/workflows/publish.yml
name: Publish Docker image

on:
  push:
    tags: ["v*"]

jobs:
  build-and-push:
    runs-on: ubuntu-latest
    permissions:
      contents: read
      packages: write

    steps:
      - uses: actions/checkout@v4

      - uses: docker/login-action@v3
        with:
          registry: ghcr.io
          username: ${{ github.actor }}
          password: ${{ secrets.GITHUB_TOKEN }}

      - uses: docker/metadata-action@v5
        id: meta
        with:
          images: ghcr.io/${{ github.repository }}
          tags: |
            type=semver,pattern={{version}}
            type=raw,value=latest

      - uses: docker/build-push-action@v5
        with:
          context: .
          file: docker/Dockerfile
          push: true
          tags: ${{ steps.meta.outputs.tags }}
```

---

## pyproject.toml (outline)

```toml
[project]
name = "koel"
version = "0.1.0"
requires-python = ">=3.11"

dependencies = [
    "fastapi",
    "uvicorn[standard]",
    "pydantic-settings",
    "httpx",          # CLI HTTP client
    "click",          # CLI
    "numpy",
    "pydub",          # MP3 encoding (requires ffmpeg on system)
    "soundfile",
]

[project.optional-dependencies]
parler   = ["parler-tts", "transformers", "torch"]
veena    = ["transformers", "torch"]
qwen3    = ["qwen-tts"]
all      = ["koel[parler,veena,qwen3]"]

[project.scripts]
koel = "cli.koel:cli"
```

Optional dependency groups mean the Docker image can install only the backends it needs, and developers can install just what they're working on.

---

## Implementation Phases

### Phase 1 — Scaffold
- Repo structure, `pyproject.toml`
- FastAPI app with stub `/synthesize` and `/models` endpoints returning placeholder responses
- Abstract `TTSBackend` base class and registry
- Docker image builds and runs (no model loaded)
- GitHub Actions publish workflow pushes to ghcr.io on tag

### Phase 2 — GPU Backends
- `IndicParlerBackend` — confirm HF model API, caption passthrough
- `VeenaBackend` — confirm speaker prompt format and SNAC decoding from model card
- `Qwen3Backend` — confirm `qwen-tts` package API

### Phase 4 — CLI
- `koel speak`, `koel models`, `koel status`, `koel pull`
- Audio playback for `speak` without `--out` (use `sounddevice` or shell `aplay`)

### Phase 6 — Setup & Distribution
- `scripts/setup.sh` host bootstrapper
- `scripts/download_models.sh` HF weight downloader
- systemd unit file
- README with installation instructions and quickstart

---

## Server Operations

Koel runs as a systemd service (`koel`) using uvicorn directly in a Python venv at `/opt/koel/.venv`. No Docker involved.

| Action | Command |
|---|---|
| Start | `sudo systemctl start koel` |
| Stop | `sudo systemctl stop koel` |
| Restart | `sudo systemctl restart koel` |
| Status | `systemctl status koel` |
| Live logs | `journalctl -u koel -f` |

**After any code change**, restart the server for changes to take effect:
```bash
sudo systemctl restart koel
```

The service runs as user `koel`, working directory `/opt/koel`, on port **8880**.

---

## Key Implementation Notes

- **Thread safety**: GPU inference is blocking. Use `run_in_threadpool` for all `backend.synthesize()` calls to avoid blocking the async event loop. For concurrent requests to the same model, a per-backend asyncio lock prevents simultaneous GPU access.
- **Lazy loading**: Models load on first request unless listed in `KOEL_PRELOAD_MODELS`. This keeps startup fast.
- **No API changes for new models**: All model-specific behaviour lives in the backend class. The `options` dict is passed through opaquely.
- **Weights never in the image**: Always host-mounted at `/models`.
- **Non-root container**: Runs as `koel` user (UID 1000).
- **nvidia-container-toolkit** is the only host prerequisite beyond Docker itself.
- **Error handling**: `synthesize()` should raise a plain `RuntimeError` with a human-readable message on failure. The route handler catches this and returns HTTP 500 with the message in the response body.
- **transformers version**: pinned to `==4.46.1`. `parler-tts` requires 4.46.1; `qwen-tts` requires 4.57.3 — these are incompatible. Qwen3-TTS is excluded from the current build until `qwen-tts` supports the same transformers version as `parler-tts`.
- **Static cache**: Do NOT set `generation_config.cache_implementation = "static"` for indic-parler. `parler_tts` accesses `StaticCache.max_batch_size` which was renamed to `batch_size` in transformers 4.46, causing `AttributeError` on the second request. Use the default (no static cache).
- **T5EncoderModel attention**: indic-parler uses `attn_implementation="eager"` explicitly. T5EncoderModel does not support SDPA — using `"sdpa"` raises `ValueError` at load time.
- **Batch chunking**: indic-parler supports `batch_chunks=True`. Chunks are assembled into a single padded batch and processed in one `model.generate()` call. `return_dict_in_generate=True` is required to retrieve `audios_length` for trimming each sample to its true length (avoids blank audio from zero-padding). Non-first chunks get 75ms of leading silence prepended before crossfade join to prevent speech onset clipping.

---

## Development Environment

This section documents the exact environment used for development and testing, to allow
precise recreation on a new machine.

### Hardware
- GPU: NVIDIA RTX 3090 (24 GB VRAM, Ampere, sm_86) — required for Flash Attention 2
- CUDA: 12.x

### Python Environment
Python 3.12, virtualenv at `.venv` (or `/opt/koel/.venv` in production).

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e ".[all]"
```

### Pinned Packages (as of 2026-03)

| Package | Version | Notes |
|---|---|---|
| torch | 2.10.0 | CUDA 12 build |
| torchaudio | 2.10.0 | |
| transformers | 4.46.1 | pinned — required by parler-tts |
| parler-tts | 0.2.2 | |
| snac | 1.2.1 | Veena audio codec |
| bitsandbytes | 0.49.2 | Veena 4-bit quantization |
| flash-attn | 2.8.3 | optional, see FA2 install below |
| fastapi | 0.135.1 | |
| uvicorn | 0.42.0 | |
| httpx | 0.28.1 | |
| numpy | 2.4.3 | |
| pydub | 0.25.1 | |
| soundfile | 0.13.1 | |
| pydantic-settings | 2.13.1 | |
| click | 8.3.1 | |

### System Prerequisites

```bash
sudo apt install -y sox ffmpeg
```

`nvidia-container-toolkit` is required for Docker GPU passthrough (production).
For the dev venv workflow, the CUDA toolkit already present for PyTorch is sufficient.

### Flash Attention 2 Installation

**Note: FA2 cannot be used with indic-parler.** T5EncoderModel (used as the text encoder
in parler-tts) does not support FA2, and transformers propagates `attn_implementation`
to all sub-models. indic-parler always runs with `attn_implementation="eager"`.

`flash_attn` was compiled during development (2.8.3) but provides no benefit for the
current model set. It can be left installed without harm — it simply won't be invoked.

### Starting the Server (Development)

```bash
source .venv/bin/activate
uvicorn koel.api.main:app --host 0.0.0.0 --port 8880
```

Or with auto-reload during development:
```bash
uvicorn koel.api.main:app --host 0.0.0.0 --port 8880 --reload
```

### Running Tests

```bash
# All models
python scripts/test_models.py

# Single model
python scripts/test_models.py --models indic-parler
python scripts/test_models.py --models veena

# Specific test numbers
python scripts/test_models.py --models indic-parler --tests 12 13
```
