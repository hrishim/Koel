import asyncio

from fastapi import APIRouter, HTTPException, Response
from fastapi.responses import StreamingResponse
from starlette.concurrency import run_in_threadpool

from koel import audio
from koel.backends import registry
from koel.config import settings
from koel.api.schemas import SynthesizeRequest

router = APIRouter()


def _get_loaded_backend(model_name: str):
    from koel.api.memory import ensure_vram
    backend = registry.get(model_name)
    if backend is None:
        raise HTTPException(status_code=404, detail=f"Model '{model_name}' not found")
    if not backend.is_loaded():
        try:
            ensure_vram(backend.get_info().vram_gb, model_name)
            backend.load(settings.model_dir(model_name))
        except NotImplementedError:
            raise HTTPException(status_code=501, detail=f"Model '{model_name}' is not yet implemented")
        except RuntimeError as e:
            status = 503 if "Insufficient GPU memory" in str(e) else 500
            raise HTTPException(status_code=status, detail=str(e))
    return backend


def _media_type(output_format: str) -> str:
    return "audio/mpeg" if output_format == "mp3" else "audio/wav"


@router.get("/health")
def health():
    return {"status": "ok"}


@router.get("/models")
def list_models():
    return [info.__dict__ for info in registry.all_info()]


@router.get("/models/{name}/info")
def model_info(name: str):
    backend = registry.get(name)
    if backend is None:
        raise HTTPException(status_code=404, detail=f"Model '{name}' not found")
    return backend.get_info().__dict__


@router.post("/models/{name}/load")
async def load_model(name: str):
    from koel.api.memory import ensure_vram
    backend = registry.get(name)
    if backend is None:
        raise HTTPException(status_code=404, detail=f"Model '{name}' not found")
    if backend.is_loaded():
        return {"status": "already loaded"}
    try:
        await run_in_threadpool(ensure_vram, backend.get_info().vram_gb, name)
        await run_in_threadpool(backend.load, settings.model_dir(name))
    except NotImplementedError:
        raise HTTPException(status_code=501, detail=f"Model '{name}' is not yet implemented")
    except RuntimeError as e:
        status = 503 if "Insufficient GPU memory" in str(e) else 500
        raise HTTPException(status_code=status, detail=str(e))
    return {"status": "loaded"}


@router.post("/models/{name}/unload")
async def unload_model(name: str):
    backend = registry.get(name)
    if backend is None:
        raise HTTPException(status_code=404, detail=f"Model '{name}' not found")
    await run_in_threadpool(backend.unload)
    return {"status": "unloaded"}


def _enforce_length(info, text: str) -> dict[str, str]:
    """Enforce text length limits. Raises 400 if over max_total_chars; returns warning headers otherwise."""
    if info.max_total_chars and len(text) > info.max_total_chars:
        raise HTTPException(
            status_code=400,
            detail=(
                f"text_too_long: {len(text)} chars exceeds this model's limit of "
                f"{info.max_total_chars} chars"
            ),
        )
    # Soft warning only for models without auto-chunking
    if info.max_chunks == 1 and info.max_text_chars and len(text) > info.max_text_chars:
        return {
            "X-Koel-Warning": (
                f"text_length_exceeds_limit: {len(text)} chars "
                f"(recommended max {info.max_text_chars}); audio may be truncated"
            )
        }
    return {}


@router.post("/synthesize")
async def synthesize(req: SynthesizeRequest):
    from koel.chunking import chunk_text

    backend = _get_loaded_backend(req.model)
    registry.touch(req.model)
    info = backend.get_info()
    if info.speakers and req.speaker and req.speaker not in info.speakers:
        raise HTTPException(
            status_code=400,
            detail=f"invalid_speaker: '{req.speaker}'. Valid speakers: {', '.join(sorted(info.speakers))}",
        )
    headers = _enforce_length(info, req.text)

    chunk_size = info.max_text_chars
    if info.max_text_chars:
        raw = req.options.get("chunk_size")
        if raw is not None:
            chunk_size = max(100, min(500, int(raw)))

    if info.max_chunks > 1 and chunk_size and len(req.text) > chunk_size:
        chunks = chunk_text(req.text, chunk_size)
        crossfade_ms = int(req.options.get("crossfade_ms", 50))
        wavs: list[bytes] = []
        if info.batch_chunks:
            batch_requests = [
                {"text": c, "speaker": req.speaker, "language": req.language, "options": req.options}
                for c in chunks
            ]
            try:
                wavs = await run_in_threadpool(backend.synthesize_batch, batch_requests)
            except RuntimeError as e:
                raise HTTPException(status_code=500, detail=str(e))
        else:
            for chunk in chunks:
                try:
                    wav = await run_in_threadpool(
                        backend.synthesize, chunk, req.speaker, req.language, {**req.options}
                    )
                    wavs.append(wav)
                except RuntimeError as e:
                    raise HTTPException(status_code=500, detail=str(e))
        wav_bytes = audio.crossfade_join(wavs, crossfade_ms=crossfade_ms)
    else:
        try:
            wav_bytes = await run_in_threadpool(
                backend.synthesize, req.text, req.speaker, req.language, req.options
            )
        except RuntimeError as e:
            raise HTTPException(status_code=500, detail=str(e))

    encoded = audio.encode(wav_bytes, req.output_format)
    return Response(content=encoded, media_type=_media_type(req.output_format), headers=headers)


@router.post("/synthesize/stream")
async def synthesize_stream(req: SynthesizeRequest):
    """
    Stream synthesis for long documents. Returns a continuous MP3 audio stream.

    Text is split at paragraph boundaries (blank lines), then at sentence boundaries
    for oversized paragraphs. Each section is synthesized and streamed as it is ready —
    the client receives audio progressively without waiting for the full document.

    Only supported for indic-parler. There is no text length limit.
    """
    from koel.chunking import split_sections, chunk_text

    if req.model != "indic-parler":
        raise HTTPException(
            status_code=400,
            detail="synthesize/stream only supports indic-parler"
        )

    backend = _get_loaded_backend(req.model)
    registry.touch(req.model)
    info = backend.get_info()

    if info.speakers and req.speaker and req.speaker not in info.speakers:
        raise HTTPException(
            status_code=400,
            detail=f"invalid_speaker: '{req.speaker}'. Valid speakers: {', '.join(sorted(info.speakers))}",
        )

    section_max = info.max_total_chars or 1400
    sections = split_sections(req.text, section_max)
    if not sections:
        raise HTTPException(status_code=400, detail="No speakable text found in request")

    # Streaming defaults: higher repetition_penalty to reduce word-loop artifacts.
    # User-supplied options take precedence over these defaults.
    stream_options = {"repetition_penalty": 1.1, **req.options}
    crossfade_ms = int(stream_options.get("crossfade_ms", 50))

    stream_chunk_size = info.max_text_chars
    if info.max_text_chars:
        raw = stream_options.get("chunk_size")
        if raw is not None:
            stream_chunk_size = max(100, min(500, int(raw)))

    async def _generate():
        for section in sections:
            try:
                if info.batch_chunks and stream_chunk_size and len(section) > stream_chunk_size:
                    chunks = chunk_text(section, stream_chunk_size)
                    batch_requests = [
                        {"text": c, "speaker": req.speaker, "language": req.language, "options": stream_options}
                        for c in chunks
                    ]
                    wavs = await run_in_threadpool(backend.synthesize_batch, batch_requests)
                    wav = audio.crossfade_join(wavs, crossfade_ms=crossfade_ms)
                else:
                    wav = await run_in_threadpool(
                        backend.synthesize, section, req.speaker, req.language, stream_options
                    )
                yield audio.encode(wav, "mp3")
            except Exception as e:
                print(f"[koel] synthesize/stream error on section: {e}")
                return

    return StreamingResponse(_generate(), media_type="audio/mpeg")


# ---------------------------------------------------------------------------
# Async job endpoints
# ---------------------------------------------------------------------------

@router.post("/jobs", status_code=202)
async def submit_job(req: SynthesizeRequest):
    """
    Submit a long-running TTS synthesis job. Returns immediately with a job_id.

    The server synthesizes all chunks in the background. Poll GET /jobs/{job_id}
    for progress. Download the result from GET /jobs/{job_id}/audio when done.

    There is no text length limit. Text is split into model-appropriate chunks
    automatically. Works with any loaded model.
    """
    from koel.chunking import chunk_text
    from koel.api import jobs as job_store

    backend = _get_loaded_backend(req.model)
    registry.touch(req.model)
    info = backend.get_info()

    if info.speakers and req.speaker and req.speaker not in info.speakers:
        raise HTTPException(
            status_code=400,
            detail=f"invalid_speaker: '{req.speaker}'. Valid speakers: {', '.join(sorted(info.speakers))}",
        )

    chunk_size = info.max_text_chars or 500
    crossfade_ms = int(req.options.get("crossfade_ms", 50))
    chunks = chunk_text(req.text, chunk_size)

    if not chunks:
        raise HTTPException(status_code=400, detail="No speakable text found")

    job = job_store.create_job(output_format=req.output_format, chunks_total=len(chunks))

    asyncio.create_task(job_store.run_job(
        job, backend, chunks, req.speaker, req.language, req.options, crossfade_ms
    ))

    return {
        "job_id": job.job_id,
        "status": job.status,
        "chunks_total": job.chunks_total,
    }


@router.get("/jobs/{job_id}")
def job_status(job_id: str):
    """
    Poll the status of a synthesis job.

    Returns status ("queued", "processing", "done", "failed"), chunks_done,
    and chunks_total so the caller can compute a progress percentage.
    """
    from koel.api import jobs as job_store

    job = job_store.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")

    resp = {
        "job_id": job.job_id,
        "status": job.status,
        "chunks_done": job.chunks_done,
        "chunks_total": job.chunks_total,
    }
    if job.error:
        resp["error"] = job.error
    return resp


@router.get("/jobs/{job_id}/audio")
def job_audio(job_id: str):
    """
    Download the synthesized audio for a completed job.

    Returns 409 if the job is still processing, 410 if the audio file has
    expired (jobs are retained for 1 day after completion).
    """
    from koel.api import jobs as job_store

    job = job_store.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    if job.status != "done":
        raise HTTPException(status_code=409, detail=f"Job is {job.status}, not done")

    path = job_store.get_audio_path(job)
    if path is None:
        raise HTTPException(status_code=410, detail="Audio file has expired")

    return Response(content=path.read_bytes(), media_type=_media_type(job.output_format))

