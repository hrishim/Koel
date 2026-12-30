"""
Async job store for long-running TTS synthesis.

Jobs are persisted to disk as two files per job:
  {jobs_dir}/{job_id}.{format}   — the final audio
  {jobs_dir}/{job_id}.json       — metadata (status, progress, timestamps)

On startup, _load_store() scans the jobs directory and reconstructs the
in-memory store from JSON sidecars. Jobs that were in-flight when the server
last stopped are marked "failed".

Cleanup is lazy: _cleanup_old_jobs() is called on each new job submission and
deletes both files for any job older than JOB_TTL_SECONDS (1 day).
"""

import asyncio
import json
import time
import uuid
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Optional

from starlette.concurrency import run_in_threadpool

JOB_TTL_SECONDS = 86400  # 1 day


@dataclass
class Job:
    job_id: str
    status: str          # "queued" | "processing" | "done" | "failed"
    chunks_done: int
    chunks_total: int
    output_format: str
    created_at: float
    error: Optional[str] = None


_store: dict[str, Job] = {}


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _jobs_dir() -> Path:
    from koel.config import settings
    d = Path(settings.jobs_dir)
    d.mkdir(parents=True, exist_ok=True)
    return d


def _audio_path(jobs_dir: Path, job_id: str, fmt: str) -> Path:
    return jobs_dir / f"{job_id}.{fmt}"


def _meta_path(jobs_dir: Path, job_id: str) -> Path:
    return jobs_dir / f"{job_id}.json"


def _save_meta(job: Job) -> None:
    path = _meta_path(_jobs_dir(), job.job_id)
    path.write_text(json.dumps(asdict(job)))


def _cleanup_old_jobs() -> None:
    """Delete audio and metadata files for jobs older than JOB_TTL_SECONDS."""
    jobs_dir = _jobs_dir()
    cutoff = time.time() - JOB_TTL_SECONDS
    for meta_file in jobs_dir.glob("*.json"):
        try:
            data = json.loads(meta_file.read_text())
            if data.get("created_at", 0) < cutoff:
                job_id = data["job_id"]
                fmt = data.get("output_format", "wav")
                _audio_path(jobs_dir, job_id, fmt).unlink(missing_ok=True)
                meta_file.unlink(missing_ok=True)
                _store.pop(job_id, None)
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def load_store() -> None:
    """
    Reconstruct the in-memory job store from disk on server startup.
    Jobs that were queued or processing when the server last stopped are
    marked failed — their worker tasks no longer exist.
    """
    jobs_dir = _jobs_dir()
    for meta_file in jobs_dir.glob("*.json"):
        try:
            data = json.loads(meta_file.read_text())
            job = Job(**data)
            if job.status in ("queued", "processing"):
                job.status = "failed"
                job.error = "Server restarted while job was in progress"
                _save_meta(job)
            _store[job.job_id] = job
        except Exception:
            pass


def create_job(output_format: str, chunks_total: int) -> Job:
    _cleanup_old_jobs()
    job = Job(
        job_id=str(uuid.uuid4()),
        status="queued",
        chunks_done=0,
        chunks_total=chunks_total,
        output_format=output_format,
        created_at=time.time(),
    )
    _store[job.job_id] = job
    _save_meta(job)
    return job


def get_job(job_id: str) -> Optional[Job]:
    return _store.get(job_id)


def get_audio_path(job: Job) -> Optional[Path]:
    path = _audio_path(_jobs_dir(), job.job_id, job.output_format)
    return path if path.exists() else None


async def run_job(
    job: Job,
    backend,
    chunks: list[str],
    speaker: Optional[str],
    language: Optional[str],
    options: dict,
    crossfade_ms: int,
) -> None:
    """
    Background worker: synthesize all chunks sequentially, update progress
    after each, then crossfade-join and write the final audio to disk.
    """
    from koel.audio import crossfade_join, encode

    job.status = "processing"
    _save_meta(job)

    backend._acquire()
    wavs: list[bytes] = []
    try:
        for chunk in chunks:
            try:
                wav = await run_in_threadpool(
                    backend.synthesize, chunk, speaker, language, dict(options)
                )
                wavs.append(wav)
                job.chunks_done += 1
                _save_meta(job)
            except Exception as e:
                job.status = "failed"
                job.error = str(e)
                _save_meta(job)
                return
    finally:
        backend._release()
        from koel.backends import registry as _registry
        _registry.touch(backend.get_info().name)

    try:
        combined = crossfade_join(wavs, crossfade_ms=crossfade_ms)
        encoded = encode(combined, job.output_format)
        audio_file = _audio_path(_jobs_dir(), job.job_id, job.output_format)
        audio_file.write_bytes(encoded)
        job.status = "done"
        _save_meta(job)
    except Exception as e:
        job.status = "failed"
        job.error = str(e)
        _save_meta(job)
