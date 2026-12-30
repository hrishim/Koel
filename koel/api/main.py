import asyncio
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI

from koel.backends import registry
from koel.config import settings

# Import all backends to trigger their self-registration
import koel.backends.indic_parler   # noqa: F401
import koel.backends.veena          # noqa: F401
import koel.backends.qwen           # noqa: F401
import koel.backends.chatterbox     # noqa: F401
import koel.backends.f5tts          # noqa: F401
import koel.backends.f5tts_indic_en  # noqa: F401
import koel.backends.drama3         # noqa: F401

from koel.api.routes import router
from koel.api import jobs as job_store


async def _idle_monitor():
    """Periodically unload models that have been idle longer than model_idle_timeout_s."""
    while True:
        await asyncio.sleep(60)
        if settings.model_idle_timeout_s <= 0:
            continue
        now = time.time()
        for name, backend in registry.all_backends().items():
            if not backend.is_loaded():
                continue
            last = registry.last_used_at(name)
            if last is None:
                continue
            if (now - last) > settings.model_idle_timeout_s:
                if backend.is_busy():
                    continue
                print(f"[koel] Idle timeout: unloading '{name}' (idle for {int(now - last)}s)")
                backend.unload()


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Reconstruct job store from disk (marks in-flight jobs as failed)
    job_store.load_store()
    # Pre-load any models specified in config
    for model_name in settings.preload_model_list():
        backend = registry.get(model_name)
        if backend is None:
            print(f"[koel] WARNING: preload model '{model_name}' not found, skipping")
            continue
        print(f"[koel] Preloading model: {model_name}")
        try:
            backend.load(settings.model_dir(model_name))
        except Exception as e:
            print(f"[koel] WARNING: failed to preload '{model_name}': {e}")
    # Start idle monitor
    monitor_task = asyncio.create_task(_idle_monitor())
    yield
    # Shutdown: cancel monitor and unload all models
    monitor_task.cancel()
    for name, backend in registry.all_backends().items():
        if backend.is_loaded():
            backend.unload()


app = FastAPI(
    title="Koel TTS Server",
    description="Local multi-model text-to-speech server",
    version="0.1.0",
    lifespan=lifespan,
)

app.include_router(router)
