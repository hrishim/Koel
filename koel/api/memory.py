"""
Proactive VRAM management.

Before loading a model, call ensure_vram() to check whether enough GPU memory
is available. If not, Koel's least-recently-used loaded models are unloaded
until the required amount is free. If there is still not enough memory after
unloading all Koel models, a RuntimeError is raised — the caller should return
HTTP 503 to the client.

This prevents CUDA OOM errors and allows Koel to share the GPU gracefully with
other services (e.g. ollama, vLLM).
"""

from koel.backends import registry


def ensure_vram(required_gb: float, loading_model: str) -> None:
    """
    Check that at least required_gb of VRAM is free before loading a model.

    Unloads Koel's LRU-ordered loaded models as needed. Raises RuntimeError
    if required_gb is still unavailable after unloading everything Koel owns.
    Does nothing if CUDA is not available or required_gb is 0.
    """
    if required_gb <= 0:
        return

    try:
        import torch
    except ImportError:
        return

    if not torch.cuda.is_available():
        return

    free_bytes, _ = torch.cuda.mem_get_info()
    free_gb = free_bytes / (1024 ** 3)

    if free_gb >= required_gb:
        return

    # Not enough free VRAM — unload Koel models LRU-first
    for name, backend in registry.loaded_by_lru():
        if name == loading_model:
            continue
        if backend.is_busy():
            continue
        info = backend.get_info()
        print(
            f"[koel] Unloading '{name}' ({info.vram_gb:.1f} GB) "
            f"to free VRAM for '{loading_model}' (need {required_gb:.1f} GB, "
            f"have {free_gb:.1f} GB)"
        )
        backend.unload()
        free_bytes, _ = torch.cuda.mem_get_info()
        free_gb = free_bytes / (1024 ** 3)
        if free_gb >= required_gb:
            return

    raise RuntimeError(
        f"Insufficient GPU memory to load '{loading_model}': "
        f"need {required_gb:.1f} GB, only {free_gb:.1f} GB free "
        f"after unloading all Koel models. "
        f"Another service (e.g. ollama, vLLM) may be using the GPU."
    )
