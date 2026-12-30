import time

from koel.backends.base import TTSBackend, ModelInfo

_registry: dict[str, TTSBackend] = {}
_last_used_at: dict[str, float] = {}  # model name → unix timestamp of last synthesize call


def register(name: str, backend: TTSBackend) -> None:
    _registry[name] = backend


def get(name: str) -> TTSBackend | None:
    return _registry.get(name)


def touch(name: str) -> None:
    """Record that a model was just used (call after each successful synthesize)."""
    _last_used_at[name] = time.time()


def last_used_at(name: str) -> float | None:
    return _last_used_at.get(name)


def loaded_by_lru() -> list[tuple[str, TTSBackend]]:
    """Return loaded backends sorted least-recently-used first."""
    loaded = [(n, b) for n, b in _registry.items() if b.is_loaded()]
    loaded.sort(key=lambda nb: _last_used_at.get(nb[0], 0.0))
    return loaded


def all_backends() -> dict[str, TTSBackend]:
    return dict(_registry)


def all_info() -> list[ModelInfo]:
    return [b.get_info() for b in _registry.values()]
