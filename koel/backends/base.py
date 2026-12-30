from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass
class ModelInfo:
    name: str
    loaded: bool
    languages: list[str] | None        # None = language selection not applicable
    speakers: list[str] | None         # None = no named speakers
    features: list[str]                # e.g. ["caption", "emotion_tags", "instruction"]
    options_schema: dict[str, Any] = field(default_factory=dict)
    max_text_chars: int | None = None       # per-chunk limit; None = no known limit
    max_chunks: int = 1                     # 1 = no chunking; >1 = auto-chunking supported
    max_total_chars: int | None = None      # hard limit enforced by API (max_text_chars * max_chunks)
    batch_chunks: bool = False              # True = chunks are sent as one batched generate() call
    recommended_timeout_s: int | None = None  # suggested HTTP client timeout for /synthesize
    speakers_by_language: dict[str, list[str]] | None = None  # language code → speaker names; None = all speakers work for all languages
    vram_gb: float = 0.0                        # estimated VRAM required to load (0 = unknown / CPU only)


class TTSBackend(ABC):

    _loaded: bool = False
    _active_jobs: int = 0

    def is_loaded(self) -> bool:
        return self._loaded

    def is_busy(self) -> bool:
        """True while a background job is actively using this backend."""
        return self._active_jobs > 0

    def _acquire(self) -> None:
        self._active_jobs += 1

    def _release(self) -> None:
        self._active_jobs = max(0, self._active_jobs - 1)

    @abstractmethod
    def load(self, model_dir: str) -> None:
        """Load weights into memory. Must set self._loaded = True on success."""

    @abstractmethod
    def unload(self) -> None:
        """Release GPU/CPU memory. Must set self._loaded = False."""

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
        Unknown option keys should be silently ignored.
        Raises RuntimeError with a human-readable message on failure.
        """

    def synthesize_batch(self, requests: list[dict]) -> list[bytes]:
        """
        Synthesize multiple texts in a single batched model call.
        Each dict in requests has keys: text, speaker, language, options.
        Returns a list of raw WAV bytes in the same order.
        Only backends with batch_chunks=True need to implement this.
        """
        raise NotImplementedError

    @abstractmethod
    def get_info(self) -> ModelInfo:
        """Return capability metadata. Must work even before load() is called."""
