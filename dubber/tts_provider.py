from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol


@dataclass(slots=True)
class TTSTake:
    transcript: str = ""
    text_match: bool | None = None
    refusal: bool = False
    provider_id: str = ""
    model_id: str = ""
    device: str = ""
    generation_seconds: float = 0.0
    cache_hit: bool = False


class TTSProviderError(RuntimeError):
    """Provider failure with a stable category used by fallback logic."""

    def __init__(self, message: str, *, kind: str = "runtime", retryable: bool = False) -> None:
        super().__init__(message)
        self.kind = kind
        self.retryable = retryable


class GenerationCancelled(TTSProviderError):
    def __init__(self, message: str = "Generování bylo přerušeno uživatelem.") -> None:
        super().__init__(message, kind="cancelled", retryable=False)


class TTSSession(Protocol):
    provider_id: str
    model_id: str
    device: str

    def __enter__(self) -> "TTSSession": ...

    def __exit__(self, exc_type, exc, tb) -> None: ...

    def synthesize(
        self,
        text: str,
        output_wav: str | Path,
        *,
        target_seconds: float,
        local_instruction: str = "",
        correction_instruction: str = "",
        verify_text: bool = True,
        segment_id: str = "",
        voice_profile: str = "",
        speed: float = 1.0,
    ) -> TTSTake: ...
