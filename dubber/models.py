from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any


def ts_to_seconds(value: str) -> float:
    value = value.strip().replace('.', ',')
    hh, mm, rest = value.split(':')
    ss, ms = rest.split(',')
    return int(hh) * 3600 + int(mm) * 60 + int(ss) + int(ms.ljust(3, '0')[:3]) / 1000.0


def seconds_to_ts(value: float) -> str:
    value = max(0.0, value)
    ms_total = int(round(value * 1000))
    hh, rem = divmod(ms_total, 3_600_000)
    mm, rem = divmod(rem, 60_000)
    ss, ms = divmod(rem, 1000)
    return f"{hh:02d}:{mm:02d}:{ss:02d},{ms:03d}"


@dataclass(slots=True)
class SubtitleCue:
    index: int
    start: float
    end: float
    text: str
    speaker: str = ""


@dataclass(slots=True)
class DubbingSegment:
    id: str
    start: float
    end: float
    source_text: str
    draft_czech: str = ""
    czech_text: str = ""
    delivery: str = ""
    locked_text: bool = False
    audio_path: str = ""
    audio_duration: float = 0.0
    speed: float = 1.0
    tts_model_used: str = ""
    fallback_used: bool = False
    fallback_reason: str = ""
    voice_profile: str = ""
    speaker: str = ""
    cache_key: str = ""
    cache_hit: bool = False
    seed_variant: int = 0
    generation_seconds: float = 0.0
    generation_error: str = ""
    timing_warning: str = ""

    @property
    def window(self) -> float:
        return max(0.05, self.end - self.start)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
