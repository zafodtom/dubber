"""Versioned, translation-free Czech dubbing script snapshots."""

from __future__ import annotations

import json
from pathlib import Path

from .models import DubbingSegment

SCENARIO_VERSION = 1
SCENARIO_FIELDS = (
    "id", "start", "end", "source_text", "draft_czech", "czech_text",
    "delivery", "locked_text", "voice_profile", "speaker", "seed_variant",
)


def make_scenario(video: str, segments: list[dict]) -> dict:
    if not video or not segments:
        raise ValueError("Scénář musí obsahovat video a alespoň jednu repliku.")
    cleaned = []
    for item in segments:
        segment = {key: item.get(key, "") for key in SCENARIO_FIELDS}
        segment["start"] = float(item["start"])
        segment["end"] = float(item["end"])
        segment["locked_text"] = bool(item.get("locked_text", False))
        segment["seed_variant"] = max(0, int(item.get("seed_variant", 0)))
        if not segment["id"] or not segment["czech_text"].strip():
            raise ValueError("Každá replika musí mít ID a český text.")
        if not (0 <= segment["start"] < segment["end"]):
            raise ValueError("Neplatný časový interval repliky.")
        cleaned.append(segment)
    if len({row["id"] for row in cleaned}) != len(cleaned):
        raise ValueError("ID replik se musí lišit.")
    return {"format": "dubber-czech-scenario", "version": SCENARIO_VERSION,
            "video": str(video), "segments": cleaned}


def read_scenario(path: str | Path) -> dict:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Soubor není český scénář ani projekt aplikace Dubber.")
    if "format" not in data and "tts_provider" in data and "segments" in data:
        validated = make_scenario(data.get("video", ""), data["segments"])
        validated["segments"] = [
            DubbingSegment(**{k: v for k, v in item.items()
                              if k in DubbingSegment.__dataclass_fields__}).to_dict()
            for item in data["segments"]
        ]
        validated["tts_provider"] = data.get("tts_provider", "xtts")
        validated["xtts_default_profile"] = data.get("xtts_default_profile", "")
        return validated
    if data.get("format") != "dubber-czech-scenario":
        raise ValueError("Soubor není český scénář aplikace Dubber.")
    if data.get("version") != SCENARIO_VERSION:
        raise ValueError("Nepodporovaná verze českého scénáře.")
    if not isinstance(data.get("segments"), list):
        raise ValueError("V souboru chybí seznam replik.")
    validated = make_scenario(data.get("video", ""), data["segments"])
    # Restore the complete dataclass schema expected by the renderer, without
    # stale audio paths/cache outcomes from earlier synthesis experiments.
    validated["segments"] = [
        DubbingSegment(**segment).to_dict() for segment in validated["segments"]
    ]
    return validated


def write_scenario(path: str | Path, video: str, segments: list[dict]) -> None:
    data = make_scenario(video, segments)
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
