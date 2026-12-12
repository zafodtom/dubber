"""Persistent per-video dubbing review notes (separate from synthesis cache)."""

from __future__ import annotations

import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path

REVIEW_VERSION = 1
ISSUE_TYPES = {
    "pronunciation": "Výslovnost",
    "text": "Český text / překlad",
    "timing": "Časování",
    "voice": "Intonace / přednes",
    "volume": "Hlasitost",
    "artifact": "Zvukový artefakt",
    "other": "Jiný problém",
}


def review_path(video: str | Path, output_dir: str | Path | None = None) -> Path:
    """Store project reviews in Output, regardless of where the published MP4 lives."""
    path = Path(video)
    if output_dir:
        folder = Path(output_dir)
    elif path.parent.name.casefold() == "output":
        folder = path.parent
    elif (path.parent / "Output").is_dir():
        folder = path.parent / "Output"
    else:
        folder = path.parent  # standalone media without an associated Dubber project
    return folder / (path.stem + "_review.json")


def load_review(video: str | Path, output_dir: str | Path | None = None) -> dict[str, dict]:
    """Missing file means an empty review. Invalid files fail loudly."""
    path = review_path(video, output_dir)
    if not path.exists():
        # Read old sidecars from beside a root-level MP4 (prior versions).
        # A future save will migrate them into Output without deleting history.
        legacy = Path(video).with_name(Path(video).stem + "_review.json")
        if legacy == path or not legacy.exists():
            return {}
        path = legacy
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("format") != "dubber-video-review" or payload.get("version") != REVIEW_VERSION:
        raise ValueError("Nepodporovaný formát poznámek ke kontrole dabingu.")
    if payload.get("video") != Path(video).name:
        raise ValueError("Poznámky patří jinému výstupnímu videu.")
    items = payload.get("issues")
    if not isinstance(items, list):
        raise ValueError("Neplatný seznam chyb dabingu.")
    result: dict[str, dict] = {}
    for item in items:
        if not isinstance(item, dict):
            raise ValueError("Neplatný záznam chyby dabingu.")
        sid = str(item.get("segment_id", "")).strip()
        kind = str(item.get("type", ""))
        if not sid or sid in result or kind not in ISSUE_TYPES:
            raise ValueError("Neplatné nebo duplicitní označení repliky.")
        at = int(item.get("position_ms", 0))
        if at < 0:
            raise ValueError("Čas označení chyby nemůže být záporný.")
        result[sid] = {
            "segment_id": sid,
            "type": kind,
            "note": str(item.get("note", "")),
            "position_ms": at,
            "updated_at": str(item.get("updated_at", "")),
        }
    return result


def save_review(video: str | Path, issues: dict[str, dict], output_dir: str | Path | None = None) -> Path:
    """Atomically store notes without modifying the project or original MP4."""
    path = review_path(video, output_dir)
    items = []
    for sid, value in sorted(issues.items()):
        kind = value.get("type")
        if not str(sid).strip() or kind not in ISSUE_TYPES:
            raise ValueError("Neplatná replika nebo kategorie chyby.")
        items.append({
            "segment_id": str(sid),
            "type": kind,
            "note": str(value.get("note", "")),
            "position_ms": max(0, int(value.get("position_ms", 0))),
            "updated_at": str(value.get("updated_at") or datetime.now(timezone.utc).isoformat()),
        })
    payload = {
        "format": "dubber-video-review",
        "version": REVIEW_VERSION,
        "video": Path(video).name,
        "issues": items,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tempname = tempfile.mkstemp(prefix=".dubber-review-", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
        os.replace(tempname, path)
    finally:
        Path(tempname).unlink(missing_ok=True)
    return path
