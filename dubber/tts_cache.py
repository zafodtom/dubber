from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
from pathlib import Path
from typing import Any


def app_data_dir() -> Path:
    root = Path(os.getenv("LOCALAPPDATA") or os.getenv("APPDATA") or (Path.home() / ".dubber"))
    path = root / "Dubber"
    path.mkdir(parents=True, exist_ok=True)
    return path


def sha256_file(path: str | Path) -> str:
    p = Path(path)
    h = hashlib.sha256()
    with p.open("rb") as f:
        while True:
            block = f.read(1024 * 1024)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


class TTSCache:
    """Persistent cache of raw provider WAV files.

    Timing/post-processing is intentionally kept outside the cache so a change in
    Dubber's local sync algorithm can reuse an expensive provider generation.
    """

    def __init__(self, root: str | Path | None = None) -> None:
        self.root = Path(root) if root else app_data_dir() / "cache" / "tts"
        self.root.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def key(payload: dict[str, Any]) -> str:
        packed = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(packed.encode("utf-8")).hexdigest()

    def paths(self, payload: dict[str, Any]) -> tuple[Path, Path]:
        key = self.key(payload)
        folder = self.root / key[:2]
        folder.mkdir(parents=True, exist_ok=True)
        return folder / f"{key}.wav", folder / f"{key}.json"

    def restore(self, payload: dict[str, Any], destination: str | Path) -> dict[str, Any] | None:
        wav, meta = self.paths(payload)
        if not wav.exists() or wav.stat().st_size <= 44:
            return None
        Path(destination).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(wav, destination)
        try:
            data = json.loads(meta.read_text(encoding="utf-8")) if meta.exists() else {}
        except Exception:
            data = {}
        data["cache_path"] = str(wav)
        return data

    def store(
        self,
        payload: dict[str, Any],
        source_wav: str | Path,
        metadata: dict[str, Any] | None = None,
    ) -> Path:
        wav, meta = self.paths(payload)
        src = Path(source_wav)
        if not src.exists() or src.stat().st_size <= 44:
            raise ValueError("Nelze uložit prázdný TTS WAV do cache.")
        shutil.copy2(src, wav)
        info = {
            "created_at": time.time(),
            "payload": payload,
            **(metadata or {}),
        }
        meta.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
        return wav
