"""Atomic, input-bound checkpoints for paid text preparation batches."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import tempfile


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":")).encode("utf-8")).hexdigest()


def read_rows(path, identity):
    if path is None or not Path(path).exists():
        return []
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Neplatný AI checkpoint.")
    if data.get("identity") != identity:
        return []
    rows = data.get("rows")
    if not isinstance(rows, list):
        raise ValueError("Neplatný AI checkpoint.")
    return rows


def write_rows(path, identity, rows):
    if path is None:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    name = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         delete=False) as handle:
            name = handle.name
            json.dump({"identity": identity, "rows": rows}, handle, ensure_ascii=False)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(name, path)
    finally:
        if name is not None:
            Path(name).unlink(missing_ok=True)
