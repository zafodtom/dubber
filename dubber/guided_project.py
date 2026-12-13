"""Local project checkpoints and independent subtitle export."""
from __future__ import annotations

import json
import hashlib
import os
import shutil
import textwrap
import uuid
from datetime import datetime
from pathlib import Path

from .models import DubbingSegment, seconds_to_ts
from .scenario import make_scenario, read_scenario
from .subtitles import parse_srt, parse_descript_vtt
from .subtitle_alignment import apply_czech_translation
from .tts_cache import sha256_file

STATE = "guided_project.json"
READING = "reading.cs.srt"
ORIGINAL = "reading.en.srt"


def atomic_text(path: Path, text: str):
    tmp = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        tmp.write_text(text, encoding="utf-8-sig")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def input_identity(params):
    identity = {}
    for key in ("video", "en_srt", "en_vtt", "cz_srt", "transcript_en", "transcript_cz"):
        value = params.get(key)
        if value:
            p = Path(value).resolve()
            st = p.stat()
            identity[key] = {"path": str(p), "size": st.st_size, "mtime_ns": st.st_mtime_ns}
            if key != "video":
                identity[key]["sha256"] = sha256_file(p)
    return identity


def scenario_digest(segments):
    """Fingerprint exactly the editable dubbing content exported to Kaggle."""
    rows = []
    for item in segments:
        row = {key: item.get(key, "") for key in
               ("id", "source_text", "czech_text", "delivery", "voice_profile")}
        # Preserve digest compatibility for historical single-speaker projects.
        # Speaker only changes the fingerprint when it is explicitly known.
        if item.get("speaker"):
            row["speaker"] = str(item["speaker"])
        row["start"] = float(item["start"])
        row["end"] = float(item["end"])
        row["seed_variant"] = max(0, int(item.get("seed_variant", 0)))
        rows.append(row)
    content = json.dumps(rows, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def save_checkpoint(params, segments, phase="prepared", reviewed=False):
    out = Path(params["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    old = {}
    checkpoint = out / STATE
    if checkpoint.is_file():
        try:
            candidate = json.loads(checkpoint.read_text(encoding="utf-8-sig"))
            if Path(candidate.get("video", "")).resolve() == Path(params["video"]).resolve():
                old = candidate
        except (OSError, ValueError, TypeError):
            pass
    data = make_scenario(params["video"], segments)
    data.update(phase=phase, inputs=input_identity(params),
                profile=params["xtts_profile"], provider=params["tts_provider"],
                reviewed_digest=scenario_digest(segments) if reviewed else "",
                exported_digest=old.get("exported_digest", ""),
                rendered_digest=old.get("rendered_digest", ""))
    atomic_text(out / STATE, json.dumps(data, ensure_ascii=False, indent=2))


def mark_checkpoint_digest(params, field: str, digest: str):
    """Record successful export/render without discarding the editable scenario."""
    if field not in {"exported_digest", "rendered_digest"}:
        raise ValueError("Nepodporovaný stav projektu.")
    path = Path(params["output_dir"]) / STATE
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if Path(data["video"]).resolve() != Path(params["video"]).resolve():
        raise ValueError("Výsledek nepatří otevřenému projektu.")
    data[field] = digest
    atomic_text(path, json.dumps(data, ensure_ascii=False, indent=2))


def load_checkpoint(params):
    path = Path(params["output_dir"]) / STATE
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if data.get("inputs") != input_identity(params):
        return None
    # read_scenario accepts UTF-8 rather than UTF-8 BOM; validate directly.
    checked = make_scenario(data["video"], data["segments"])
    data["segments"] = [DubbingSegment(**row).to_dict() for row in checked["segments"]]
    return data


def write_cues(path, cues):
    lines = []
    for i, (start, end, value) in enumerate(cues, 1):
        lines.extend([str(i), f"{seconds_to_ts(start)} --> {seconds_to_ts(end)}", value, ""])
    atomic_text(Path(path), "\n".join(lines))


def reading_cues(rows):
    """Wrap at word boundaries; subdivide long cues without dropping words."""
    out = []
    for start, end, value in rows:
        words = " ".join(value.split())
        lines = textwrap.wrap(words, width=42, break_long_words=False, break_on_hyphens=False)
        blocks = ["\n".join(lines[i:i+2]) for i in range(0, len(lines), 2)]
        if not blocks or end <= start:
            continue
        total = sum(len(x.replace("\n", " ")) for x in blocks)
        cursor = start
        for i, block in enumerate(blocks):
            stop = end if i == len(blocks)-1 else cursor + (end-start)*len(block.replace("\n"," "))/total
            out.append((cursor, stop, block))
            cursor = stop
    return out


def prepare_reading(params, ai, log):
    """Use original subtitle timing, not the speech-turn dubbing text."""
    out = Path(params["output_dir"])
    use_vtt = bool(params.get("en_vtt"))
    en = (parse_descript_vtt(params["en_vtt"])[0] if use_vtt else
          parse_srt(params["en_srt"]) if params.get("en_srt") else [])
    cz = parse_srt(params["cz_srt"]) if params.get("cz_srt") else []
    if not en:
        raise ValueError("Pro tři finální soubory je potřeba anglické SRT nebo VTT.")
    if not cz:
        if ai is None:
            raise ValueError("Pro čtenářský překlad je potřeba OpenAI API klíč.")
        values = ai.translate_reading_subtitles(en, log=log)
        rows = [(c.start, c.end, text) for c, text in zip(en, values)]
    elif use_vtt:
        # Keep every VTT time; CZ SRT supplies words and order only.
        targets = [
            DubbingSegment(id=f"{i:03d}", start=c.start, end=c.end,
                           source_text=c.text, speaker=c.speaker)
            for i, c in enumerate(en)
        ]
        aligned = apply_czech_translation(cz, targets)
        rows = [(s.start, s.end, s.czech_text) for s in aligned]
        log("Čtenářské titulky: čeština ze SRT, časování výhradně z VTT; zkontrolujte párování.")
    else:
        rows = [(c.start, c.end, c.text) for c in cz]
    write_cues(out / ORIGINAL, [(c.start, c.end, c.text) for c in en])
    write_cues(out / READING, reading_cues(rows))
    count = sum(len(t.replace("\n"," ")) / max(e-s, .001) > 17
                for s,e,t in reading_cues(rows))
    if count:
        log(f"Čtenářské titulky: {count} úseků nad 17 znaků/s; význam nebyl ořezán.")


def publish_outputs(params, result):
    """Stage complete deliverables before replacing existing final files."""
    if result.get("failed_segments"):
        raise ValueError("Neúplný dabing nelze publikovat.")
    out = Path(params["output_dir"])
    root = out.parent
    stem = Path(params["video"]).stem
    sources = [Path(result["video"]), out / ORIGINAL, out / READING]
    targets = [root / f"{stem}_CZE_DUB.mp4", root / f"{stem}.en.srt", root / f"{stem}.cs.srt"]
    if not all(p.is_file() for p in sources):
        raise ValueError("Chybí některý z finálních výstupů.")
    staged = []
    try:
        for src, dst in zip(sources, targets):
            tmp = dst.with_name(dst.name + "." + uuid.uuid4().hex + ".tmp")
            staged.append((tmp, dst))
            shutil.copyfile(src, tmp)
        # Corrections must never silently erase the last published movie.
        existing = [dst for dst in targets if dst.is_file()]
        if existing:
            history = out / "history" / (
                datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]
            )
            history.mkdir(parents=True, exist_ok=False)
            for previous in existing:
                shutil.copy2(previous, history / previous.name)
        for tmp, dst in staged:
            os.replace(tmp, dst)
    finally:
        for tmp, _ in staged:
            tmp.unlink(missing_ok=True)
    return {"video": str(targets[0]), "original_subtitles": str(targets[1]),
            "reading_subtitles": str(targets[2])}
