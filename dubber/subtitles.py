from __future__ import annotations

import re
from pathlib import Path
from docx import Document

from .models import SubtitleCue, DubbingSegment, ts_to_seconds

_TIME_RE = re.compile(r"(?P<a>\d{2}:\d{2}:\d{2}[,.]\d{3})\s*-->\s*(?P<b>\d{2}:\d{2}:\d{2}[,.]\d{3})")


def read_text_file(path: str | Path) -> str:
    p = Path(path)
    for enc in ("utf-8-sig", "utf-8", "cp1250", "latin-1"):
        try:
            return p.read_text(encoding=enc)
        except UnicodeDecodeError:
            continue
    return p.read_text(errors="replace")


def parse_srt(path: str | Path) -> list[SubtitleCue]:
    raw = read_text_file(path).replace("\r\n", "\n")
    blocks = re.split(r"\n\s*\n", raw.strip())
    cues: list[SubtitleCue] = []
    for block in blocks:
        lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        if not lines:
            continue
        time_i = next((i for i, ln in enumerate(lines) if _TIME_RE.search(ln)), None)
        if time_i is None:
            continue
        m = _TIME_RE.search(lines[time_i])
        if not m:
            continue
        text = " ".join(lines[time_i + 1:]).strip()
        if not text:
            continue
        try:
            idx = int(lines[0]) if time_i > 0 else len(cues) + 1
        except ValueError:
            idx = len(cues) + 1
        cues.append(SubtitleCue(idx, ts_to_seconds(m.group("a")), ts_to_seconds(m.group("b")), text))
    return cues


def read_transcript(path: str | Path | None) -> str:
    if not path:
        return ""
    p = Path(path)
    if not p.exists():
        return ""
    if p.suffix.lower() == ".docx":
        doc = Document(p)
        return "\n".join(x.text.strip() for x in doc.paragraphs if x.text.strip())
    return read_text_file(p)


def _overlap_text(start: float, end: float, cues: list[SubtitleCue]) -> str:
    parts: list[str] = []
    for cue in cues:
        overlap = min(end, cue.end) - max(start, cue.start)
        if overlap > 0.05:
            parts.append(cue.text)
    # Avoid repeated adjacent fragments.
    result: list[str] = []
    for part in parts:
        if not result or part != result[-1]:
            result.append(part)
    return " ".join(result)


def build_groups(en_cues: list[SubtitleCue], cz_cues: list[SubtitleCue] | None = None) -> list[DubbingSegment]:
    """Group subtitle fragments into speech-sized utterances.

    English timing is authoritative. We close a group after sentence punctuation,
    a larger pause, or when one utterance becomes too long.
    """
    cz_cues = cz_cues or []
    groups: list[DubbingSegment] = []
    buf: list[SubtitleCue] = []

    def flush() -> None:
        if not buf:
            return
        start, end = buf[0].start, buf[-1].end
        source = " ".join(c.text for c in buf).strip()
        draft = _overlap_text(start, end, cz_cues)
        groups.append(DubbingSegment(
            id=f"{len(groups):03d}", start=start, end=end,
            source_text=source, draft_czech=draft,
        ))
        buf.clear()

    for cue in en_cues:
        if buf:
            prev = buf[-1]
            gap = cue.start - prev.end
            span = cue.end - buf[0].start
            if gap >= 1.6 or span > 18.0:
                flush()
        buf.append(cue)
        text = cue.text.rstrip()
        span = cue.end - buf[0].start
        if re.search(r"[.!?…][\"')\]]?$", text) and span >= 1.0:
            flush()
    flush()
    return groups


def write_srt(path: str | Path, segments: list[DubbingSegment]) -> None:
    from .models import seconds_to_ts
    lines: list[str] = []
    for i, s in enumerate(segments, 1):
        lines.extend([str(i), f"{seconds_to_ts(s.start)} --> {seconds_to_ts(s.end)}", s.czech_text, ""])
    Path(path).write_text("\n".join(lines), encoding="utf-8-sig")
