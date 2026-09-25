from __future__ import annotations

import re
from pathlib import Path
from docx import Document

from .models import SubtitleCue, DubbingSegment, ts_to_seconds

_TIME_RE = re.compile(r"(?P<a>\d{2}:\d{2}:\d{2}[,.]\d{3})\s*-->\s*(?P<b>\d{2}:\d{2}:\d{2}[,.]\d{3})")
_SENTENCE_END_RE = re.compile(r"[.!?…][\"')\]]?$")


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
    result: list[str] = []
    for part in parts:
        if not result or part != result[-1]:
            result.append(part)
    return " ".join(result)


def build_exact_czech_segments(
    cz_cues: list[SubtitleCue],
    en_cues: list[SubtitleCue] | None = None,
) -> list[DubbingSegment]:
    """Use Czech SRT as the authoritative dubbing script.

    Each Czech subtitle cue becomes one TTS segment. Its text and timing are not
    rewritten by the language model. English subtitles are used only as optional
    semantic context for voice-style analysis and project inspection.
    """
    en_cues = en_cues or []
    segments: list[DubbingSegment] = []
    for cue in cz_cues:
        source = _overlap_text(cue.start, cue.end, en_cues)
        segments.append(DubbingSegment(
            id=f"{len(segments):03d}",
            start=cue.start,
            end=cue.end,
            source_text=source,
            draft_czech=cue.text,
            czech_text=cue.text,
            locked_text=True,
        ))
    return segments


def build_groups(en_cues: list[SubtitleCue], cz_cues: list[SubtitleCue] | None = None) -> list[DubbingSegment]:
    """Build natural speech turns for automatic EN->CZ translation mode."""
    cz_cues = cz_cues or []
    groups: list[DubbingSegment] = []
    buf: list[SubtitleCue] = []

    target_min = 6.0
    soft_max = 12.0
    hard_max = 16.0
    hard_pause = 1.55
    soft_pause = 0.55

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

    for i, cue in enumerate(en_cues):
        if buf and cue.start - buf[-1].end >= hard_pause:
            flush()

        buf.append(cue)
        span = buf[-1].end - buf[0].start
        next_cue = en_cues[i + 1] if i + 1 < len(en_cues) else None
        next_gap = (next_cue.start - cue.end) if next_cue else 999.0
        sentence_end = bool(_SENTENCE_END_RE.search(cue.text.rstrip()))

        if next_cue is None:
            flush()
        elif next_gap >= hard_pause:
            flush()
        elif span >= hard_max:
            flush()
        elif sentence_end and span >= soft_max:
            flush()
        elif sentence_end and span >= target_min and next_gap >= soft_pause:
            flush()

    flush()
    return groups


def write_srt(path: str | Path, segments: list[DubbingSegment]) -> None:
    from .models import seconds_to_ts
    lines: list[str] = []
    for i, s in enumerate(segments, 1):
        lines.extend([str(i), f"{seconds_to_ts(s.start)} --> {seconds_to_ts(s.end)}", s.czech_text, ""])
    Path(path).write_text("\n".join(lines), encoding="utf-8-sig")
