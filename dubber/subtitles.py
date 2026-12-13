from __future__ import annotations

import re
from dataclasses import dataclass
from html import unescape
from pathlib import Path
from docx import Document

from .models import SubtitleCue, DubbingSegment, ts_to_seconds

_TIME_RE = re.compile(r"(?P<a>\d{2}:\d{2}:\d{2}[,.]\d{3})\s*-->\s*(?P<b>\d{2}:\d{2}:\d{2}[,.]\d{3})")
_SENTENCE_END_RE = re.compile(r"[.!?…][\"')\]]?$")
# The explicit labels in Descript exports occur only when the speaker changes.
# Limit the pattern to an initial standalone label, not arbitrary dialogue text.
_DESCRIPT_SPEAKER_RE = re.compile(r"^(?P<speaker>[\w][\w .'-]{0,48}):\s+(?P<text>.+)$", re.UNICODE)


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


def parse_descript_srt(path: str | Path) -> list[SubtitleCue]:
    """Optional SRT fallback with Descript's speaker-turn markers.

    Unlike Czech SRT, imported English speaker-labeled text may carry
    role prefixes which must not be sent to TTS.
    """
    cues = parse_srt(path)
    speaker = ""
    for cue in cues:
        found = _DESCRIPT_SPEAKER_RE.match(cue.text)
        if found:
            speaker = found.group("speaker").strip()
            cue.text = found.group("text")
        cue.speaker = speaker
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
            source_text=source, draft_czech=draft, speaker=buf[0].speaker,
        ))
        buf.clear()

    for i, cue in enumerate(en_cues):
        if buf and (cue.start - buf[-1].end >= hard_pause
                    or cue.speaker != buf[-1].speaker):
            flush()

        buf.append(cue)
        span = buf[-1].end - buf[0].start
        next_cue = en_cues[i + 1] if i + 1 < len(en_cues) else None
        next_gap = (next_cue.start - cue.end) if next_cue else 999.0
        sentence_end = bool(_SENTENCE_END_RE.search(cue.text.rstrip()))

        if next_cue is None:
            flush()
        elif next_gap >= hard_pause or next_cue.speaker != cue.speaker:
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


_VTT_INLINE_RE = re.compile(r"<(\d{2}:\d{2}:\d{2}\.\d{3})>")
_VTT_TAG_RE = re.compile(r"</?[^>]+>")
_VTT_SENTENCE_BREAK = re.compile(r"[.!?,;:][\"')\]]?$")


@dataclass(frozen=True)
class TimedChunk:
    """Text between consecutive WebVTT karaoke timestamps, with its time span."""
    cue_index: int
    start: float
    end: float
    text: str


def parse_descript_vtt(path: str | Path) -> tuple[list[SubtitleCue], list[TimedChunk]]:
    """Read Descript WebVTT with inline word timing; never expose tags as speech."""
    raw = read_text_file(path).replace("\r\n", "\n")
    if not raw.lstrip("\ufeff \n").startswith("WEBVTT"):
        raise ValueError("Soubor neobsahuje platnou hlavičku WEBVTT.")
    cues: list[SubtitleCue] = []
    chunks: list[TimedChunk] = []
    current_speaker = ""
    for block in re.split(r"\n\s*\n", raw.strip()):
        lines = [line.strip() for line in block.splitlines() if line.strip()]
        if not lines or lines[0] in {"WEBVTT", "NOTE"} or lines[0].startswith(("NOTE ", "STYLE", "REGION")):
            continue
        time_i = next((i for i, line in enumerate(lines) if _TIME_RE.search(line)), None)
        if time_i is None:
            continue
        match = _TIME_RE.search(lines[time_i])
        assert match is not None
        start, end = ts_to_seconds(match.group("a")), ts_to_seconds(match.group("b"))
        if end <= start:
            raise ValueError(f"VTT obsahuje neplatný časový úsek {start:.3f}–{end:.3f}.")
        payload = " ".join(lines[time_i + 1:])
        parts = _VTT_INLINE_RE.split(payload)
        # A speaker label belongs to metadata, not to synthesized speech.
        # Preserve timing, including for karaoke-style word timestamps.
        match_speaker = _DESCRIPT_SPEAKER_RE.match(parts[0])
        if match_speaker:
            current_speaker = match_speaker.group("speaker").strip()
            parts[0] = match_speaker.group("text")
        cursor = start
        texts: list[str] = []
        cue_index = len(cues)
        for pos in range(0, len(parts), 2):
            text = unescape(_VTT_TAG_RE.sub("", parts[pos])).strip()
            next_time = ts_to_seconds(parts[pos + 1]) if pos + 1 < len(parts) else end
            if next_time < cursor - 0.001 or next_time > end + 0.001:
                raise ValueError("VTT obsahuje časovou značku mimo pořadí nebo mimo titulek.")
            if text:
                texts.append(text)
                chunks.append(TimedChunk(cue_index, cursor, next_time, text))
            cursor = next_time
        clean = " ".join(texts).strip()
        if clean:
            cues.append(SubtitleCue(len(cues) + 1, start, end, clean, current_speaker))
        # Empty cues contribute no segments.
    if not cues:
        raise ValueError("VTT neobsahuje žádné použitelné titulky.")
    return cues, chunks


def build_descript_vtt_segments(
    cues: list[SubtitleCue],
    chunks: list[TimedChunk],
    *, merge_display_cues: bool = True,
) -> list[DubbingSegment]:
    """Build speech units across display cue boundaries using VTT timing.

    Keep deliberate within-cue splits; join an unfinished sentence to the
    next nearby cue of the same speaker. Never cross a long gap or voice change.
    Without word timestamps, individual cue boundaries are the finest timing.
    """
    by_cue: dict[int, list[TimedChunk]] = {}
    for chunk in chunks:
        by_cue.setdefault(chunk.cue_index, []).append(chunk)
    segments: list[DubbingSegment] = []
    previous_cue_index = -1

    def append_segment(start: float, end: float, parts: list[str]) -> None:
        nonlocal previous_cue_index
        value = " ".join(parts).strip()
        if value and end > start:
            # Merge only across successive display cues, not deliberate
            # internal splits. Keep original outer timestamps verbatim.
            if merge_display_cues and segments and previous_cue_index == cue_index - 1:
                last = segments[-1]
                gap = start - last.end
                if (last.speaker == cue.speaker and 0 <= gap <= 0.65
                        and end - last.start <= 16.0
                        and not _SENTENCE_END_RE.search(last.source_text.rstrip())):
                    last.source_text += " " + value
                    last.end = end
                    previous_cue_index = cue_index
                    return
            segments.append(DubbingSegment(
                id=f"{len(segments):03d}",
                start=start,
                end=end,
                source_text=value,
                speaker=cue.speaker,
            ))
            previous_cue_index = cue_index

    for cue_index, cue in enumerate(cues):
        words = by_cue.get(cue_index, [])
        if not words:
            append_segment(cue.start, cue.end, [cue.text])
            continue
        pending: list[str] = []
        segment_start = cue.start
        for word_index, word in enumerate(words):
            pending.append(word.text)
            span = word.end - segment_start
            remaining = cue.end - word.end
            punct = bool(_VTT_SENTENCE_BREAK.search(word.text))
            # The duration of a punctuated final word may include a real pause.
            natural_pause = punct and word.end - word.start >= 0.65
            long_phrase = span >= 10.0
            should_split = (
                remaining >= 1.50
                and span >= 2.0
                and ((natural_pause and span >= 3.0) or long_phrase)
                and word_index < len(words) - 1
            )
            if should_split:
                append_segment(segment_start, word.end, pending)
                segment_start = word.end
                pending = []
        append_segment(segment_start, cue.end, pending)
    return segments


def vtt_boundary_diagnostics(cues: list[SubtitleCue]) -> str:
    """Summarize why adjacent VTT display blocks cannot be joined.

    Counts use the current merge criteria, without exposing dialogue content.
    A longer accumulated segment may still prevent an otherwise eligible merge.
    """
    counts = dict(speaker=0, overlap=0, pause=0, punctuation=0, duration=0, eligible=0)
    for left, right in zip(cues, cues[1:]):
        gap = right.start-left.end
        if left.speaker != right.speaker:
            counts["speaker"] += 1
        elif gap < 0:
            counts["overlap"] += 1
        elif gap > 0.65:
            counts["pause"] += 1
        elif _SENTENCE_END_RE.search(left.text.rstrip()):
            counts["punctuation"] += 1
        elif right.end-left.start > 16.0:
            counts["duration"] += 1
        else:
            counts["eligible"] += 1
    return (
        f"VTT hranice: změna mluvčího {counts['speaker']}; "
        f"překryv {counts['overlap']}; mezera > 0,65 s {counts['pause']}; "
        f"konec věty {counts['punctuation']}; délka > 16 s {counts['duration']}; "
        f"kandidáti ke spojení {counts['eligible']}."
    )


def group_short_speech_units(segments: list[DubbingSegment]) -> list[DubbingSegment]:
    """Group neighboring prepared units without modifying alignment checkpoints.

    Only join matching speakers/profiles across gaps <= 0.65 s; aim for
    roughly 6 s, cap merged groups at 10 s. Input intervals remain authoritative.
    """
    from dataclasses import replace
    result: list[DubbingSegment] = []
    for seg in segments:
        if result:
            last = result[-1]
            gap = seg.start - last.end
            if (last.speaker == seg.speaker and last.voice_profile == seg.voice_profile
                    and last.locked_text == seg.locked_text
                    and 0 <= gap <= 0.65
                    and last.end-last.start < 6.0
                    and seg.end-last.start <= 10.0):
                last.end = seg.end
                for field in ("source_text", "draft_czech", "czech_text"):
                    setattr(last, field, " ".join(
                        value.strip() for value in (getattr(last, field), getattr(seg, field))
                        if value.strip()))
                if seg.timing_warning and seg.timing_warning not in last.timing_warning:
                    last.timing_warning = " ".join(filter(None, (last.timing_warning,
                                                               seg.timing_warning)))
                continue
        result.append(replace(seg, id=f"{len(result):03d}"))
    return result
