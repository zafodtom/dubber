from __future__ import annotations

import json
import math
import os
import queue
import re
import struct
import shutil
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import uuid
import wave
from collections import deque
from functools import lru_cache
from pathlib import Path
from typing import Callable

from .models import DubbingSegment

LogFn = Callable[[str], None]


class MediaError(RuntimeError):
    pass


def ffmpeg_exe() -> str:
    """Return the bundled LGPL shared FFmpeg for frozen builds.

    Source checkouts may still use imageio-ffmpeg for local development, but a
    frozen distribution must never fall back to its bundled binary because that
    package's binary is GPL-licensed.
    """
    override = os.environ.get("DUBBER_FFMPEG_EXE")
    root = Path(sys.executable).resolve().parent if getattr(sys, "frozen", False) else Path(__file__).resolve().parent.parent
    candidates = [
        Path(override) if override else None,
        root / "_internal" / "ffmpeg" / "ffmpeg.exe",
        root / "ffmpeg" / "ffmpeg.exe",
        root / "ffmpeg.exe",
    ]
    for candidate in candidates:
        if candidate and candidate.is_file():
            return str(candidate)
    if getattr(sys, "frozen", False):
        raise MediaError(
            "Přibalený LGPL FFmpeg nebyl nalezen. Instalace je neúplná; "
            "nainstalujte DUBBER znovu."
        )
    exe = shutil.which("ffmpeg")
    if not exe or not Path(exe).exists():
        raise MediaError("FFmpeg nebyl nalezen pro vývojové spuštění. Nastavte DUBBER_FFMPEG_EXE nebo PATH.")
    return exe


@lru_cache(maxsize=4)
def _filter_script_option(exe: str) -> str:
    """FFmpeg 8 removed -filter_complex_script; retain compatibility with older builds."""
    proc = subprocess.run([exe, "-hide_banner", "-h", "full"],
                          capture_output=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0, text=True, encoding="utf-8",
                          errors="replace", timeout=30)
    help_text = (proc.stdout or "") + (proc.stderr or "")
    return "-filter_complex_script" if re.search(r"(?m)^\s*-filter_complex_script\s", help_text) else "-/filter_complex"


def _run(args: list[str], timeout_seconds: int = 1800) -> None:
    cmd = [ffmpeg_exe(), "-hide_banner", "-nostdin", "-y", *args]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_seconds,
        )
    except subprocess.TimeoutExpired as exc:
        raise MediaError(
            f"FFmpeg se nedokončil do {timeout_seconds} s a byl ukončen."
        ) from exc

    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout or "")[-5000:]
        raise MediaError(f"FFmpeg skončil chybou:\n{tail}")


def _capture(args: list[str], timeout_seconds: int = 1800) -> tuple[str, str]:
    cmd = [ffmpeg_exe(), "-hide_banner", "-nostdin", "-y", *args]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_seconds,
        )
    except subprocess.TimeoutExpired as exc:
        raise MediaError(
            f"FFmpeg se nedokončil do {timeout_seconds} s a byl ukončen."
        ) from exc
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout or "")[-5000:]
        raise MediaError(f"FFmpeg skončil chybou:\n{tail}")
    return proc.stdout or "", proc.stderr or ""


def _run_live(
    args: list[str],
    *,
    log: LogFn | None,
    label: str,
    timeout_seconds: int = 1800,
) -> None:
    """Run FFmpeg and stream useful progress into the GUI log.

    FFmpeg progress is emitted as key=value lines on stdout. stderr is merged
    into the same pipe so warnings/errors are visible immediately as well.
    """
    log = log or (lambda _: None)
    cmd = [
        ffmpeg_exe(),
        "-hide_banner",
        "-nostdin",
        "-y",
        "-loglevel", "warning",
        "-stats_period", "1",
        "-progress", "pipe:1",
        *args,
    ]

    log(f"{label}: spouštím FFmpeg…")
    try:
        proc = subprocess.Popen(
            cmd,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
    except OSError as exc:
        raise MediaError(f"{label}: FFmpeg se nepodařilo spustit: {exc}") from exc

    q: queue.Queue[str | None] = queue.Queue()
    tail: deque[str] = deque(maxlen=120)

    def reader() -> None:
        assert proc.stdout is not None
        try:
            for raw in proc.stdout:
                q.put(raw.rstrip())
        finally:
            q.put(None)

    thread = threading.Thread(target=reader, daemon=True)
    thread.start()

    started = time.monotonic()
    state: dict[str, str] = {}
    reader_done = False
    last_progress_log = 0.0

    while True:
        if time.monotonic() - started > timeout_seconds:
            proc.kill()
            thread.join(timeout=2)
            raise MediaError(
                f"{label}: FFmpeg se nedokončil do {timeout_seconds} s a byl ukončen.\n"
                + "\n".join(tail)[-5000:]
            )

        try:
            line = q.get(timeout=0.25)
        except queue.Empty:
            line = "__NO_LINE__"

        if line is None:
            reader_done = True
        elif line != "__NO_LINE__" and line:
            tail.append(line)
            if "=" in line:
                key, value = line.split("=", 1)
                if key in {"out_time", "out_time_ms", "speed", "total_size", "progress"}:
                    state[key] = value
                    if key == "progress":
                        now = time.monotonic()
                        if now - last_progress_log >= 0.8 or value == "end":
                            out_time = state.get("out_time", "?")
                            speed = state.get("speed", "?")
                            total_size = state.get("total_size", "?")
                            log(f"{label}: čas {out_time} | rychlost {speed} | bajtů {total_size}")
                            last_progress_log = now
                else:
                    # Keep genuine FFmpeg warnings/errors visible.
                    if "error" in line.lower() or "warning" in line.lower():
                        log(f"{label}: {line}")
            else:
                log(f"{label}: {line}")

        rc = proc.poll()
        if rc is not None and reader_done:
            break

    thread.join(timeout=2)
    if proc.returncode != 0:
        raise MediaError(
            f"{label}: FFmpeg skončil chybou {proc.returncode}:\n"
            + "\n".join(tail)[-5000:]
        )

    log(f"{label}: FFmpeg dokončen.")


def source_video_duration(video: str | Path) -> float:
    """Read the source container duration without decoding the source video."""
    probe = subprocess.run(
        [ffmpeg_exe(), "-hide_banner", "-i", str(video)],
        capture_output=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0, text=True, encoding="utf-8", errors="replace",
        timeout=30,
    )
    match = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)",
                      probe.stderr or "")
    if not match:
        raise MediaError("Nelze zjistit délku původního videa.")
    hours, minutes, seconds = match.groups()
    return int(hours) * 3600 + int(minutes) * 60 + float(seconds)


def wav_duration(path: str | Path) -> float:
    with wave.open(str(path), "rb") as w:
        return w.getnframes() / float(w.getframerate())


def trim_edge_silence(src: str | Path, dst: str | Path) -> None:
    """Remove silence only from the beginning and end of a TTS clip."""
    start_trim = "silenceremove=start_periods=1:start_duration=0.04:start_threshold=-45dB"
    filt = f"{start_trim},areverse,{start_trim},areverse"
    _run(["-i", str(src), "-af", filt, "-c:a", "pcm_s16le", str(dst)])


def soften_xtts_tail(
    src: str | Path,
    dst: str | Path,
    *,
    tail_fade: float = 0.045,
) -> None:
    """Soften short XTTS decoder/vocoder tails without clipping the last word."""
    tail_fade = max(0.01, min(0.12, float(tail_fade)))
    filt = f"areverse,afade=t=in:d={tail_fade:.3f},areverse"
    _run(["-i", str(src), "-af", filt, "-c:a", "pcm_s16le", str(dst)])


def polish_xtts_audio(
    src: str | Path,
    dst: str | Path,
    *,
    pause_trigger: float = 0.28,
    pause_keep: float = 0.12,
    threshold_db: float = -50.0,
) -> None:
    """Tighten only pathological internal XTTS pauses.

    Tail cleanup is handled separately so every XTTS take gets it, including
    takes that are shorter than the target subtitle window.
    """
    pause_trigger = max(0.18, min(1.0, float(pause_trigger)))
    pause_keep = max(0.05, min(pause_trigger, float(pause_keep)))
    filt = (
        "silenceremove="
        f"stop_periods=-1:stop_duration={pause_trigger:.3f}:"
        f"stop_threshold={threshold_db:.1f}dB:stop_silence={pause_keep:.3f}:detection=rms"
    )
    _run(["-i", str(src), "-af", filt, "-c:a", "pcm_s16le", str(dst)])


def natural_slowdown_factor(duration: float, available: float) -> float:
    """Gentle, bounded tempo reduction for an undersized Czech utterance.

    A full fit to a long subtitle window sounds artificial. At most 16 %
    slowdown is applied and remaining source pauses are handled separately.
    """
    if duration <= 0 or available <= 0 or duration >= available * 0.88:
        return 1.0
    return max(0.84, min(1.0, duration / (available * 0.88)))


def bounded_tempo_factor(duration: float, available: float, maximum: float) -> tuple[float, bool]:
    """Never demand an accelerated delivery beyond the user's quality cap."""
    if duration <= 0 or available <= 0 or maximum < 1.0:
        raise ValueError("Neplatné parametry časování.")
    required = duration / available
    return min(max(1.0, required), maximum), required > maximum


def change_tempo(src: str | Path, dst: str | Path, factor: float) -> None:
    factor = max(0.5, min(100.0, factor))
    _run(["-i", str(src), "-af", f"atempo={factor:.8f}", "-c:a", "pcm_s16le", str(dst)])


def extract_audio_window(
    source: str | Path,
    start: float,
    end: float,
    output_wav: str | Path,
) -> None:
    """Extract one source speech window as mono PCM 24 kHz."""
    duration = max(0.05, float(end) - float(start))
    _run([
        "-ss", f"{max(0.0, float(start)):.6f}",
        "-t", f"{duration:.6f}",
        "-i", str(source),
        "-vn", "-ac", "1", "-ar", "24000",
        "-c:a", "pcm_s16le",
        str(output_wav),
    ])


def _read_pcm16_mono(path: str | Path) -> tuple[int, list[int]]:
    with wave.open(str(path), "rb") as w:
        if w.getnchannels() != 1 or w.getsampwidth() != 2:
            raise MediaError(f"Interní analýza očekává mono PCM16 WAV: {path}")
        rate = w.getframerate()
        raw = w.readframes(w.getnframes())
    if not raw:
        return rate, []
    return rate, list(struct.unpack(f"<{len(raw) // 2}h", raw))


def _write_pcm16_mono(path: str | Path, rate: int, samples: list[int]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    clipped = [max(-32768, min(32767, int(v))) for v in samples]
    raw = struct.pack(f"<{len(clipped)}h", *clipped) if clipped else b""
    with wave.open(str(p), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(raw)


def _rms_dbfs(samples: list[int]) -> float:
    if not samples:
        return -120.0
    mean_square = sum(float(v) * float(v) for v in samples) / len(samples)
    if mean_square <= 1e-9:
        return -120.0
    rms = math.sqrt(mean_square)
    return 20.0 * math.log10(max(rms, 1e-9) / 32768.0)


def _frame_levels_db(path: str | Path, frame_ms: float = 10.0) -> tuple[int, list[int], int, list[float]]:
    rate, samples = _read_pcm16_mono(path)
    frame = max(1, int(rate * frame_ms / 1000.0))
    levels: list[float] = []
    for pos in range(0, len(samples), frame):
        levels.append(_rms_dbfs(samples[pos:pos + frame]))
    return rate, samples, frame, levels


def detect_xtts_tail_burst(
    wav_path: str | Path,
    *,
    frame_ms: float = 10.0,
) -> bool:
    """Flag an isolated, speech-level tail after a long quiet gap.

    This is a conservative heuristic, not speech recognition: a flagged take
    is a regeneration candidate, never automatically clipped.
    """
    rate, samples, frame, levels = _frame_levels_db(wav_path, frame_ms=frame_ms)
    if not samples or len(levels) < 35:
        return False
    frame_seconds = frame / rate
    last_frames = max(1, int(0.75 / frame_seconds))
    quiet_frames = max(1, int(0.18 / frame_seconds))
    burst_frames = max(1, int(0.08 / frame_seconds))
    # Relative threshold tolerates both quiet and loud voice profiles.
    speech_level = sorted(levels)[int(len(levels) * 0.80)]
    loud = max(-42.0, speech_level - 10.0)
    quiet = min(-48.0, loud - 14.0)
    start = max(quiet_frames, len(levels) - last_frames)
    for i in range(start, len(levels) - burst_frames + 1):
        if not all(v <= quiet for v in levels[i - quiet_frames:i]):
            continue
        if not all(v >= loud for v in levels[i:i + burst_frames]):
            continue
        # There must have been real speech BEFORE the suspicious gap.
        if any(v >= loud for v in levels[:i - quiet_frames]):
            return True
    return False


def _adaptive_threshold_db(levels: list[float]) -> float:
    useful = sorted(v for v in levels if math.isfinite(v))
    if not useful:
        return -45.0
    lo = useful[max(0, min(len(useful) - 1, int(len(useful) * 0.20)))]
    hi = useful[max(0, min(len(useful) - 1, int(len(useful) * 0.80)))]
    threshold = lo + 0.38 * (hi - lo)
    return max(-50.0, min(-24.0, threshold))


def detect_speech_onset(
    wav_path: str | Path,
    *,
    frame_ms: float = 10.0,
    min_speech_ms: float = 40.0,
) -> float | None:
    """Diagnostic only: first sustained speech-energy onset relative to WAV start.

    Uses the same adaptive speech-energy threshold as the existing pause
    analysis. The result is approximate and never changes the audio.
    """
    rate, samples, frame, levels = _frame_levels_db(wav_path, frame_ms=frame_ms)
    if not samples or not levels:
        return None
    threshold = max(-48.0, _adaptive_threshold_db(levels) - 3.0)
    consecutive = max(1, int(math.ceil(min_speech_ms / (frame * 1000.0 / rate))))
    for start in range(len(levels) - consecutive + 1):
        if all(level > threshold for level in levels[start:start + consecutive]):
            return start * frame / rate
    return None


def detect_pause_regions(
    wav_path: str | Path,
    *,
    min_pause: float = 0.035,
    frame_ms: float = 10.0,
) -> list[tuple[float, float]]:
    """Detect low-energy gaps with an adaptive threshold.

    This works for clean XTTS speech and also tolerates a modest background bed
    in the source audio by deriving the threshold from the local energy range.
    """
    rate, samples, frame, levels = _frame_levels_db(wav_path, frame_ms=frame_ms)
    if not samples or not levels:
        return []
    threshold = _adaptive_threshold_db(levels)
    min_frames = max(1, int(math.ceil(min_pause / (frame / rate))))
    regions: list[tuple[float, float]] = []
    start_i: int | None = None
    for i, level in enumerate(levels):
        quiet = level <= threshold
        if quiet and start_i is None:
            start_i = i
        if (not quiet or i == len(levels) - 1) and start_i is not None:
            end_i = i if not quiet else i + 1
            if end_i - start_i >= min_frames:
                start = start_i * frame / rate
                end = min(len(samples) / rate, end_i * frame / rate)
                regions.append((start, end))
            start_i = None
    return regions


def _compact_active_audio(src: str | Path, dst: str | Path) -> None:
    """Write only active frames for dialogue-level loudness comparison."""
    rate, samples, frame, levels = _frame_levels_db(src, frame_ms=20.0)
    if not samples or not levels:
        shutil.copy2(src, dst)
        return
    threshold = _adaptive_threshold_db(levels)
    keep: list[int] = []
    # Keep one frame of context around active frames so consonant edges survive.
    active = [level > threshold for level in levels]
    padded = active[:]
    for i, on in enumerate(active):
        if on:
            if i > 0:
                padded[i - 1] = True
            if i + 1 < len(padded):
                padded[i + 1] = True
    for i, on in enumerate(padded):
        if on:
            keep.extend(samples[i * frame:min(len(samples), (i + 1) * frame)])
    if len(keep) < int(rate * 0.20):
        shutil.copy2(src, dst)
    else:
        _write_pcm16_mono(dst, rate, keep)


def transfer_source_pause_rhythm(
    source: str | Path,
    start: float,
    end: float,
    dub_wav: str | Path,
    output_wav: str | Path,
    *,
    log: LogFn | None = None,
) -> dict[str, float]:
    """Expand only the local TTS pauses toward the pause profile of the source.

    Spoken samples are never time-stretched. The final duration therefore grows
    only by replacing existing low-energy gaps in the Czech take with longer
    silences derived from the source window.
    """
    log = log or (lambda _: None)
    target = max(0.05, float(end) - float(start))
    before = wav_duration(dub_wav)
    if before >= target * 0.97:
        shutil.copy2(dub_wav, output_wav)
        return {"before": before, "after": before, "source_pause": 0.0, "added_pause": 0.0}

    tmp = Path(tempfile.gettempdir()) / f"dubber_rhythm_{uuid.uuid4().hex[:8]}"
    tmp.mkdir(parents=True, exist_ok=True)
    source_wav = tmp / "source.wav"
    try:
        extract_audio_window(source, start, end, source_wav)
        # Only phrase-level pauses are eligible. Short low-energy gaps inside
        # words or normal Czech articulation must never be expanded, otherwise
        # the sentence starts to sound as if it is stuttering.
        source_pauses = [
            (a, b) for a, b in detect_pause_regions(source_wav, min_pause=0.180)
            if a > 0.08 and b < target - 0.08
        ]
        dub_pauses = [
            (a, b) for a, b in detect_pause_regions(dub_wav, min_pause=0.140)
            if a > 0.06 and b < before - 0.06
        ]
        source_pause_total = sum(b - a for a, b in source_pauses)
        current_pause_total = sum(b - a for a, b in dub_pauses)

        if not source_pauses or not dub_pauses or source_pause_total <= current_pause_total + 0.03:
            shutil.copy2(dub_wav, output_wav)
            return {
                "before": before,
                "after": before,
                "source_pause": source_pause_total,
                "added_pause": 0.0,
            }

        rate, samples = _read_pcm16_mono(dub_wav)
        speech_total = max(0.0, before - current_pause_total)
        # Reproduce the source pause budget, but never exceed the SRT window.
        # Never try to fill the whole SRT window with internal silence. Transfer
        # only part of the source pause budget; any remaining shortfall stays as
        # trailing silence after the Czech sentence.
        max_extra_total = min(1.20, max(0.0, target - before) * 0.50)
        desired_pause_total = min(
            source_pause_total,
            current_pause_total + max_extra_total,
        )
        desired_pause_total = max(current_pause_total, desired_pause_total)

        # Map source pause importance onto Czech pause positions by normalized
        # location. This preserves Czech speech chunks while borrowing the
        # original speaker's hesitation / phrase-break rhythm.
        source_centers = [((a + b) * 0.5 / target, b - a) for a, b in source_pauses]
        weights: list[float] = []
        for a, b in dub_pauses:
            center = (a + b) * 0.5 / max(before, 1e-6)
            _, duration = min(source_centers, key=lambda item: abs(item[0] - center))
            weights.append(max(0.02, duration))
        weight_sum = sum(weights) or float(len(weights))

        desired = [desired_pause_total * w / weight_sum for w in weights]
        # Avoid one pathological multi-second hole swallowing all extra time.
        # A single internal gap may grow only modestly. This preserves phrase
        # rhythm without creating multi-second holes between ordinary words.
        desired = [min((b - a) + 0.40, max(b - a, d)) for (a, b), d in zip(dub_pauses, desired)]
        desired_sum = sum(desired)
        if desired_sum < desired_pause_total:
            remaining = desired_pause_total - desired_sum
            room = [max(0.0, (b - a) + 0.40 - d) for (a, b), d in zip(dub_pauses, desired)]
            room_sum = sum(room)
            if room_sum > 0:
                desired = [d + remaining * r / room_sum for d, r in zip(desired, room)]

        output: list[int] = []
        cursor = 0
        for (a, b), pause_seconds in zip(dub_pauses, desired):
            a_i = max(cursor, min(len(samples), int(round(a * rate))))
            b_i = max(a_i, min(len(samples), int(round(b * rate))))
            original_pause = max(0.0, (b_i - a_i) / rate)
            extra_pause = max(0.0, pause_seconds - original_pause)

            # Preserve the original low-energy waveform completely. Inserting
            # extra silence in the middle of the detected pause avoids cutting
            # breath/noise/consonant tails at the pause boundaries.
            mid_i = a_i + (b_i - a_i) // 2
            output.extend(samples[cursor:mid_i])
            output.extend([0] * int(round(extra_pause * rate)))
            output.extend(samples[mid_i:b_i])
            cursor = b_i

        output.extend(samples[cursor:])
        _write_pcm16_mono(output_wav, rate, output)

        after = wav_duration(output_wav)
        added = max(0.0, after - before)
        log(
            f"  Rytmus originálu: pauzy zdroje {source_pause_total:.2f} s | "
            f"XTTS pauzy {current_pause_total:.2f} s | přidáno {added:.2f} s | "
            f"výsledek {after:.2f}/{target:.2f} s"
        )
        return {
            "before": before,
            "after": after,
            "source_pause": source_pause_total,
            "added_pause": added,
        }
    finally:
        safe_rmtree(tmp)



def extract_speech_windows(
    source: str | Path,
    segments: list[DubbingSegment],
    output_wav: str | Path,
    *,
    source_is_video: bool = False,
) -> None:
    """Concatenate only subtitle speech windows for objective loudness analysis."""
    windows = [s for s in segments if s.end > s.start]
    if not windows:
        raise MediaError("Nejsou k dispozici žádná SRT řečová okna pro analýzu hlasitosti.")

    filters: list[str] = []
    labels: list[str] = []
    split_labels = "".join(f"[src{i}]" for i in range(len(windows)))
    filters.append(f"[0:a:0]asplit={len(windows)}{split_labels}")
    for i, seg in enumerate(windows):
        label = f"w{i}"
        filters.append(
            f"[src{i}]atrim=start={seg.start:.6f}:end={seg.end:.6f},"
            f"asetpts=PTS-STARTPTS[{label}]"
        )
        labels.append(f"[{label}]")
    filters.append(f"{''.join(labels)}concat=n={len(labels)}:v=0:a=1[out]")

    script = Path(tempfile.gettempdir()) / f"dubber_windows_{uuid.uuid4().hex[:8]}.txt"
    script.write_text(";".join(filters), encoding="utf-8")
    try:
        _run([
            "-i", str(source),
            _filter_script_option(ffmpeg_exe()), str(script),
            "-map", "[out]",
            "-ac", "1",
            "-ar", "24000",
            "-c:a", "pcm_s16le",
            str(output_wav),
        ])
    finally:
        script.unlink(missing_ok=True)


def measure_integrated_lufs(audio: str | Path) -> float:
    """Measure EBU-style integrated loudness using FFmpeg loudnorm analysis."""
    _, stderr = _capture([
        "-i", str(audio),
        "-af", "loudnorm=I=-23:LRA=11:TP=-1.5:print_format=json",
        "-f", "null", "-",
    ])
    matches = re.findall(r"\{[\s\S]*?\}", stderr)
    for raw in reversed(matches):
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            continue
        value = data.get("input_i")
        try:
            measured = float(value)
        except (TypeError, ValueError):
            continue
        if measured > -90:
            return measured
    raise MediaError("FFmpeg nedokázal změřit integrovanou hlasitost (LUFS).")


def match_dub_loudness_to_original(
    video: str | Path,
    dub_wav: str | Path,
    segments: list[DubbingSegment],
    output_wav: str | Path,
    *,
    offset_lu: float = 0.0,
    max_adjust_db: float = 6.0,
    log: LogFn | None = None,
) -> dict[str, float]:
    """Match Czech dialogue loudness to the original in the same SRT windows."""
    log = log or (lambda _: None)
    tmp = Path(tempfile.gettempdir()) / f"dubber_loudness_{uuid.uuid4().hex[:8]}"
    tmp.mkdir(parents=True, exist_ok=True)
    original_windows = tmp / "original.wav"
    dub_windows = tmp / "dub.wav"
    original_active = tmp / "original_active.wav"
    dub_active = tmp / "dub_active.wav"
    try:
        extract_speech_windows(video, segments, original_windows, source_is_video=True)
        extract_speech_windows(dub_wav, segments, dub_windows)
        _compact_active_audio(original_windows, original_active)
        _compact_active_audio(dub_windows, dub_active)
        original_lufs = measure_integrated_lufs(original_active)
        dub_lufs = measure_integrated_lufs(dub_active)
        target_lufs = original_lufs + float(offset_lu)
        requested_gain = target_lufs - dub_lufs
        gain_db = max(-max_adjust_db, min(max_adjust_db, requested_gain))

        log(
            f"LUFS aktivní řeči: originál {original_lufs:.1f} | CZ {dub_lufs:.1f} | "
            f"požadavek {requested_gain:+.1f} dB | použitá korekce {gain_db:+.1f} dB "
            f"(limit ±{max_adjust_db:.1f} dB)"
        )
        _run([
            "-i", str(dub_wav),
            "-af", f"volume={gain_db:.4f}dB,alimiter=limit=0.891251",
            "-c:a", "pcm_s16le",
            str(output_wav),
        ])
        return {
            "original_dialogue_lufs": original_lufs,
            "dub_dialogue_lufs_before": dub_lufs,
            "target_lufs": target_lufs,
            "gain_db": gain_db,
        }
    finally:
        safe_rmtree(tmp)


def build_mixed_track(
    video: str | Path,
    dub_wav: str | Path,
    segments: list[DubbingSegment],
    output_wav: str | Path,
    *,
    original_duck_db: float = -20.0,
    dub_gain_db: float = 3.0,
    log: LogFn | None = None,
) -> None:
    """Create a deterministic background mix from the SRT speech windows.

    During every source speech window the whole original track is attenuated by
    original_duck_db. Outside those windows the original is untouched. Czech
    speech is mixed above it with dub_gain_db. This is intentionally stronger
    than sidechain-only ducking so the original dialogue cannot compete with CZ.
    """
    log = log or (lambda _: None)
    active = [s for s in segments if s.end > s.start]
    if not active:
        raise MediaError("Pro kombinovaný mix nejsou k dispozici žádná řečová SRT okna.")

    duck_linear = 10.0 ** (float(original_duck_db) / 20.0)
    dub_linear = 10.0 ** (float(dub_gain_db) / 20.0)
    # Union overlapping windows so ducking is never applied twice.
    windows = []
    for start, end in sorted((max(0.0, s.start), max(s.start, s.end)) for s in active):
        if windows and start <= windows[-1][1]:
            windows[-1] = (windows[-1][0], max(end, windows[-1][1]))
        else:
            windows.append((start, end))
    # Bound expression depth; one serial volume filter per disjoint group.
    # A balanced or chunked graph also avoids Windows command-line limits
    # when passed via a filter-script file.
    groups = [windows[i:i+24] for i in range(0, len(windows), 24)]
    filters = []
    previous = "[0:a:0]"
    for i, group in enumerate(groups):
        expr = "+".join(f"between(t,{start:.6f},{end:.6f})" for start, end in group)
        label = f"[duck{i}]"
        filters.append(f"{previous}volume={duck_linear:.8f}:enable='{expr}'{label}")
        previous = label
    filters.extend([
        f"[1:a:0]volume={dub_linear:.8f}[dubmix]",
        f"{previous}[dubmix]amix=inputs=2:duration=first:normalize=0,alimiter=limit=0.891251[mix]",
    ])
    log(
        f"MIX: {len(windows)} sjednocených řečových oken, {len(groups)} skupin. "
        f"Originál {original_duck_db:+.1f} dB v řeči, CZ {dub_gain_db:+.1f} dB."
    )
    script = Path(tempfile.gettempdir()) / f"dubber_mix_{uuid.uuid4().hex[:8]}.txt"
    script.write_text(";".join(filters), encoding="utf-8")
    try:
        _run_live([
            "-i", str(video), "-i", str(dub_wav),
            _filter_script_option(ffmpeg_exe()), str(script),
            "-map", "[mix]", "-ac", "2", "-ar", "48000",
            "-c:a", "pcm_s16le", str(output_wav),
        ], log=log, label="MIX")
    finally:
        script.unlink(missing_ok=True)


def mux_video_mixed(
    video: str | Path,
    mixed_wav: str | Path,
    output: str | Path,
    log: LogFn | None = None,
    timeout_seconds: int = 1800,
) -> None:
    """Create a video with one ready-to-listen Czech mixed soundtrack."""
    _run_live([
        "-i", str(video),
        "-i", str(mixed_wav),
        "-map", "0:v:0",
        "-map", "1:a:0",
        "-map_metadata", "0",
        "-c:v", "copy",
        "-c:a", "aac", "-b:a", "192k",
        "-metadata:s:a:0", "language=ces",
        "-metadata:s:a:0", "handler_name=Český mix",
        "-disposition:a:0", "default",
        str(output),
    ], log=log, label="CZ-mix MUX", timeout_seconds=timeout_seconds)


def plan_dub_timing(
    starts: list[float],
    durations: list[float],
    *,
    max_shift: float = 0.25,
    max_tempo: float = 1.08,
    end_cap: float | None = None,
) -> tuple[list[float], list[float], list[str]]:
    """Resolve neighbouring voice overlaps without cutting samples.

    Small overlaps are shared between the two starts. Larger ones may
    accelerate the earlier clip by up to max_tempo. Any remainder is moved
    forward and reported as a conspicuous sync warning.
    """
    if len(starts) != len(durations):
        raise ValueError("Nesouhlasí počty začátků a délek replik.")
    if any(d <= 0 for d in durations):
        raise ValueError("Délka repliky musí být kladná.")
    if max_shift < 0 or max_tempo < 1:
        raise ValueError("Neplatné limity korekce.")
    original = [float(x) for x in starts]
    positions = original.copy()
    factors = [1.0] * len(starts)
    warnings: list[str] = []
    if end_cap is not None and len(starts) >= 2:
        # The final pair may borrow a REAL quiet gap preceding it. This is
        # deliberately separate from the ±0.25 s adjustment of ordinary lines:
        # a long unspoken lead-in can save the ending without clipping words.
        tail_guard = 0.02
        last = len(starts) - 1
        latest_last = max(0.0, end_cap - durations[last])
        if 0 < original[last] - latest_last <= 1.10:
            candidate_previous = min(
                original[last - 1],
                latest_last - durations[last - 1] - tail_guard,
            )
            previous_boundary = (
                original[last - 2] + durations[last - 2] + tail_guard
                if last >= 2 else 0.0
            )
            earliest_previous = max(
                0.0, original[last - 1] - 1.10, previous_boundary
            )
            if candidate_previous >= earliest_previous:
                positions[last - 1] = candidate_previous
                positions[last] = latest_last
                warnings.append(
                    f"Konec videa: poslední dvě repliky posunuty v rámci "
                    f"skutečné předchozí pauzy; bez ořezu řeči."
                )
    for i in range(1, len(starts)):
        previous_end = positions[i - 1] + durations[i - 1] / factors[i - 1]
        overlap = previous_end - positions[i]
        if overlap <= 0:
            continue
        # Tiny guard against millisecond rounding in FFmpeg adelay/atempo.
        overlap += 0.015

        # The previous voice can move earlier only into genuinely free space.
        earliest = max(0.0, original[i - 1] - max_shift)
        if i > 1:
            earliest = max(
                earliest,
                positions[i - 2] + durations[i - 2] / factors[i - 2],
            )
        earlier = min(overlap / 2, max(0.0, positions[i - 1] - earliest))
        positions[i - 1] -= earlier
        remaining = overlap - earlier

        later = min(remaining, max_shift)
        if end_cap is not None and i == len(starts) - 1:
            # Do not create new audio overflow by pushing the final line
            # beyond the original picture. Accept/report an overlap instead.
            latest_safe_start = max(0.0, end_cap - durations[i])
            later = min(later, max(0.0, latest_safe_start - positions[i]))
        positions[i] += later
        remaining -= later

        if remaining > 0.0001 and max_tempo > 1:
            current_duration = durations[i - 1] / factors[i - 1]
            target_duration = max(current_duration / max_tempo, current_duration - remaining)
            revised_factor = durations[i - 1] / target_duration
            gained = current_duration - target_duration
            factors[i - 1] = revised_factor
            remaining = max(0.0, remaining - gained)

        # Keep every onset close to its ORIGINAL subtitle, not to a shifted
        # predecessor. Unsolvable collisions may overlap, but never cascade
        # into minutes of audio drift or silently truncate speech.
        if remaining > 0.001:
            warnings.append(
                f"POZOR – Kolize {i}/{i+1}: nevyřešený překryv "
                f"{remaining:.2f} s (původně {overlap:.2f} s). "
                "Posun další repliky je omezen; upravte text nebo přegenerujte hlas."
            )
        else:
            warnings.append(
                f"Kolize {i}/{i+1}: překryv {overlap:.2f} s vyřešen "
                f"posunem a tempem {factors[i-1]:.3f}×."
            )
    return positions, factors, warnings


def _clip_mean_volume_db(path: str | Path) -> float | None:
    """Measure an individual spoken take; avoid changing cached audio."""
    _, stderr = _capture(["-i", str(path), "-af", "volumedetect", "-f", "null", "-"])
    match = re.search(r"mean_volume:\s*(-?[\d.]+) dB", stderr)
    return float(match.group(1)) if match else None


def relative_dialogue_gains(levels: list[float | None], max_db: float = 4.0) -> list[float]:
    """Conservative per-take correction around the batch median."""
    valid = [value for value in levels if value is not None and math.isfinite(value)]
    if not valid:
        return [0.0] * len(levels)
    reference = statistics.median(valid)
    return [
        max(-max_db, min(max_db, reference - level))
        if level is not None and math.isfinite(level) else 0.0
        for level in levels
    ]


def build_dub_track(segments: list[DubbingSegment], output_wav: str | Path, log: LogFn | None = None, *, normalize_segments: bool = False, source_end: float | None = None, planner_max_tempo: float = 1.08) -> None:
    active = [s for s in segments if s.audio_path and Path(s.audio_path).exists()]
    if not active:
        raise MediaError("Není k dispozici žádný vygenerovaný zvuk.")

    # Sort for collision checks even if the source project was reordered.
    active.sort(key=lambda seg: (seg.start, seg.id))
    positions, factors, warnings = plan_dub_timing(
        [seg.start for seg in active],
        [wav_duration(seg.audio_path) for seg in active],
        end_cap=source_end,
        max_tempo=planner_max_tempo,
    )
    if log:
        for warning in warnings:
            log("Časová kolize dabingu: " + warning)

    gains = [0.0] * len(active)
    if normalize_segments:
        measured: list[float | None] = []
        for seg in active:
            try:
                measured.append(_clip_mean_volume_db(seg.audio_path))
            except (MediaError, OSError):
                measured.append(None)
        gains = relative_dialogue_gains(measured)
        if log:
            adjusted = sum(abs(gain) > 0.25 for gain in gains)
            log(f"MOSS: vyrovnání hlasitosti jednotlivých replik – upraveno {adjusted}/{len(active)}, limit ±4 dB.")

    # Keep CreateProcess command lines bounded, including long project paths.
    # Intermediate float WAVs avoid clipping overlapping voices before the final mix.
    def mix_group(items, target, final=False):
        args = []
        filters = []
        labels = []
        for i, (path, position, factor, gain) in enumerate(items):
            args.extend(["-i", str(path)])
            tempo = f"atempo={factor:.8f}," if factor > 1.00001 else ""
            volume = f"volume={gain:.4f}dB," if abs(gain) > .01 else ""
            delay = max(0, round(position * 1000))
            label = f"[a{i}]"
            filters.append(f"[{i}:a]{tempo}{volume}adelay={delay}:all=1{label}")
            labels.append(label)
        filters.append(f"{''.join(labels)}amix=inputs={len(labels)}:duration=longest:normalize=0[dub]")
        script = target.with_suffix(".txt")
        script.write_text(";".join(filters), encoding="utf-8")
        try:
            _run([*args, _filter_script_option(ffmpeg_exe()), str(script),
                  "-map", "[dub]", "-c:a", "pcm_s16le" if final else "pcm_f32le",
                  str(target)])
        finally:
            script.unlink(missing_ok=True)

    def partition(items):
        group = []
        for item in items:
            candidate = group + [item]
            # Conservative margin below Windows' 32767 UTF-16 code-unit limit.
            command = subprocess.list2cmdline(
                [str(x) for row in candidate for x in ("-i", row[0])])
            if group and (len(candidate) > 32 or len(command.encode("utf-16-le")) // 2 > 20000):
                yield group
                group = [item]
            else:
                group = candidate
        if group:
            yield group

    target = Path(output_wav)
    items = [(seg.audio_path, pos, factor, gain)
             for seg, pos, factor, gain in zip(active, positions, factors, gains)]
    with tempfile.TemporaryDirectory(prefix="dubber_dub_") as folder:
        root = Path(folder)
        level = 0
        while True:
            groups = list(partition(items))
            if len(groups) == 1:
                mix_group(groups[0], target, final=True)
                break
            if log:
                log(f"Dabing: sestavuji {len(items)} vstupů v {len(groups)} dávkách (úroveň {level+1}).")
            merged = []
            for i, group in enumerate(groups):
                # Work relative to the first millisecond of each group to
                # avoid writing the entire preceding silence into every WAV.
                offset_ms = min(max(0, round(row[1]*1000)) for row in group)
                relative = [(p, (max(0, round(t*1000))-offset_ms)/1000, f, g)
                            for p,t,f,g in group]
                part = root / f"level_{level}_{i}.wav"
                mix_group(relative, part)
                merged.append((part, offset_ms/1000, 1.0, 0.0))
            if level:
                for path, *_ in items:
                    Path(path).unlink(missing_ok=True)
            items = merged
            level += 1


def mux_video_dual_audio(
    video: str | Path,
    dub_wav: str | Path,
    output: str | Path,
    log: LogFn | None = None,
    timeout_seconds: int = 1800,
) -> None:
    """Create MP4 with original audio track 1 and Czech dub track 2.

    All inputs are finite. Do NOT use apad here: apad creates infinite audio
    streams and previously caused FFmpeg to hang indefinitely with -shortest.
    """
    video = Path(video)
    dub_wav = Path(dub_wav)
    output = Path(output)

    log = log or (lambda _: None)
    log(f"MUX: video = {video}")
    log(f"MUX: česká WAV = {dub_wav} ({dub_wav.stat().st_size / 1024 / 1024:.1f} MB)")
    log("MUX: mapování: video copy | Audio 1 Original -> AAC | Audio 2 Český dabing -> AAC")

    try:
        _run_live([
            "-i", str(video),
            "-i", str(dub_wav),
            "-map", "0:v:0",
            "-map", "0:a:0",
            "-map", "1:a:0",
            "-map_metadata", "0",
            "-c:v", "copy",
            "-c:a:0", "aac", "-b:a:0", "192k",
            "-c:a:1", "aac", "-b:a:1", "192k",
            "-metadata:s:a:0", "handler_name=Original",
            "-metadata:s:a:1", "language=ces",
            "-metadata:s:a:1", "handler_name=Český dabing",
            "-disposition:a:0", "default",
            "-disposition:a:1", "0",
            str(output),
        ], log=log, label="MUX", timeout_seconds=timeout_seconds)
    except MediaError as exc:
        msg = str(exc)
        if "matches no streams" in msg or "Stream map" in msg or "0:a:0" in msg:
            log("MUX: zdrojové video nemá použitelnou původní audio stopu; vytvářím CZ-only výstup.")
            mux_video_cz_only(video, dub_wav, output, log=log, timeout_seconds=timeout_seconds)
            return
        raise

    if not output.exists() or output.stat().st_size == 0:
        raise MediaError("MUX skončil bez chyby, ale výsledné MP4 nevzniklo nebo je prázdné.")
    log(f"MUX: hotový soubor má {output.stat().st_size / 1024 / 1024:.1f} MB")


def mux_video_three_audio(
    video: str | Path,
    dub_wav: str | Path,
    mixed_wav: str | Path,
    output: str | Path,
    log: LogFn | None = None,
    timeout_seconds: int = 1800,
) -> None:
    """Create MP4 audio order: Czech mix (default), Original, Czech dub."""
    video = Path(video)
    dub_wav = Path(dub_wav)
    mixed_wav = Path(mixed_wav)
    output = Path(output)
    log = log or (lambda _: None)

    source_length = source_video_duration(video)
    dub_length = wav_duration(dub_wav)
    if dub_length > source_length + 0.5:
        raise MediaError(
            f"Česká stopa přesahuje původní video o "
            f"{dub_length - source_length:.2f} s. "
            "Výstup se neprodlouží ani neusekne: zkontrolujte časování replik."
        )
    log(f"MUX: zdrojové video {source_length:.2f} s, dabing {dub_length:.2f} s")
    log(f"MUX: video = {video}")
    log(f"MUX: česká WAV = {dub_wav} ({dub_wav.stat().st_size / 1024 / 1024:.1f} MB)")
    log(f"MUX: mix WAV = {mixed_wav} ({mixed_wav.stat().st_size / 1024 / 1024:.1f} MB)")
    log(
        "MUX: mapování: Audio 1 Český mix (default) | Audio 2 Original | "
        "Audio 3 Český dabing"
    )

    _run_live([
        "-i", str(video),
        "-i", str(dub_wav),
        "-i", str(mixed_wav),
        "-t", f"{source_length:.3f}",
        "-map", "0:v:0",
        "-map", "2:a:0",
        "-map", "0:a:0",
        "-map", "1:a:0",
        "-map_metadata", "0",
        "-c:v", "copy",
        "-c:a:0", "aac", "-b:a:0", "192k",
        "-c:a:1", "aac", "-b:a:1", "192k",
        "-c:a:2", "aac", "-b:a:2", "192k",
        "-metadata:s:a:0", "language=ces",
        "-metadata:s:a:0", "handler_name=Český mix",
        "-metadata:s:a:1", "handler_name=Original",
        "-metadata:s:a:2", "language=ces",
        "-metadata:s:a:2", "handler_name=Český dabing",
        "-disposition:a:0", "default",
        "-disposition:a:1", "0",
        "-disposition:a:2", "0",
        str(output),
    ], log=log, label="MUX", timeout_seconds=timeout_seconds)

    if not output.exists() or output.stat().st_size == 0:
        raise MediaError("MUX skončil bez chyby, ale výsledné MP4 nevzniklo nebo je prázdné.")
    log(f"MUX: hotový soubor má {output.stat().st_size / 1024 / 1024:.1f} MB")


def mux_video_cz_only(
    video: str | Path,
    dub_wav: str | Path,
    output: str | Path,
    log: LogFn | None = None,
    timeout_seconds: int = 1800,
) -> None:
    """Create Czech-only MP4 without re-encoding the video stream."""
    _run_live([
        "-i", str(video),
        "-i", str(dub_wav),
        "-map", "0:v:0",
        "-map", "1:a:0",
        "-c:v", "copy",
        "-c:a", "aac", "-b:a", "192k",
        "-metadata:s:a:0", "language=ces",
        "-metadata:s:a:0", "handler_name=Český dabing",
        "-disposition:a:0", "default",
        str(output),
    ], log=log, label="CZ-only MUX", timeout_seconds=timeout_seconds)


def safe_rmtree(path: str | Path) -> None:
    p = Path(path)
    if p.exists():
        shutil.rmtree(p, ignore_errors=True)
