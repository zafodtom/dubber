from __future__ import annotations

import json
import queue
import re
import shutil
import subprocess
import tempfile
import threading
import time
import uuid
import wave
from collections import deque
from pathlib import Path
from typing import Callable

import imageio_ffmpeg

from .models import DubbingSegment

LogFn = Callable[[str], None]


class MediaError(RuntimeError):
    pass


def ffmpeg_exe() -> str:
    exe = imageio_ffmpeg.get_ffmpeg_exe()
    if not exe or not Path(exe).exists():
        raise MediaError("FFmpeg nebyl nalezen. Znovu nainstalujte balíček imageio-ffmpeg.")
    return exe


def _run(args: list[str], timeout_seconds: int = 1800) -> None:
    cmd = [ffmpeg_exe(), "-hide_banner", "-nostdin", "-y", *args]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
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


def change_tempo(src: str | Path, dst: str | Path, factor: float) -> None:
    factor = max(0.5, min(100.0, factor))
    _run(["-i", str(src), "-af", f"atempo={factor:.8f}", "-c:a", "pcm_s16le", str(dst)])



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
            "-filter_complex_script", str(script),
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
    max_adjust_db: float = 18.0,
    log: LogFn | None = None,
) -> dict[str, float]:
    """Match Czech dialogue loudness to the original in the same SRT windows."""
    log = log or (lambda _: None)
    tmp = Path(tempfile.gettempdir()) / f"dubber_loudness_{uuid.uuid4().hex[:8]}"
    tmp.mkdir(parents=True, exist_ok=True)
    original_windows = tmp / "original.wav"
    dub_windows = tmp / "dub.wav"
    try:
        extract_speech_windows(video, segments, original_windows, source_is_video=True)
        extract_speech_windows(dub_wav, segments, dub_windows)
        original_lufs = measure_integrated_lufs(original_windows)
        dub_lufs = measure_integrated_lufs(dub_windows)
        target_lufs = original_lufs + float(offset_lu)
        gain_db = max(-max_adjust_db, min(max_adjust_db, target_lufs - dub_lufs))

        log(
            f"LUFS: originální řeč {original_lufs:.1f} LUFS | česká řeč {dub_lufs:.1f} LUFS | "
            f"korekce {gain_db:+.1f} dB"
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
    output_wav: str | Path,
    *,
    log: LogFn | None = None,
) -> None:
    """Keep original ambience/SFX and duck original dialogue under Czech speech.

    This is not source separation: the original track is smoothly attenuated
    while Czech speech is active, then restored between Czech phrases.
    """
    log = log or (lambda _: None)
    log(
        "MIX: originální stopu při české řeči silně potlačuji; "
        "mimo dabing zůstává originál v plné úrovni."
    )
    _run_live([
        "-i", str(video),
        "-i", str(dub_wav),
        "-filter_complex",
        (
            "[1:a:0]asplit=2[dubvoice][side];"
            "[side]volume=8[sidehot];"
            "[0:a:0][sidehot]sidechaincompress="
            "threshold=0.0015:ratio=20:attack=5:release=650:knee=1.5:"
            "detection=rms:link=average:level_sc=12[ducked];"
            "[dubvoice]volume=1.18[dubmix];"
            "[ducked][dubmix]amix=inputs=2:duration=longest:normalize=0,"
            "alimiter=limit=0.891251[mix]"
        ),
        "-map", "[mix]",
        "-ac", "2",
        "-ar", "48000",
        "-c:a", "pcm_s16le",
        str(output_wav),
    ], log=log, label="MIX")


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


def build_dub_track(segments: list[DubbingSegment], output_wav: str | Path) -> None:
    active = [s for s in segments if s.audio_path and Path(s.audio_path).exists()]
    if not active:
        raise MediaError("Není k dispozici žádný vygenerovaný zvuk.")

    args: list[str] = []
    filters: list[str] = []
    labels: list[str] = []
    for i, seg in enumerate(active):
        args += ["-i", seg.audio_path]
        delay_ms = max(0, int(round(seg.start * 1000)))
        label = f"a{i}"
        filters.append(f"[{i}:a]adelay={delay_ms}:all=1[{label}]")
        labels.append(f"[{label}]")

    filters.append(f"{''.join(labels)}amix=inputs={len(labels)}:duration=longest:normalize=0[dub]")

    script = Path(tempfile.gettempdir()) / f"dubber_filter_{uuid.uuid4().hex[:8]}.txt"
    script.write_text(";".join(filters), encoding="utf-8")
    try:
        _run([
            *args,
            "-filter_complex_script", str(script),
            "-map", "[dub]",
            "-c:a", "pcm_s16le",
            str(output_wav),
        ])
    finally:
        try:
            script.unlink(missing_ok=True)
        except OSError:
            pass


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
