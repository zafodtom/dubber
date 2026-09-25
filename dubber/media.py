from __future__ import annotations

import math
import re
import shutil
import subprocess
import tempfile
import uuid
import wave
from pathlib import Path

import imageio_ffmpeg

from .models import DubbingSegment


class MediaError(RuntimeError):
    pass


def ffmpeg_exe() -> str:
    exe = imageio_ffmpeg.get_ffmpeg_exe()
    if not exe or not Path(exe).exists():
        raise MediaError("FFmpeg nebyl nalezen. Znovu nainstalujte balíček imageio-ffmpeg.")
    return exe


def _run(args: list[str]) -> None:
    proc = subprocess.run([ffmpeg_exe(), "-hide_banner", "-y", *args], capture_output=True, text=True)
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout or "")[-5000:]
        raise MediaError(f"FFmpeg skončil chybou:\n{tail}")


def _has_audio_stream(video: str | Path) -> bool:
    proc = subprocess.run(
        [ffmpeg_exe(), "-hide_banner", "-i", str(video)],
        capture_output=True,
        text=True,
    )
    info = (proc.stderr or "") + "\n" + (proc.stdout or "")
    return bool(re.search(r"Stream #\d+:\d+(?:\([^)]*\))?: Audio:", info))


def wav_duration(path: str | Path) -> float:
    with wave.open(str(path), "rb") as w:
        return w.getnframes() / float(w.getframerate())


def trim_edge_silence(src: str | Path, dst: str | Path) -> None:
    """Remove silence only from the beginning and end of a TTS clip."""
    start_trim = "silenceremove=start_periods=1:start_duration=0.04:start_threshold=-45dB"
    filt = f"{start_trim},areverse,{start_trim},areverse"
    _run(["-i", str(src), "-af", filt, "-c:a", "pcm_s16le", str(dst)])


def change_tempo(src: str | Path, dst: str | Path, factor: float) -> None:
    factor = max(0.5, min(100.0, factor))
    _run(["-i", str(src), "-af", f"atempo={factor:.8f}", "-c:a", "pcm_s16le", str(dst)])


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


def _mux_dual_audio(
    video: str | Path,
    dub_wav: str | Path,
    output: str | Path,
    *,
    reencode_video: bool,
    copy_original_audio: bool,
) -> None:
    video_codec = ["-c:v", "libx264", "-preset", "medium", "-crf", "18"] if reencode_video else ["-c:v", "copy"]
    original_audio_codec = (
        ["-c:a:0", "copy"]
        if copy_original_audio
        else ["-c:a:0", "aac", "-b:a:0", "192k"]
    )

    _run([
        "-i", str(video),
        "-i", str(dub_wav),
        "-map", "0:v:0",
        "-map", "0:a:0",
        "-map", "1:a:0",
        "-map_metadata", "0",
        *video_codec,
        *original_audio_codec,
        "-c:a:1", "aac", "-b:a:1", "192k",
        "-metadata:s:a:0", "title=Original",
        "-metadata:s:a:1", "language=ces",
        "-metadata:s:a:1", "title=Český dabing",
        "-disposition:a:0", "default",
        "-disposition:a:1", "0",
        "-movflags", "+faststart",
        str(output),
    ])


def mux_video_dual_audio(video: str | Path, dub_wav: str | Path, output: str | Path) -> None:
    """Create MP4 with original audio as track 1 and Czech dub as track 2."""
    if not _has_audio_stream(video):
        mux_video_cz_only(video, dub_wav, output)
        return

    errors: list[Exception] = []
    attempts = [
        (False, True),   # fastest: copy video and original audio
        (False, False),  # copy video, transcode original audio to AAC
        (True, False),   # final compatibility fallback
    ]
    for reencode_video, copy_original_audio in attempts:
        try:
            _mux_dual_audio(
                video,
                dub_wav,
                output,
                reencode_video=reencode_video,
                copy_original_audio=copy_original_audio,
            )
            return
        except MediaError as exc:
            errors.append(exc)

    raise MediaError(str(errors[-1]) if errors else "Video se dvěma zvukovými stopami se nepodařilo sestavit.")


def _mux_cz_only(video: str | Path, dub_wav: str | Path, output: str | Path, reencode_video: bool) -> None:
    video_codec = ["-c:v", "libx264", "-preset", "medium", "-crf", "18"] if reencode_video else ["-c:v", "copy"]
    _run([
        "-i", str(video),
        "-i", str(dub_wav),
        "-filter_complex", "[1:a]apad[dub]",
        "-map", "0:v:0",
        "-map", "[dub]",
        *video_codec,
        "-c:a", "aac", "-b:a", "192k",
        "-metadata:s:a:0", "language=ces",
        "-metadata:s:a:0", "title=Český dabing",
        "-disposition:a:0", "default",
        "-shortest",
        "-movflags", "+faststart",
        str(output),
    ])


def mux_video_cz_only(video: str | Path, dub_wav: str | Path, output: str | Path) -> None:
    errors: list[Exception] = []
    for reencode_video in (False, True):
        try:
            _mux_cz_only(video, dub_wav, output, reencode_video)
            return
        except MediaError as exc:
            errors.append(exc)
    raise MediaError(str(errors[-1]) if errors else "CZ-only video se nepodařilo sestavit.")


def safe_rmtree(path: str | Path) -> None:
    p = Path(path)
    if p.exists():
        shutil.rmtree(p, ignore_errors=True)
