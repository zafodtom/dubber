from __future__ import annotations

import math
import shutil
import subprocess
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


def wav_duration(path: str | Path) -> float:
    with wave.open(str(path), "rb") as w:
        return w.getnframes() / float(w.getframerate())


def trim_edge_silence(src: str | Path, dst: str | Path) -> None:
    """Remove silence only from the beginning and end of a TTS clip.

    Important: never use ``stop_periods=1`` here. In FFmpeg's silenceremove
    that can stop output at the first sufficiently long silent pause inside the
    sentence, which truncates perfectly valid speech. We trim the start, reverse
    the stream, trim the (original) end as a start, then reverse it back. Internal
    pauses are therefore preserved byte-for-byte in time order.
    """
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
    _run([
        *args,
        "-filter_complex", ";".join(filters),
        "-map", "[dub]",
        "-c:a", "pcm_s16le",
        str(output_wav),
    ])


def _mux(video: str | Path, dub_wav: str | Path, output: str | Path, original_db: float | None, reencode: bool) -> None:
    video_codec = ["-c:v", "libx264", "-preset", "medium", "-crf", "18"] if reencode else ["-c:v", "copy"]
    if original_db is None:
        # Pad the dubbed track with silence to the end of the video.
        filt = "[1:a]apad[dub]"
        args = [
            "-i", str(video), "-i", str(dub_wav),
            "-filter_complex", filt,
            "-map", "0:v:0", "-map", "[dub]",
            *video_codec,
            "-c:a", "aac", "-b:a", "192k",
            "-shortest", "-movflags", "+faststart", str(output),
        ]
    else:
        linear = math.pow(10.0, original_db / 20.0)
        filt = (
            f"[0:a:0]volume={linear:.8f}[orig];"
            "[1:a]apad[dub];"
            "[orig][dub]amix=inputs=2:duration=first:normalize=0[outa]"
        )
        args = [
            "-i", str(video), "-i", str(dub_wav),
            "-filter_complex", filt,
            "-map", "0:v:0", "-map", "[outa]",
            *video_codec,
            "-c:a", "aac", "-b:a", "192k",
            "-movflags", "+faststart", str(output),
        ]
    _run(args)


def mux_video(video: str | Path, dub_wav: str | Path, output: str | Path, original_db: float | None) -> None:
    errors: list[Exception] = []
    for reencode in (False, True):
        try:
            _mux(video, dub_wav, output, original_db, reencode=reencode)
            return
        except MediaError as exc:
            errors.append(exc)

    if original_db is not None:
        # Most commonly this means the source video has no 0:a stream.
        # Fall back to Czech-only audio instead of failing the whole job.
        for reencode in (False, True):
            try:
                _mux(video, dub_wav, output, original_db=None, reencode=reencode)
                return
            except MediaError as exc:
                errors.append(exc)

    raise MediaError(str(errors[-1]) if errors else "Video se nepodařilo sestavit.")


def safe_rmtree(path: str | Path) -> None:
    p = Path(path)
    if p.exists():
        shutil.rmtree(p, ignore_errors=True)
