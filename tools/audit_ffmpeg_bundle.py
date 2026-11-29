from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

FILTER_SMOKES = {
    "silenceremove": "silenceremove=start_periods=1:start_duration=0.01:start_threshold=-45dB",
    "areverse": "areverse",
    "afade": "afade=t=in:d=0.01",
    "atempo": "atempo=1.0",
    "loudnorm": "loudnorm=I=-16:TP=-1.5:LRA=11",
    "volume": "volume=1",
    "alimiter": "alimiter=limit=0.95",
    "adelay": "adelay=1:all=1",
}


def run(exe: Path, *args: str, timeout: int = 30) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(
        [str(exe), "-hide_banner", *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )
    if proc.returncode != 0:
        raise SystemExit(
            f"FFmpeg audit command failed: {args}\n{(proc.stderr or proc.stdout)[-4000:]}"
        )
    return proc


def main() -> int:
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "dist/Dubber")
    ffmpeg_candidates = [
        root / "_internal" / "ffmpeg" / "ffmpeg.exe",
        root / "ffmpeg" / "ffmpeg.exe",
    ]
    ffmpeg = next((candidate for candidate in ffmpeg_candidates if candidate.is_file()), None)
    if ffmpeg is None:
        raise SystemExit(f"Missing bundled LGPL FFmpeg: {ffmpeg_candidates[0]}")

    ffmpeg_dir = ffmpeg.parent
    forbidden = [
        p for p in root.rglob("*")
        if p.is_file()
        and p.suffix.lower() == ".exe"
        and "ffmpeg" in p.name.lower()
        and p.resolve() != ffmpeg.resolve()
    ]
    if forbidden:
        raise SystemExit(
            "Unexpected additional FFmpeg executable(s): " + ", ".join(map(str, forbidden))
        )

    version = run(ffmpeg, "-version").stdout + run(ffmpeg, "-version").stderr
    if "configuration:" not in version or "--enable-gpl" in version:
        raise SystemExit("FFmpeg is not an LGPL-only build")
    if not (ffmpeg_dir / "FFMPEG_SOURCE_OFFER.txt").is_file():
        raise SystemExit("Missing FFmpeg source offer")
    licenses = ffmpeg_dir / "licenses"
    if not any(
        p.name.upper().startswith(("LICENSE", "COPYING"))
        for p in licenses.glob("*")
    ):
        raise SystemExit("Missing FFmpeg license files")

    # Exercise the exact filter families used by dubber/media.py independently.
    # Keeping each input finite avoids a filter test masking the result by waiting
    # on an unbounded lavfi source.
    for name, filter_graph in FILTER_SMOKES.items():
        run(
            ffmpeg,
            "-f", "lavfi",
            "-i", "sine=frequency=1000:duration=0.25",
            "-af", filter_graph,
            "-t", "0.2",
            "-f", "null",
            "-",
        )

    run(
        ffmpeg,
        "-f", "lavfi",
        "-i", "anullsrc=r=24000:cl=mono:d=0.25",
        "-f", "lavfi",
        "-i", "anullsrc=r=24000:cl=mono:d=0.25",
        "-t", "0.2",
        "-filter_complex", "[0:a][1:a]amix=inputs=2:duration=longest:normalize=0",
        "-f", "null",
        "-",
    )

    with tempfile.TemporaryDirectory(prefix="dubber_ffmpeg_audit_") as temp:
        output = Path(temp) / "aac.m4a"
        run(
            ffmpeg,
            "-f", "lavfi",
            "-i", "anullsrc=r=24000:cl=mono:d=0.25",
            "-t", "0.1",
            "-c:a", "aac",
            "-b:a", "64k",
            str(output),
        )
        if not output.is_file() or output.stat().st_size == 0:
            raise SystemExit("AAC encoder smoke test produced no output")

    print("FFmpeg bundle audit passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
