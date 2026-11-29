from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REQUIRED_FILTERS = {"silenceremove", "areverse", "afade", "atempo", "loudnorm", "volume", "alimiter", "amix", "adelay"}
REQUIRED_ENCODERS = {"aac"}


def run(exe: Path, *args: str) -> str:
    proc = subprocess.run([str(exe), "-hide_banner", *args], capture_output=True, text=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        raise SystemExit(f"FFmpeg audit command failed: {args}\n{proc.stderr[-4000:]}")
    return proc.stdout + proc.stderr


def names(output: str) -> set[str]:
    result = set()
    for line in output.splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[0] and parts[0][0].isalnum():
            result.add(parts[1])
    return result


def main() -> int:
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "dist/Dubber")
    ffmpeg_candidates = [root / "_internal" / "ffmpeg" / "ffmpeg.exe", root / "ffmpeg" / "ffmpeg.exe"]
    ffmpeg = next((candidate for candidate in ffmpeg_candidates if candidate.is_file()), None)
    if ffmpeg is None:
        raise SystemExit(f"Missing bundled LGPL FFmpeg: {ffmpeg_candidates[0]}")
    ffmpeg_dir = ffmpeg.parent
    forbidden = [p for p in root.rglob("*") if p.is_file() and p.suffix.lower() == ".exe" and "ffmpeg" in p.name.lower() and p.resolve() != ffmpeg.resolve()]
    if forbidden:
        raise SystemExit("Unexpected additional FFmpeg executable(s): " + ", ".join(map(str, forbidden)))
    version = run(ffmpeg, "-version")
    if "configuration:" not in version or "--enable-gpl" in version:
        raise SystemExit("FFmpeg is not an LGPL-only build")
    if not (ffmpeg_dir / "FFMPEG_SOURCE_OFFER.txt").is_file():
        raise SystemExit("Missing FFmpeg source offer")
    licenses = ffmpeg_dir / "licenses"
    if not any(p.name.upper().startswith(("LICENSE", "COPYING")) for p in licenses.glob("*")):
        raise SystemExit("Missing FFmpeg license files")
    filters = names(run(ffmpeg, "-filters"))
    encoders = names(run(ffmpeg, "-encoders"))
    missing_filters = REQUIRED_FILTERS - filters
    missing_encoders = REQUIRED_ENCODERS - encoders
    if missing_filters or missing_encoders:
        raise SystemExit(f"FFmpeg feature mismatch: filters={sorted(missing_filters)} encoders={sorted(missing_encoders)}")
    print("FFmpeg bundle audit passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
