import math
import struct
import subprocess
import wave
from pathlib import Path

from dubber.media import change_tempo, ffmpeg_exe, mux_video_dual_audio, polish_xtts_audio, trim_edge_silence, wav_duration


def _write_tone(path: Path, seconds: float = 1.0, rate: int = 24000) -> None:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        frames = bytearray()
        for n in range(int(seconds * rate)):
            # 0.2 s silence on both sides, tone in the middle.
            t = n / rate
            amp = 0 if t < 0.2 or t > seconds - 0.2 else int(8000 * math.sin(2 * math.pi * 440 * t))
            frames.extend(struct.pack("<h", amp))
        w.writeframes(bytes(frames))


def _write_two_phrases_with_internal_pause(path: Path, rate: int = 24000) -> None:
    # 0.20 s edge silence + 0.65 s speech + 0.55 s internal silence +
    # 0.65 s speech + 0.20 s edge silence = 2.25 s total.
    spans = [
        (0.20, False),
        (0.65, True),
        (0.55, False),
        (0.65, True),
        (0.20, False),
    ]
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        frames = bytearray()
        sample_i = 0
        for seconds, tone in spans:
            for _ in range(int(seconds * rate)):
                if tone:
                    t = sample_i / rate
                    amp = int(8000 * math.sin(2 * math.pi * 440 * t))
                else:
                    amp = 0
                frames.extend(struct.pack("<h", amp))
                sample_i += 1
        w.writeframes(bytes(frames))


def test_trim_and_tempo(tmp_path: Path) -> None:
    src = tmp_path / "src.wav"
    trimmed = tmp_path / "trimmed.wav"
    fast = tmp_path / "fast.wav"
    _write_tone(src, 1.2)

    trim_edge_silence(src, trimmed)
    d1 = wav_duration(trimmed)
    assert 0.65 < d1 < 1.05

    change_tempo(trimmed, fast, 1.25)
    d2 = wav_duration(fast)
    assert d2 < d1
    assert abs(d2 - d1 / 1.25) < 0.12


def test_trim_preserves_internal_pause_and_second_phrase(tmp_path: Path) -> None:
    src = tmp_path / "two_phrases.wav"
    trimmed = tmp_path / "two_phrases_trimmed.wav"
    _write_two_phrases_with_internal_pause(src)

    trim_edge_silence(src, trimmed)
    duration = wav_duration(trimmed)

    # Only ~0.4 s of edge silence may disappear. The 0.55 s pause in the middle
    # and the complete second phrase must still exist, so the result stays ~1.85 s.
    assert 1.70 < duration < 2.05



def test_dual_audio_mux_has_original_and_czech_tracks(tmp_path: Path) -> None:
    video = tmp_path / "source.mp4"
    dub = tmp_path / "dub.wav"
    output = tmp_path / "dual.mp4"

    # Tiny source video with one original AAC audio stream.
    subprocess.run([
        ffmpeg_exe(), "-hide_banner", "-nostdin", "-y",
        "-f", "lavfi", "-i", "color=c=black:s=160x90:d=1.5",
        "-f", "lavfi", "-i", "sine=frequency=220:duration=1.5",
        "-shortest",
        "-c:v", "mpeg4",
        "-c:a", "aac",
        str(video),
    ], check=True, capture_output=True, timeout=30)

    _write_tone(dub, 1.0)
    mux_video_dual_audio(video, dub, output, timeout_seconds=30)

    probe = subprocess.run(
        [ffmpeg_exe(), "-hide_banner", "-nostdin", "-i", str(output)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=30,
    )
    info = (probe.stderr or "") + "\n" + (probe.stdout or "")
    assert info.count("Audio:") >= 2
    assert "Český dabing" in info



def test_xtts_pause_polish_shortens_long_gap_but_keeps_second_phrase(tmp_path: Path) -> None:
    src = tmp_path / "xtts_pause.wav"
    polished = tmp_path / "xtts_pause_polished.wav"
    _write_two_phrases_with_internal_pause(src)

    trim_edge_silence(src, src.with_name("edge.wav"))
    edge = src.with_name("edge.wav")
    before = wav_duration(edge)
    polish_xtts_audio(edge, polished)
    after = wav_duration(polished)

    # The 0.55 s artificial internal pause should be tightened, not removed
    # together with the speech after it.
    assert after < before - 0.20
    assert after > 1.20
