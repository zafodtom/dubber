import math
import struct
import wave
from pathlib import Path

from dubber.media import change_tempo, trim_edge_silence, wav_duration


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
