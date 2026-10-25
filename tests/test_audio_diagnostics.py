from __future__ import annotations

import math
import struct
import wave
from pathlib import Path

from dubber.media import detect_speech_onset


def _tone_with_leading_silence(path: Path, *, onset: float, duration: float = 0.5) -> None:
    rate = 24000
    values = []
    for i in range(int(duration * rate)):
        t = i / rate
        sample = 0 if t < onset else int(10000 * math.sin(2 * math.pi * 220 * (t - onset)))
        values.append(sample)
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(struct.pack(f"<{len(values)}h", *values))


def test_detect_speech_onset_from_pcm_wav(tmp_path: Path) -> None:
    file = tmp_path / "delayed.wav"
    _tone_with_leading_silence(file, onset=0.23)
    onset = detect_speech_onset(file)
    assert onset is not None
    assert 0.21 <= onset <= 0.25


def test_detect_speech_onset_returns_none_for_silence(tmp_path: Path) -> None:
    file = tmp_path / "silence.wav"
    _tone_with_leading_silence(file, onset=1.0)
    assert detect_speech_onset(file) is None
