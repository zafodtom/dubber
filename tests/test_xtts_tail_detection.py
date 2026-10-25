import struct
import wave
from pathlib import Path

from dubber.media import bounded_tempo_factor, detect_xtts_tail_burst


def _wav(path: Path, spans: list[tuple[float, int]]) -> None:
    sample_rate = 24000
    samples: list[int] = []
    for seconds, amplitude in spans:
        samples.extend([amplitude] * round(seconds * sample_rate))
    with wave.open(str(path), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(sample_rate)
        output.writeframes(struct.pack(f"<{len(samples)}h", *samples))


def test_flags_isolated_loud_tail_after_speech(tmp_path: Path) -> None:
    path = tmp_path / "tail.wav"
    _wav(path, [(0.40, 7000), (0.24, 0), (0.14, 6500)])
    assert detect_xtts_tail_burst(path)


def test_does_not_flag_normal_end_or_soft_tail(tmp_path: Path) -> None:
    normal = tmp_path / "normal.wav"
    _wav(normal, [(0.55, 7000), (0.15, 0)])
    assert not detect_xtts_tail_burst(normal)
    soft = tmp_path / "soft.wav"
    _wav(soft, [(0.40, 7000), (0.24, 0), (0.14, 50)])
    assert not detect_xtts_tail_burst(soft)


def test_acceleration_cap_is_enforced() -> None:
    factor, exceeded = bounded_tempo_factor(2.0, 1.0, 1.25)
    assert factor == 1.25
    assert exceeded
    factor, exceeded = bounded_tempo_factor(1.1, 1.0, 1.25)
    assert abs(factor - 1.1) < 0.001
    assert not exceeded
