from pathlib import Path
import wave

from dubber.tts_cache import TTSCache


def _wav(path: Path, seconds: float = 0.1) -> None:
    rate = 24000
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"\x00\x00" * int(rate * seconds))


def test_cache_roundtrip(tmp_path: Path) -> None:
    cache = TTSCache(tmp_path / "cache")
    src = tmp_path / "src.wav"
    dst = tmp_path / "restored.wav"
    _wav(src)

    payload = {
        "text": "Ahoj světe.",
        "provider": "xtts",
        "model": "xtts-v2-2.0.3",
        "profile": {"name": "Female 1", "reference_sha256": "abc"},
        "speed": 1.0,
    }

    cache.store(payload, src, {"provider_id": "xtts"})
    meta = cache.restore(payload, dst)

    assert meta is not None
    assert dst.exists()
    assert meta["provider_id"] == "xtts"
    assert dst.read_bytes() == src.read_bytes()


def test_text_change_invalidates_cache_key(tmp_path: Path) -> None:
    cache = TTSCache(tmp_path / "cache")
    a = {"text": "První text.", "provider": "xtts", "profile": {"reference_sha256": "a"}}
    b = {"text": "Druhý text.", "provider": "xtts", "profile": {"reference_sha256": "a"}}
    assert cache.key(a) != cache.key(b)


def test_reference_change_invalidates_cache_key(tmp_path: Path) -> None:
    cache = TTSCache(tmp_path / "cache")
    a = {"text": "Stejný text.", "provider": "xtts", "profile": {"reference_sha256": "a"}}
    b = {"text": "Stejný text.", "provider": "xtts", "profile": {"reference_sha256": "b"}}
    assert cache.key(a) != cache.key(b)
