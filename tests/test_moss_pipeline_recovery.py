"""Synthetic MOSS pipeline tests: no model download or actual encoding required."""
from pathlib import Path
import wave

import pytest

from dubber.media import MediaError
from dubber.models import DubbingSegment
from dubber.pipeline import DubberPipeline
from dubber.tts_provider import TTSTake


def _write_wav(path, duration):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(24000)
        w.writeframes(b"\x00\x00" * int(24000 * duration))


class _FakeMoss:
    model_id = "fake-moss-for-tests"

    def __init__(self, duration_for_text):
        self.duration_for_text = duration_for_text
        self.calls = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return None

    def profile_identity(self, profile):
        return {"name": profile}

    def synthesize(self, text, output_wav, **kwargs):
        self.calls.append(text)
        _write_wav(output_wav, self.duration_for_text(text))
        return TTSTake(
            provider_id="moss", model_id=self.model_id,
            device="cpu", generation_seconds=0.1,
        )


def _mock_output(monkeypatch):
    import dubber.pipeline as mod

    monkeypatch.setattr(mod, "source_video_duration", lambda _: 10.0)
    monkeypatch.setattr(
        mod, "build_dub_track",
        lambda segments, output, **kwargs: _write_wav(output, 2.0),
    )
    monkeypatch.setattr(
        mod, "build_mixed_track",
        lambda video, dub, segments, output, log=None: _write_wav(output, 2.0),
    )
    monkeypatch.setattr(
        mod, "mux_video_three_audio",
        lambda video, dub, mixed, output, log=None: Path(output).write_bytes(b"mp4"),
    )


def _segment(id, start, end, text):
    return DubbingSegment(
        id=id, start=start, end=end, source_text="English source.",
        czech_text=text, locked_text=False,
    )


def _pipeline(tmp_path, fake):
    pipe = DubberPipeline(
        api_key="", text_model="fake", tts_provider="moss",
        xtts_default_profile="Voice", cache_enabled=False,
        loudness_match=False, adapt_czech_timing=True,
    )
    pipe._tts_session = lambda: fake
    return pipe


def test_runaway_first_rephrases_before_second_seed(tmp_path, monkeypatch):
    _mock_output(monkeypatch)
    original = "Původní velmi dlouhá česká replika."
    shorter = "Kratší replika."
    fake = _FakeMoss(lambda text: 7.84 if text == original else 2.0)
    pipe = _pipeline(tmp_path, fake)

    class FakeAI:
        def retime_czech_segment(self, seg, *, actual_seconds, target_seconds):
            assert actual_seconds == pytest.approx(7.84)
            assert target_seconds < 3.31
            return shorter

    pipe.ai = FakeAI()
    seg = _segment("040", 0.0, 3.31, original)
    result = pipe.render(
        video=str(tmp_path / "source.mp4"), segments=[seg],
        voice_instruction="", output_dir=str(tmp_path),
        generate_cz_only=False,
    )

    assert fake.calls == [original, shorter]
    assert seg.czech_text == shorter
    # Successful retry uses seed 43, not the failed initial seed 42.
    # This identity must survive project save and future cache-only rebuilds.
    assert seg.seed_variant == 1
    assert seg.audio_duration == pytest.approx(2.0)
    assert seg.generation_error == ""
    assert Path(result["video"]).exists()


def test_missing_moss_line_prevents_silent_incomplete_mp4(tmp_path, monkeypatch):
    _mock_output(monkeypatch)
    fake = _FakeMoss(lambda text: 7.84 if text == "unusable" else 1.0)
    pipe = _pipeline(tmp_path, fake)
    pipe.ai = None
    segments = [
        _segment("039", 0.0, 2.0, "valid"),
        _segment("040", 2.1, 5.41, "unusable"),
    ]

    with pytest.raises(MediaError, match="040"):
        pipe.render(
            video=str(tmp_path / "source.mp4"), segments=segments,
            voice_instruction="", output_dir=str(tmp_path),
            generate_cz_only=False,
        )

    assert segments[0].audio_duration > 0
    assert segments[1].generation_error
    assert len([text for text in fake.calls if text == "unusable"]) == 3
    assert list(tmp_path.glob("*_dubbing_project.json"))
    assert not list(tmp_path.glob("*_CZ_dubbed.mp4"))


def test_single_regeneration_synthesizes_only_selected_moss_voice(tmp_path, monkeypatch):
    import json
    from dubber.tts_cache import TTSCache

    fake = _FakeMoss(lambda text: 1.0)
    pipe = _pipeline(tmp_path, fake)
    pipe.cache_enabled = True
    pipe.cache = TTSCache(tmp_path / "cache")
    pipe.ai = None
    pipe.force_segment_ids = {"040"}

    untouched = _segment("039", 0.0, 2.0, "Původní hotová replika.")
    untouched.seed_variant = 7
    untouched.cache_key = "preserved-cache-id"
    untouched.audio_duration = 1.4
    untouched.tts_model_used = "original-moss"
    selected = _segment("040", 2.1, 5.41, "Nová replika.")
    selected.seed_variant = 1
    finish = _segment("041", 5.5, 6.7, "Závěrečná replika.")
    finish.seed_variant = 3

    def must_not_mix(*args, **kwargs):
        raise AssertionError("Samostatná regenerace nesmí sestavit video.")

    monkeypatch.setattr("dubber.pipeline.build_dub_track", must_not_mix)
    monkeypatch.setattr("dubber.pipeline.source_video_duration", must_not_mix)

    result = pipe.render(
        video=str(tmp_path / "source.mp4"),
        segments=[untouched, selected, finish],
        voice_instruction="",
        output_dir=str(tmp_path),
        synthesize_only_ids={"040"},
    )

    assert result["utility"] == "segment_regenerated"
    assert result["segment_ids"] == "040"
    assert fake.calls == ["Nová replika."]
    assert untouched.seed_variant == 7
    assert untouched.cache_key == "preserved-cache-id"
    assert untouched.audio_duration == pytest.approx(1.4)
    assert untouched.tts_model_used == "original-moss"
    assert finish.seed_variant == 3
    assert selected.audio_duration == pytest.approx(1.0)
    assert Path(result["project"]).is_file()
    project = json.loads(Path(result["project"]).read_text(encoding="utf-8"))
    assert [row["id"] for row in project["segments"]] == ["039", "040", "041"]
    assert project["segments"][0]["cache_key"] == "preserved-cache-id"
    assert not list(tmp_path.glob("*_CZ_dubbed.mp4"))


def test_single_regeneration_rejects_unknown_segment(tmp_path):
    fake = _FakeMoss(lambda text: 1.0)
    pipe = _pipeline(tmp_path, fake)
    with pytest.raises(ValueError, match="Neplatný výběr"):
        pipe.render(
            video=str(tmp_path / "source.mp4"),
            segments=[_segment("040", 0.0, 2.0, "Česká replika.")],
            voice_instruction="",
            output_dir=str(tmp_path),
            synthesize_only_ids={"999"},
        )
    assert fake.calls == []
