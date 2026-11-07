"""Measured MOSS timing repair tests without running the local voice model."""
from types import SimpleNamespace

from dubber.models import DubbingSegment
from dubber.pipeline import DubberPipeline


def _segment(id, start, end, text, duration, *, locked=False):
    return DubbingSegment(
        id=id, start=start, end=end, source_text="",
        czech_text=text, audio_duration=duration,
        audio_path="old.wav", cache_key="old", locked_text=locked,
    )


def test_repair_changes_only_overlong_unlocked_text():
    changes = []

    class FakeAI:
        def retime_czech_segment(self, seg, *, actual_seconds, target_seconds):
            changes.append((seg.id, actual_seconds, target_seconds))
            return "Kratší věta."

    pipe = object.__new__(DubberPipeline)
    pipe.tts_provider = "moss"
    pipe.ai = FakeAI()
    pipe.cancel = lambda: False
    pipe.log = lambda _: None

    segments = [
        _segment("000", 0.0, 2.0, "Tohle je velmi dlouhá česká věta.", 5.0),
        _segment("001", 2.0, 5.0, "Krátká věta.", 2.0),
        _segment("002", 5.0, 6.0, "Zamčená dlouhá věta.", 3.5, locked=True),
    ]
    result = pipe.repair_moss_timing(segments)
    assert result == {"changed": 1, "unresolved": 1}
    assert [row[0] for row in changes] == ["000"]
    assert segments[0].czech_text == "Kratší věta."
    assert segments[0].audio_duration == 0.0
    assert segments[0].cache_key == ""
    assert segments[1].czech_text == "Krátká věta."
    assert segments[2].locked_text


def test_repair_does_not_change_text_when_ai_returns_longer_variant():
    pipe = object.__new__(DubberPipeline)
    pipe.tts_provider = "moss"
    pipe.ai = SimpleNamespace(retime_czech_segment=lambda *args, **kwargs: "Ještě mnohem delší česká věta.")
    pipe.cancel = lambda: False
    pipe.log = lambda _: None
    seg = _segment("000", 0, 1, "Krátký text.", 4)
    assert pipe.repair_moss_timing([seg]) == {"changed": 0, "unresolved": 1}
    assert seg.audio_duration == 4
