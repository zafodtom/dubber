from pathlib import Path

import pytest

from dubber.pipeline import DubberPipeline


def _pipe() -> DubberPipeline:
    return DubberPipeline(
        api_key="sk-test",
        text_model="gpt-5.6-luna",
        tts_model="gpt-realtime-2.1-mini",
        voice="marin",
        tts_provider="xtts",
    )


def test_prepare_accepts_czech_srt_without_english(tmp_path: Path, monkeypatch) -> None:
    cz = tmp_path / "only.cs.srt"
    cz.write_text(
        "1\n00:00:01,000 --> 00:00:03,500\nAhoj, toto je český text.\n",
        encoding="utf-8",
    )

    pipe = _pipe()
    monkeypatch.setattr(pipe.ai, "analyze_voice", lambda *args, **kwargs: "Natural Czech voice.")

    segments, instruction = pipe.prepare(
        en_srt="",
        cz_srt=str(cz),
        transcript_en_path=None,
        transcript_cz_path=None,
    )

    assert instruction == "Natural Czech voice."
    assert len(segments) == 1
    assert segments[0].locked_text is True
    assert segments[0].source_text == ""
    assert segments[0].czech_text == "Ahoj, toto je český text."
    assert segments[0].start == pytest.approx(1.0)
    assert segments[0].end == pytest.approx(3.5)


def test_prepare_uses_english_when_czech_is_missing(tmp_path: Path, monkeypatch) -> None:
    en = tmp_path / "only.en.srt"
    en.write_text(
        "1\n00:00:01,000 --> 00:00:04,000\nHello, this is the source line.\n",
        encoding="utf-8",
    )

    pipe = _pipe()
    monkeypatch.setattr(pipe.ai, "analyze_voice", lambda *args, **kwargs: "Natural Czech voice.")

    def fake_polish(segments, *args, **kwargs):
        for seg in segments:
            seg.czech_text = "Ahoj, toto je český překlad."
        return segments

    monkeypatch.setattr(pipe.ai, "polish_segments", fake_polish)

    segments, _ = pipe.prepare(
        en_srt=str(en),
        cz_srt=None,
        transcript_en_path=None,
        transcript_cz_path=None,
    )

    assert len(segments) == 1
    assert segments[0].locked_text is False
    assert "Hello" in segments[0].source_text
    assert segments[0].czech_text == "Ahoj, toto je český překlad."


def test_prepare_rejects_when_both_subtitle_files_are_missing(monkeypatch) -> None:
    pipe = _pipe()
    monkeypatch.setattr(pipe.ai, "analyze_voice", lambda *args, **kwargs: "unused")

    with pytest.raises(ValueError, match="alespoň jedno SRT"):
        pipe.prepare(
            en_srt="",
            cz_srt=None,
            transcript_en_path=None,
            transcript_cz_path=None,
        )
