from pathlib import Path

import pytest

from dubber.pipeline import DubberPipeline


def _pipe() -> DubberPipeline:
    return DubberPipeline(
        api_key="sk-test",
        text_model="gpt-5.6-luna",
    )


def test_prepare_accepts_czech_srt_without_english(tmp_path: Path, monkeypatch) -> None:
    cz = tmp_path / "only.cs.srt"
    cz.write_text(
        "1\n00:00:01,000 --> 00:00:03,500\nAhoj, toto je český text.\n",
        encoding="utf-8",
    )

    pipe = _pipe()
    segments, instruction = pipe.prepare(
        en_srt="",
        cz_srt=str(cz),
        transcript_en_path=None,
        transcript_cz_path=None,
    )

    assert instruction == "Local XTTS-v2 voice profile; exact Czech subtitle text."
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
    with pytest.raises(ValueError, match="Zadejte české SRT"):
        pipe.prepare(
            en_srt="",
            cz_srt=None,
            transcript_en_path=None,
            transcript_cz_path=None,
        )



def test_prepare_czech_srt_does_not_require_openai_key(tmp_path: Path) -> None:
    cz = tmp_path / "local.cs.srt"
    cz.write_text(
        "1\n00:00:00,000 --> 00:00:02,000\nPouze lokální dabing.\n",
        encoding="utf-8",
    )
    pipe = DubberPipeline(api_key="", text_model="gpt-5.6-luna")
    segments, _ = pipe.prepare(
        en_srt="",
        cz_srt=str(cz),
        transcript_en_path=None,
        transcript_cz_path=None,
    )
    assert segments[0].czech_text == "Pouze lokální dabing."


def test_prepare_english_requires_openai_key(tmp_path: Path) -> None:
    en = tmp_path / "only.en.srt"
    en.write_text(
        "1\n00:00:00,000 --> 00:00:02,000\nTranslate me.\n",
        encoding="utf-8",
    )
    pipe = DubberPipeline(api_key="", text_model="gpt-5.6-luna")
    with pytest.raises(ValueError, match="OpenAI API key"):
        pipe.prepare(
            en_srt=str(en),
            cz_srt=None,
            transcript_en_path=None,
            transcript_cz_path=None,
        )



def test_prepare_prefers_descript_vtt_over_english_srt(tmp_path: Path, monkeypatch) -> None:
    vtt = tmp_path / "descript.vtt"
    vtt.write_text(
        "WEBVTT\n\n"
        "00:00:01.000 --> 00:00:13.000\n"
        "I<00:00:01.200> want<00:00:02.000> this<00:00:03.500> today,"
        "<00:00:09.000>and<00:00:09.300> then<00:00:10.000> another<00:00:11.000> sentence.\n",
        encoding="utf-8",
    )
    srt = tmp_path / "display.en.srt"
    srt.write_text(
        "1\n00:00:01,000 --> 00:00:13,000\nThis display SRT must be ignored.\n",
        encoding="utf-8",
    )
    pipe = _pipe()
    monkeypatch.setattr(
        pipe.ai, "polish_segments",
        lambda segments, *args, **kwargs: [
            setattr(seg, "czech_text", f"Česká replika {i}.")
            for i, seg in enumerate(segments)
        ],
    )
    segments, _ = pipe.prepare(
        en_srt=str(srt),
        cz_srt=None,
        transcript_en_path=None,
        transcript_cz_path=None,
        en_vtt=str(vtt),
    )
    assert len(segments) == 2
    assert segments[0].start == pytest.approx(1.0)
    assert segments[0].end == pytest.approx(9.0)
    assert segments[1].start == pytest.approx(9.0)
    assert segments[1].end == pytest.approx(13.0)
    assert all("<00:" not in seg.source_text for seg in segments)
    assert all("display SRT" not in seg.source_text for seg in segments)


def test_czech_translation_is_preserved_but_vtt_is_timing_authority(tmp_path: Path) -> None:
    cz = tmp_path / "cz.srt"
    cz.write_text(
        "1\n00:00:02,000 --> 00:00:05,000\nPřesná česká věta.\n",
        encoding="utf-8",
    )
    vtt = tmp_path / "en.vtt"
    vtt.write_text(
        "WEBVTT\n\n00:00:02.000 --> 00:00:05.000\n"
        "Hello<00:00:03.000> there.\n",
        encoding="utf-8",
    )
    pipe = DubberPipeline(api_key="", text_model="gpt-5.6-luna")
    segments, _ = pipe.prepare(
        en_srt="",
        cz_srt=str(cz),
        transcript_en_path=None,
        transcript_cz_path=None,
        en_vtt=str(vtt),
    )
    assert len(segments) == 1
    assert segments[0].czech_text == "Přesná česká věta."
    assert segments[0].locked_text is False  # remapped onto VTT, editable draft
    assert segments[0].source_text == "Hello there."
    assert segments[0].start == pytest.approx(2.0)
    assert segments[0].end == pytest.approx(5.0)


def test_delivery_pace_factor_is_bounded_and_ignores_invalid_notes() -> None:
    from dubber.models import DubbingSegment

    seg = DubbingSegment(id="000", start=0.0, end=2.0, source_text="Hello")
    assert DubberPipeline._delivery_speed_factor(seg) == 1.0
    seg.delivery = '{"pace":"slow","emotion":"intimate"}'
    assert DubberPipeline._delivery_speed_factor(seg) == 0.96
    seg.delivery = '{"pace":"brisk"}'
    assert DubberPipeline._delivery_speed_factor(seg) == 1.04
    seg.delivery = '{"pace":"extreme"}'
    assert DubberPipeline._delivery_speed_factor(seg) == 1.0
    seg.delivery = "{bad json"
    assert DubberPipeline._delivery_speed_factor(seg) == 1.0


def test_prepare_runs_optional_directing_pass(tmp_path: Path, monkeypatch) -> None:
    en = tmp_path / "speech.srt"
    en.write_text(
        "1\n00:00:01,000 --> 00:00:03,000\nHello.\n",
        encoding="utf-8",
    )
    pipe = DubberPipeline(
        api_key="sk-test",
        text_model="gpt-5.6-luna",
        ai_directing=True,
    )
    calls: list[str] = []

    def fake_polish(segments, *args, **kwargs):
        segments[0].czech_text = "Ahoj."
        return segments

    def fake_direct(segments, *args, **kwargs):
        calls.append("direct")
        segments[0].delivery = '{"pace":"slow","emotion":"warm"}'

    monkeypatch.setattr(pipe.ai, "polish_segments", fake_polish)
    monkeypatch.setattr(pipe.ai, "direct_segments", fake_direct)
    monkeypatch.setattr(pipe.ai, "analyze_voice", lambda *args: "Natural Czech voice.")
    segments, instruction = pipe.prepare(str(en), None, None, None)

    assert calls == ["direct"]
    assert segments[0].czech_text == "Ahoj."
    assert '"pace":"slow"' in segments[0].delivery
    assert instruction == "Natural Czech voice."


def test_alternate_seed_uses_distinct_cache_identity() -> None:
    from dubber.models import DubbingSegment

    class DummySession:
        model_id = "xtts-test"

        def profile_identity(self, profile):
            return {"name": profile}

    pipe = _pipe()
    pipe.xtts_default_profile = "Voice"
    seg = DubbingSegment(id="000", start=0.0, end=2.0,
                         source_text="Hello", czech_text="Ahoj.")
    primary = pipe._cache_payload(seg=seg, session=DummySession(), speed=1.08)
    alternative = pipe._cache_payload(
        seg=seg, session=DummySession(), speed=1.08, seed_variant=1,
    )
    assert "seed_variant" not in primary
    assert alternative["seed_variant"] == 1
    assert pipe.cache.key(primary) != pipe.cache.key(alternative)


def test_prepare_multispeaker_descript_keeps_speaker_identity_after_translation(tmp_path, monkeypatch):
    vtt = tmp_path / "multispeaker.en.vtt"
    vtt.write_text(
        "WEBVTT\n\n"
        "00:00:01.000 --> 00:00:03.000\nmom: Hello daughter.\n\n"
        "00:00:03.200 --> 00:00:04.000\nHow are you?\n\n"
        "00:00:05.000 --> 00:00:07.000\ndaughter: Hello mom.\n",
        encoding="utf-8",
    )
    pipe = _pipe()
    monkeypatch.setattr(pipe.ai, "polish_segments",
        lambda segments, *args, **kwargs: [
            setattr(s, "czech_text", f"Překlad {i}.") for i, s in enumerate(segments)
        ])
    segments, _ = pipe.prepare(
        en_srt="", cz_srt=None, transcript_en_path=None,
        transcript_cz_path=None, en_vtt=str(vtt)
    )
    assert [s.speaker for s in segments] == ["mom", "mom", "daughter"]
    assert segments[0].source_text == "Hello daughter."
    assert segments[2].source_text == "Hello mom."
    assert [s.czech_text for s in segments] == ["Překlad 0.", "Překlad 1.", "Překlad 2."]


def test_czech_srt_is_translation_only_when_vtt_exists(tmp_path):
    cz = tmp_path / "old.cs.srt"
    # Deliberately wrong subtitle times: only text/order may be reused.
    cz.write_text(
        "1\n00:01:01,000 --> 00:01:10,000\nPrvní česká věta.\n\n"
        "2\n00:02:00,000 --> 00:02:05,000\nDruhá česká věta pro překlad.\n",
        encoding="utf-8"
    )
    vtt = tmp_path / "accurate.en.vtt"
    vtt.write_text(
        "WEBVTT\n\n"
        "00:00:01.000 --> 00:00:03.000\nmom: First sentence.\n\n"
        "00:00:03.200 --> 00:00:05.000\ndaughter: Second sentence here.\n",
        encoding="utf-8"
    )
    pipe = DubberPipeline(api_key="", text_model="offline")
    segments, _ = pipe.prepare(
        en_srt="", cz_srt=str(cz), transcript_en_path=None,
        transcript_cz_path=None, en_vtt=str(vtt)
    )
    assert [(s.start, s.end) for s in segments] == [(1, 3), (3.2, 5)]
    assert [s.speaker for s in segments] == ["mom", "daughter"]
    assert [s.source_text for s in segments] == ["First sentence.", "Second sentence here."]
    assert " ".join(s.czech_text for s in segments) == (
        "První česká věta. Druhá česká věta pro překlad."
    )
    assert all(not seg.locked_text for seg in segments)


def test_czech_srt_optional_polish_requires_key_only_when_selected(tmp_path):
    cz = tmp_path / "translated.cs.srt"
    cz.write_text("1\n00:00:00,000 --> 00:00:02,000\nAhoj.\n", encoding="utf-8")
    pipe = DubberPipeline(api_key="", text_model="offline")
    with pytest.raises(ValueError, match="OpenAI API klíč"):
        pipe.prepare(str(cz), str(cz), None, None, ai_polish_translation=True)


def test_existing_czech_ai_polish_receives_draft_without_change_of_timing(tmp_path, monkeypatch):
    cz = tmp_path / "old.cs.srt"
    cz.write_text("1\n00:01:01,000 --> 00:01:10,000\nStará věta.\n", encoding="utf-8")
    vtt = tmp_path / "accurate.en.vtt"
    vtt.write_text(
        "WEBVTT\n\n00:00:01.000 --> 00:00:03.000\nNew sentence.\n",
        encoding="utf-8"
    )
    pipe = _pipe()
    seen = []
    def fake_polish(segments, *args, **kwargs):
        seen.extend([s.draft_czech for s in segments])
        segments[0].czech_text = "Opravená věta."
    monkeypatch.setattr(pipe.ai, "polish_segments", fake_polish)
    rows, _ = pipe.prepare("", str(cz), None, None, en_vtt=str(vtt),
                           ai_polish_translation=True)
    assert seen == ["Stará věta."]
    assert rows[0].czech_text == "Opravená věta."
    assert rows[0].start == 1
    assert rows[0].end == 3
