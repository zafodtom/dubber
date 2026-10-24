import wave

from dubber.models import DubbingSegment
from dubber.openai_service import RealtimeSpeechSession, SpeechTake, looks_like_refusal, spoken_text_matches
from dubber.pipeline import DubberPipeline


def test_spoken_text_match_ignores_punctuation_and_spacing() -> None:
    assert spoken_text_matches(
        "Ahoj, přesně takhle!",
        "Ahoj přesně takhle.",
    )
    assert not spoken_text_matches(
        "Ahoj, přesně takhle!",
        "Ahoj, takhle.",
    )


def test_realtime_session_prompt_is_dubbing_specific() -> None:
    session = RealtimeSpeechSession(
        api_key="test",
        model="gpt-realtime-2.1-mini",
        voice="marin",
        voice_instruction="Warm, confident delivery.",
    )
    prompt = session._session_instructions()
    assert "verbatim" in prompt
    assert "continuous natural utterance" in prompt
    assert "Warm, confident delivery." in prompt


def test_timing_correction_requests_natural_pacing() -> None:
    faster = DubberPipeline._timing_correction(3.9, 3.0)
    slower = DubberPipeline._timing_correction(2.0, 3.0)
    assert "faster" in faster
    assert "shorter pauses" in faster
    assert "more slowly" in slower
    assert "exact same text" in faster



def test_refusal_detection_does_not_override_exact_script_match() -> None:
    transcript = "Tohle nemůžu říct."
    assert looks_like_refusal(transcript)
    assert spoken_text_matches("Tohle nemůžu říct.", transcript)


def test_refusal_detection_catches_realtime_rejection() -> None:
    assert looks_like_refusal("Omlouvám se, ale tohle nemůžu namluvit.")
    assert looks_like_refusal("I'm sorry, but I can't help with that request.")



def _write_silent_wav(path, seconds: float = 0.8) -> None:
    rate = 24000
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"\x00\x00" * int(rate * seconds))


def test_realtime_refusal_uses_legacy_fallback(tmp_path, monkeypatch) -> None:
    calls = {"primary": 0, "fallback": 0}

    class Primary:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def synthesize(self, text, output_wav, **kwargs):
            calls["primary"] += 1
            _write_silent_wav(output_wav)
            return SpeechTake(
                transcript="Omlouvám se, ale tohle nemůžu namluvit.",
                text_match=False,
                refusal=True,
            )

    class Fallback:
        provider_id = "openai"
        model_id = "gpt-4o-mini-tts-2025-12-15"
        device = "cloud"

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def synthesize(self, text, output_wav, **kwargs):
            calls["fallback"] += 1
            _write_silent_wav(output_wav)
            return SpeechTake(
                provider_id=self.provider_id,
                model_id=self.model_id,
                device=self.device,
            )

    pipe = DubberPipeline(
        api_key="sk-test",
        text_model="gpt-5.6-luna",
        tts_model="gpt-realtime-2.1-mini",
        voice="marin",
        fallback_on_mismatch=True,
        fallback_provider="legacy_openai",
        fallback_tts_model="gpt-4o-mini-tts-2025-12-15",
    )
    monkeypatch.setattr(pipe.ai, "speech_session", lambda **kwargs: Primary())
    monkeypatch.setattr(pipe.ai, "legacy_speech_session", lambda **kwargs: Fallback())

    # Keep the test local: media assembly itself is covered by test_media.py.
    import dubber.pipeline as pipeline_module
    monkeypatch.setattr(
        pipeline_module,
        "trim_edge_silence",
        lambda src, dst: dst.write_bytes(src.read_bytes()),
    )
    monkeypatch.setattr(
        pipeline_module,
        "build_dub_track",
        lambda segments, output: _write_silent_wav(output),
    )
    monkeypatch.setattr(
        pipeline_module,
        "mux_video_dual_audio",
        lambda video, dub, output, log=None: output.write_bytes(b"mp4"),
    )

    seg = DubbingSegment(
        id="000",
        start=0.0,
        end=1.0,
        source_text="source",
        czech_text="Přesný český text.",
        locked_text=True,
    )

    pipe.render(
        video=str(tmp_path / "source.mp4"),
        segments=[seg],
        voice_instruction="Natural Czech voice.",
        output_dir=str(tmp_path),
        generate_cz_only=False,
    )

    assert calls == {"primary": 1, "fallback": 1}
    assert seg.fallback_used is True
    assert seg.fallback_reason == "content_refusal"
    assert seg.tts_model_used == "gpt-4o-mini-tts-2025-12-15"



def test_short_take_is_not_retried_for_timing(tmp_path, monkeypatch) -> None:
    calls = {"primary": 0}

    class Primary:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def synthesize(self, text, output_wav, **kwargs):
            calls["primary"] += 1
            _write_silent_wav(output_wav, 3.0)
            return SpeechTake(
                transcript=text,
                text_match=True,
                refusal=False,
            )

    pipe = DubberPipeline(
        api_key="sk-test",
        text_model="gpt-5.6-luna",
        tts_model="gpt-realtime-2.1-mini",
        voice="marin",
        timing_mode="adaptive",
        fallback_on_mismatch=True,
    )
    monkeypatch.setattr(pipe.ai, "speech_session", lambda **kwargs: Primary())
    monkeypatch.setattr(
        pipe.ai,
        "legacy_speech_session",
        lambda **kwargs: (_ for _ in ()).throw(AssertionError("fallback must not run")),
    )

    import dubber.pipeline as pipeline_module
    monkeypatch.setattr(
        pipeline_module,
        "trim_edge_silence",
        lambda src, dst: dst.write_bytes(src.read_bytes()),
    )
    monkeypatch.setattr(
        pipeline_module,
        "build_dub_track",
        lambda segments, output: _write_silent_wav(output),
    )
    monkeypatch.setattr(
        pipeline_module,
        "mux_video_dual_audio",
        lambda video, dub, output, log=None: output.write_bytes(b"mp4"),
    )

    seg = DubbingSegment(
        id="000",
        start=0.0,
        end=7.5,
        source_text="source",
        czech_text="Krátká přirozená replika.",
        locked_text=True,
    )

    pipe.render(
        video=str(tmp_path / "source.mp4"),
        segments=[seg],
        voice_instruction="Natural Czech voice.",
        output_dir=str(tmp_path),
        generate_cz_only=False,
    )

    assert calls["primary"] == 1
    assert seg.fallback_used is False
