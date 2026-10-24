from dubber.openai_service import RealtimeSpeechSession, spoken_text_matches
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
