from dubber.openai_service import RealtimeSpeechSession, looks_like_refusal, spoken_text_matches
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
