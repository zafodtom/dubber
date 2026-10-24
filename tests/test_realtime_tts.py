from dubber.openai_service import OpenAIService


def test_openai_service_is_text_only() -> None:
    service = OpenAIService("sk-test", text_model="gpt-5.6-luna")
    assert service.text_model == "gpt-5.6-luna"
    assert not hasattr(service, "tts_model")
    assert not hasattr(service, "speech_session")
    assert not hasattr(service, "legacy_speech_session")
