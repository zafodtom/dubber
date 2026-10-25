"""MOSS integration tests run in the normal Dubber venv without model downloads."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from dubber.moss import MossSession, moss_python
from dubber.pipeline import DubberPipeline
from dubber.tts_provider import TTSProviderError
from dubber.xtts import XttsVoiceProfile


def test_moss_python_uses_isolated_environment():
    assert moss_python().parts[-3:] == (".venv-moss", "Scripts", "python.exe")


def test_pipeline_defaults_to_xtts():
    pipe = DubberPipeline(api_key="", text_model="unused")
    assert pipe.tts_provider == "xtts"


def test_pipeline_selects_moss_without_loading_model():
    pipe = DubberPipeline(api_key="", text_model="unused",
                          tts_provider="moss")
    session = pipe._tts_session()
    assert isinstance(session, MossSession)
    assert session.provider_id == "moss"


def test_invalid_provider_is_rejected():
    with pytest.raises(ValueError):
        DubberPipeline(api_key="", text_model="unused",
                       tts_provider="unknown")


def test_xtts_reference_is_available_to_moss(tmp_path):
    reference = tmp_path / "voice.wav"
    reference.write_bytes(b"reference-test")
    profile = XttsVoiceProfile(name="My WAV", reference_wav=str(reference))
    session = MossSession(profiles={"My WAV": profile},
                          default_profile="My WAV")
    identity = session.profile_identity("")
    assert identity["reference_sha256"]
    assert not identity["default_voice"]


def test_builtin_xtts_voice_falls_back_to_moss_default():
    profile = XttsVoiceProfile(
        name="Coqui test", reference_wav="", builtin_speaker="Ana Florence")
    session = MossSession(profiles={"Coqui test": profile},
                          default_profile="Coqui test")
    assert session.profile_identity("")["default_voice"]


def test_missing_moss_environment_reports_setup(monkeypatch):
    monkeypatch.setattr("dubber.moss.moss_python", lambda: Path("missing-python.exe"))
    session = MossSession(profiles={}, default_profile="")
    with pytest.raises(TTSProviderError, match="setup_moss_experiment"):
        session.__enter__()


def test_moss_synthesis_sends_existing_reference(tmp_path):
    voice = tmp_path / "ref.wav"
    voice.write_bytes(b"reference")
    profile = XttsVoiceProfile(name="Saved", reference_wav=str(voice))
    session = MossSession(profiles={"Saved": profile}, default_profile="Saved")
    output = tmp_path / "speech.wav"
    from io import StringIO
    stdin = StringIO()
    session.proc = SimpleNamespace(stdin=stdin)
    session._wait_message = lambda predicate, timeout: {
        "type": "result", "seconds": 2.5,
    }
    result = session.synthesize("Dobrý den", output, target_seconds=3.0)
    import json
    request = json.loads(stdin.getvalue())
    assert request["reference"] == str(voice)
    assert request["text"] == "Dobrý den"
    assert result.provider_id == "moss"
