"""MOSS integration tests run in the normal Dubber venv without model downloads."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from dubber.moss import MossSession, moss_python, moss_max_duration, moss_max_tokens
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


def test_reference_audio_uses_soundfile_tensor_path_without_torchcodec():
    from contextlib import nullcontext
    from dubber.moss_worker import encode_reference_with_soundfile

    class FakeSamples:
        shape = (24000, 1)

        @property
        def T(self):
            return self

        def copy(self):
            return "transposed-samples"

    calls = {}
    class FakeProcessor:
        def encode_audios_from_wav(self, wavs, sampling_rate):
            calls["wavs"] = wavs
            calls["rate"] = sampling_rate
            return ["encoded-reference"]

    fake_sf = SimpleNamespace(read=lambda path, **kwargs: (
        FakeSamples(), 24000))
    fake_torch = SimpleNamespace(
        from_numpy=lambda array: ("tensor", array),
        inference_mode=nullcontext,
    )
    result = encode_reference_with_soundfile(
        FakeProcessor(), "profile.wav", fake_torch, fake_sf)
    assert result == "encoded-reference"
    assert calls["rate"] == 24000
    assert calls["wavs"] == [("tensor", "transposed-samples")]


def test_moss_short_subtitle_limits_runaway_generation():
    assert moss_max_tokens(3.54) < 512
    assert moss_max_tokens(0.75) < 512
    assert moss_max_duration(3.54) < 10
    assert moss_max_duration(0.75) >= 3
