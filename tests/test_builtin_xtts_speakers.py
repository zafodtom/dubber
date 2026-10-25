"""Built-in XTTS speaker checks without downloading model weights."""

import json

import pytest

from dubber.xtts import (
    BUILTIN_PROFILE_PREFIX,
    BUILTIN_XTTS_SPEAKERS,
    XttsProfileStore,
    XttsSession,
    XttsVoiceProfile,
    builtin_voice_profiles,
)


def test_builtin_speakers_are_available_without_profile_file(tmp_path):
    profiles = XttsProfileStore(tmp_path / "profiles.json").available()
    assert len(profiles) == len(BUILTIN_XTTS_SPEAKERS)
    for name in BUILTIN_XTTS_SPEAKERS:
        profile = profiles[BUILTIN_PROFILE_PREFIX + name]
        assert profile.builtin_speaker == name
        assert profile.reference_wav == ""


def test_builtin_speaker_does_not_require_reference_wav(tmp_path):
    session = object.__new__(XttsSession)
    session.profiles = XttsProfileStore(tmp_path / "profiles.json").available()
    session.default_profile = BUILTIN_PROFILE_PREFIX + "Ana Florence"
    assert session._profile("").builtin_speaker == "Ana Florence"
    assert session.profile_identity("")["builtin_speaker"] == "Ana Florence"


def test_existing_wav_profile_preserves_cache_identity():
    identity = XttsVoiceProfile(name="Legacy", reference_wav="missing.wav").cache_identity()
    assert "builtin_speaker" not in identity


def test_builtin_voices_are_not_saved_as_custom_profiles(tmp_path):
    store = XttsProfileStore(tmp_path / "profiles.json")
    store.save(store.available())
    assert json.loads(store.path.read_text(encoding="utf-8")) == {"profiles": []}


def test_builtin_voices_cannot_be_overwritten_or_removed(tmp_path):
    store = XttsProfileStore(tmp_path / "profiles.json")
    builtin = next(iter(builtin_voice_profiles().values()))
    with pytest.raises(ValueError):
        store.upsert(builtin)
    with pytest.raises(ValueError):
        store.remove(builtin.name)
