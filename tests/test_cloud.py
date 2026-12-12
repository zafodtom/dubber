import json
import wave
import zipfile
from types import SimpleNamespace

import pytest

from dubber.cloud import export_job, import_result, payload_for, local_payload, cache_valid, TTS_REV, CODEC_REV
from dubber.tts_cache import TTSCache, sha256_file


def make_wav(path):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(24000)
        w.writeframes(b"\x00\x00" * 24000)


class Session:
    model_id = "local-model"

    def __init__(self, path):
        self.path = path

    def _profile(self, name):
        return SimpleNamespace(name=name, reference_wav=str(self.path), builtin_speaker="")

    def profile_identity(self, name):
        return {"name": name, "reference_sha256": sha256_file(self.path), "default_voice": False}


def available(segments, index):
    return segments[index].end - segments[index].start


def test_cloud_roundtrip(tmp_path):
    ref = tmp_path / "voice.wav"
    make_wav(ref)
    session = Session(ref)
    cache = TTSCache(tmp_path / "cache")
    segments = [SimpleNamespace(id=str(i), czech_text=f"Text {i}", voice_profile="voice",
                                seed_variant=0, start=0, end=2) for i in range(3)]
    cache.store(local_payload(segments[0], session), ref)
    job = tmp_path / "dub_job.zip"
    assert export_job(job, segments, session, cache, available) == {"exported": 2, "skipped": 1}
    with zipfile.ZipFile(job) as z:
        manifest = json.loads(z.read("manifest.json"))
        assert len(manifest["voices"]) == 1
        assert len(manifest["segments"]) == 2
    result = tmp_path / "dub_result.zip"
    meta = {"schema_version": 1, "job_id": manifest["job_id"], "input_sha256": sha256_file(job),
            "tts_revision": TTS_REV, "codec_revision": CODEC_REV,
            "results": {s["id"]: {"status": "ok"} for s in manifest["segments"]}}
    with zipfile.ZipFile(result, "w") as z:
        z.writestr("manifest.json", json.dumps(meta))
        for sid in meta["results"]:
            z.write(ref, f"audio/{sid}.wav")
    segments[2].czech_text = "Edited after export"
    assert import_result(job, result, segments, session, cache, available) == {
        "imported": 1, "skipped": 1, "failed": 0}
    assert cache.restore(payload_for(segments[1], session, 2), tmp_path / "restored.wav")
    assert cache.restore(local_payload(segments[1], session), tmp_path / "local.wav") is None
    assert import_result(job, result, segments, session, cache, available)["imported"] == 0
    assert export_job(tmp_path / "next.zip", segments, session, cache, available)["exported"] == 1
    with job.open("ab") as f:
        f.write(b"changed")
    with pytest.raises(ValueError, match="ZIP byl změněn"):
        import_result(job, result, segments, session, cache, available)



def test_cloud_rc2_exports_individual_seed_and_imports_exact_result(tmp_path):
    ref = tmp_path / "voice.wav"
    make_wav(ref)
    session = Session(ref)
    cache = TTSCache(tmp_path / "cache")
    segments = [SimpleNamespace(
        id="040", czech_text="Opravená replika.", voice_profile="voice",
        seed_variant=2, start=0, end=2,
    )]
    job = tmp_path / "seeded.dubjob"
    assert export_job(job, segments, session, cache, available) == {
        "exported": 1, "skipped": 0, "cloud_protocol": "RC2",
    }
    with zipfile.ZipFile(job) as z:
        manifest = json.loads(z.read("manifest.json"))
    assert manifest["schema_version"] == 2
    assert manifest["sampling_contract"] == "moss-rc2-seed-per-segment"
    assert manifest["segments"][0]["seed"] == 1236
    sid = manifest["segments"][0]["id"]
    result = tmp_path / "seeded_result.zip"
    meta = {
        "schema_version": 2, "job_id": manifest["job_id"],
        "input_sha256": sha256_file(job),
        "tts_revision": TTS_REV, "codec_revision": CODEC_REV,
        "sampling_contract": "moss-rc2-seed-per-segment",
        "seeds": {sid: 1236},
        "results": {sid: {"status": "ok"}},
    }
    with zipfile.ZipFile(result, "w") as z:
        z.writestr("manifest.json", json.dumps(meta))
        z.write(ref, f"audio/{sid}.wav")
    assert import_result(job, result, segments, session, cache, available)["imported"] == 1
    assert cache.restore(payload_for(segments[0], session, 2), tmp_path / "cloud.wav")


def test_cloud_rc2_rejects_legacy_notebook_or_seed_mismatch(tmp_path):
    ref = tmp_path / "voice.wav"
    make_wav(ref)
    session = Session(ref)
    cache = TTSCache(tmp_path / "cache")
    segments = [SimpleNamespace(
        id="040", czech_text="Zkus mě vyslovit znovu.", voice_profile="voice",
        seed_variant=1, start=0, end=2,
    )]
    job = tmp_path / "repair.dubjob"
    export_job(job, segments, session, cache, available)
    with zipfile.ZipFile(job) as z:
        manifest = json.loads(z.read("manifest.json"))
    sid = manifest["segments"][0]["id"]
    result = tmp_path / "legacy_result.zip"
    meta = {
        "schema_version": 1, "job_id": manifest["job_id"],
        "input_sha256": sha256_file(job),
        "tts_revision": TTS_REV, "codec_revision": CODEC_REV,
        "results": {sid: {"status": "ok"}},
    }
    with zipfile.ZipFile(result, "w") as z:
        z.writestr("manifest.json", json.dumps(meta))
        z.write(ref, f"audio/{sid}.wav")
    with pytest.raises(ValueError, match="schema_version"):
        import_result(job, result, segments, session, cache, available)
    assert not cache_valid(cache, payload_for(segments[0], session, 2), 2)
