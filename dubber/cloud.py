"""Manual Kaggle interchange; raw audio remains separate from CPU cache."""
from __future__ import annotations

import json
import math
import tempfile
import uuid
import wave
import zipfile
from pathlib import Path

from .moss import moss_max_duration
from .tts_cache import sha256_file

TTS_REV = "d6c6076c164060c822fbc6ef9fce409cb5f99cc6"
CODEC_REV = "f6e20e543b33d2c252a7ef71bdf8aa71e5ff9169"


def payload_for(seg, session, available):
    return {
        "schema": 1, "provider": "moss-kaggle",
        "model": TTS_REV, "codec": CODEC_REV,
        "text": seg.czech_text,
        "profile": session.profile_identity(seg.voice_profile),
        "language": "Czech", "target_seconds": round(available, 6),
        "seed_variant": int(seg.seed_variant),
        "sampling": ("rc2-individual-seed" if seg.seed_variant else "rc1-batch32-seed1234"),
    }


def local_payload(seg, session, variant=None):
    return {
        "schema": 5, "provider": "moss", "model": session.model_id,
        "text": seg.czech_text,
        "profile": session.profile_identity(seg.voice_profile),
        "language": "cs",
        "seed_variant": seg.seed_variant if variant is None else variant,
    }


def valid_wav(path, available):
    try:
        with wave.open(str(path), "rb") as w:
            rate, frames = w.getframerate(), w.getnframes()
            if rate <= 0 or frames <= 0 or w.getnchannels() not in (1, 2):
                return False
            if frames / rate > moss_max_duration(available):
                return False
            return len(w.readframes(frames)) == frames * w.getnchannels() * w.getsampwidth()
    except (OSError, EOFError, ValueError, wave.Error):
        return False


def cache_valid(cache, payload, available):
    wav, _ = cache.paths(payload)
    return valid_wav(wav, available)


def export_job(path, segments, session, cache, available_seconds):
    path = Path(path)
    voices, rows, mapping, voice_ids = [], [], {}, {}
    skipped = 0
    # Keep RC1 for ordinary jobs and use RC2 only when a marked take really
    # requires a different seed. Never upload RC2 to a legacy notebook.
    seeded_job = False
    if len({s.id for s in segments}) != len(segments):
        raise ValueError("Duplicitní ID replik.")
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        target = Path(tmp) / "job.zip"
        with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as z:
            for i, seg in enumerate(segments):
                available = available_seconds(segments, i)
                if not seg.czech_text.strip() or not math.isfinite(available):
                    raise ValueError(f"Neplatná replika {seg.id}")
                payload = payload_for(seg, session, available)
                # Prefer duration-controlled cloud audio. Preserve explicit
                # local seed corrections; otherwise reuse local audio only
                # when it already fits the subtitle window within tolerance.
                local_wav, _ = cache.paths(local_payload(seg, session))
                local_fits = False
                if valid_wav(local_wav, available):
                    with wave.open(str(local_wav), "rb") as w:
                        local_fits = (bool(seg.seed_variant)
                                      or w.getnframes() / w.getframerate() <= available * 1.07)
                if local_fits or cache_valid(cache, payload, available):
                    skipped += 1
                    continue
                profile = session._profile(seg.voice_profile)
                if profile.builtin_speaker or not profile.reference_wav:
                    raise ValueError(f"Cloud vyžaduje referenční WAV: {profile.name}")
                reference = Path(profile.reference_wav)
                identity = payload["profile"]["reference_sha256"]
                if not identity:
                    raise ValueError("Chybí referenční WAV.")
                if identity not in voice_ids:
                    vid = f"voice_{len(voices)+1:03d}"
                    member = f"voices/{vid}.wav"
                    z.write(reference, member)
                    voice_ids[identity] = vid
                    voices.append({"id": vid, "file": member})
                sid = f"{len(rows)+1:06d}"
                seeded_job = seeded_job or bool(seg.seed_variant)
                rows.append({"id": sid, "voice_id": voice_ids[identity],
                             "text": seg.czech_text, "language": "Czech",
                             "target_seconds": payload["target_seconds"],
                             "seed": 1234 + int(seg.seed_variant)})
                mapping[sid] = {"segment_id": seg.id, "payload": payload}
            if not rows:
                return {"exported": 0, "skipped": skipped}
            # RC2 requires the upgraded Kaggle notebook. A distinct schema
            # prevents silently ignoring per-segment seeds and reusing a bad take.
            manifest = {"schema_version": 2 if seeded_job else 1,
                        "job_id": uuid.uuid4().hex,
                        "voices": voices,
                        "segments": rows if seeded_job else [
                            {k: v for k, v in row.items() if k != "seed"}
                            for row in rows
                        ]}
            if seeded_job:
                manifest["sampling_contract"] = "moss-rc2-seed-per-segment"
            z.writestr("manifest.json", json.dumps(manifest, ensure_ascii=False))
        target.replace(path)
    # Keep local cache identities outside the uploaded archive.
    sidecar = path.with_suffix(".local.json")
    sidecar.write_text(json.dumps({"job_id": manifest["job_id"],
        "input_sha256": sha256_file(path), "mapping": mapping},
        ensure_ascii=False, indent=2), encoding="utf-8")
    summary = {"exported": len(rows), "skipped": skipped}
    if manifest["schema_version"] == 2:
        summary["cloud_protocol"] = "RC2"
    return summary


def import_result(job_path, result_path, segments, session, cache, available_seconds):
    job_path = Path(job_path)
    local = json.loads(job_path.with_suffix(".local.json").read_text(encoding="utf-8"))
    if sha256_file(job_path) != local["input_sha256"]:
        raise ValueError("Vstupní ZIP byl změněn.")
    current = {s.id: payload_for(s, session, available_seconds(segments, i))
               for i, s in enumerate(segments)}
    mapping = local["mapping"]
    imported = skipped = failed = 0
    with zipfile.ZipFile(result_path) as z, tempfile.TemporaryDirectory() as tmp:
        names = z.namelist()
        if len(names) != len(set(names)):
            raise ValueError("Duplicitní soubory v ZIP.")
        meta = json.loads(z.read("manifest.json"))
        with zipfile.ZipFile(job_path) as input_zip:
            source = json.loads(input_zip.read("manifest.json"))
        schema = source["schema_version"]
        expected = {"schema_version": schema, "job_id": local["job_id"],
                    "input_sha256": local["input_sha256"],
                    "tts_revision": TTS_REV, "codec_revision": CODEC_REV}
        if schema == 2:
            expected["sampling_contract"] = "moss-rc2-seed-per-segment"
            expected["seeds"] = {
                row["id"]: row["seed"] for row in source["segments"]
            }
        for field, value in expected.items():
            if meta.get(field) != value:
                raise ValueError(f"Nesoulad {field}: očekáváno {value}, výsledek {meta.get(field)}. "
                                 "Zkontrolujte aktuální zakázku a dataset Kaggle.")
        results = meta["results"]
        if set(results) != set(mapping):
            raise ValueError("Nesouhlasí seznam replik.")
        staged = []
        for sid, item in mapping.items():
            payload = item["payload"]
            if current.get(item["segment_id"]) != payload:
                skipped += 1
                continue
            if results[sid]["status"] != "ok":
                failed += 1
                continue
            if not sid.isascii() or not sid.isdigit():
                raise ValueError("Neplatné ID výsledku.")
            member = f"audio/{sid}.wav"
            info = z.getinfo(member)
            if info.file_size > 128 * 1024 * 1024:
                raise ValueError("Příliš velký WAV.")
            wav = Path(tmp) / f"{sid}.wav"
            wav.write_bytes(z.read(info))
            if not valid_wav(wav, payload["target_seconds"]):
                failed += 1
                continue
            staged.append((payload, wav))
        for payload, wav in staged:
            if cache_valid(cache, payload, payload["target_seconds"]):
                skipped += 1
                continue
            cache.store(payload, wav, {"provider_id": "moss-kaggle",
                        "device": "cuda", "job_id": local["job_id"]})
            imported += 1
    return {"imported": imported, "skipped": skipped, "failed": failed}
