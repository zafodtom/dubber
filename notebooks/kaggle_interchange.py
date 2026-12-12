"""Kaggle RC2 interchange helpers; independent of GPU/model initialization."""
import hashlib
import json
import re
import zipfile
from pathlib import Path


def select_job(root="/kaggle/input", explicit=None):
    if explicit:
        candidates = [Path(explicit)]
    else:
        candidates = sorted(Path(root).rglob("*.dubjob"))
    if len(candidates) != 1:
        raise ValueError(f"Expected exactly one .dubjob, found {candidates}. "
                         "Detach old datasets or set explicit path.")
    path = candidates[0]
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    with zipfile.ZipFile(path) as z:
        if len(z.namelist()) != len(set(z.namelist())):
            raise ValueError("Duplicate archive members")
        manifest = json.loads(z.read("manifest.json"))
        schema = manifest.get("schema_version")
        if schema not in (1, 2):
            raise ValueError("Unsupported job schema")
        if schema == 2:
            if manifest.get("sampling_contract") != "moss-rc2-seed-per-segment":
                raise ValueError("Unknown seeded-sampling contract")
            for segment in manifest["segments"]:
                seed = segment.get("seed")
                if type(seed) is not int or not 1 <= seed <= 2**31 - 1:
                    raise ValueError("Invalid per-segment seed")
        if not re.fullmatch(r"[a-zA-Z0-9_-]{1,100}", manifest["job_id"]):
            raise ValueError("Invalid job ID")
        for voice in manifest["voices"]:
            if not re.fullmatch(r"voices/voice_[0-9]+\.wav", voice["file"]):
                raise ValueError("Invalid voice member")
            z.getinfo(voice["file"])
        for member in z.namelist():
            if member != "manifest.json" and not re.fullmatch(r"voices/voice_[0-9]+\.wav", member):
                raise ValueError(f"Unexpected member: {member}")
        if z.testzip() is not None:
            raise ValueError("Corrupt job archive")
    print("Selected:", path)
    print("Job ID:", manifest["job_id"])
    print("SHA256:", digest)
    return path, digest, manifest


def package_versions():
    import importlib.metadata as md
    packages = ("torch", "torchaudio", "torchcodec", "transformers", "accelerate",
                "huggingface_hub", "safetensors", "numpy", "scipy", "librosa",
                "soundfile", "sentencepiece", "tokenizers", "einops", "protobuf")
    versions = {}
    for package in packages:
        try:
            versions[package] = md.version(package)
        except md.PackageNotFoundError:
            versions[package] = "not installed"
    return versions



def seed_for_segment(manifest, segment):
    """Use exactly the seed required by the Dubber RC2 job.

    A Kaggle synthesizer MUST call torch.manual_seed(seed) immediately
    before generating the given segment, not once for the whole batch.
    """
    if manifest["schema_version"] == 2:
        if manifest.get("sampling_contract") != "moss-rc2-seed-per-segment":
            raise ValueError("Unrecognized seed contract")
        seed = segment["seed"]
        if type(seed) is not int or not 1 <= seed <= 2**31 - 1:
            raise ValueError("Invalid seed")
        return seed
    return 1234


def finish_manifest(manifest, *, source_sha256, results, tts_revision, codec_revision):
    """Construct a result envelope, including proof of per-segment seeding.

    Only call once each requested segment has actually been synthesized with
    seed_for_segment(). Publishing the RC2 contract for an RC1 renderer
    violates the protocol and risks an unchanged defective take.
    """
    result = {
        "schema_version": manifest["schema_version"],
        "job_id": manifest["job_id"],
        "input_sha256": source_sha256,
        "tts_revision": tts_revision,
        "codec_revision": codec_revision,
        "results": results,
    }
    if manifest["schema_version"] == 2:
        result["sampling_contract"] = "moss-rc2-seed-per-segment"
        result["seeds"] = {
            segment["id"]: seed_for_segment(manifest, segment)
            for segment in manifest["segments"]
        }
    return result
