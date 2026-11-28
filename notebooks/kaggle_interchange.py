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
        if manifest.get("schema_version") != 1:
            raise ValueError("Unsupported job schema")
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
