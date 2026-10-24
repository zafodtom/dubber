from __future__ import annotations

"""Standalone XTTS-v2 worker.

This file intentionally depends only on the XTTS virtual environment and the
standard library. Dubber communicates with it using one JSON object per line.
All Coqui/PyTorch console output is redirected to stderr so stdout remains a
machine-readable protocol.
"""

import argparse
import contextlib
import importlib.metadata
import json
import os
import sys
import time
import traceback
import wave
from pathlib import Path

MODEL_NAME = "tts_models/multilingual/multi-dataset/xtts_v2"
MODEL_VERSION = "2.0.3"


def _emit(payload: dict) -> None:
    sys.__stdout__.write(json.dumps(payload, ensure_ascii=False) + "\n")
    sys.__stdout__.flush()


def _configure_home(home: Path) -> None:
    home.mkdir(parents=True, exist_ok=True)
    os.environ["TTS_HOME"] = str(home / "tts")
    os.environ["HF_HOME"] = str(home / "huggingface")


def _marker(home: Path) -> Path:
    return home / "model_ready.json"


def _resolve_device(requested: str, torch) -> str:
    requested = (requested or "auto").lower()
    if requested == "cpu":
        return "cpu"

    cuda_ok = bool(torch.cuda.is_available())
    total_gb = 0.0
    if cuda_ok:
        try:
            total_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        except Exception:
            total_gb = 0.0

    if requested == "cuda":
        if not cuda_ok:
            raise RuntimeError("CUDA bylo vyžádáno, ale aktuální PyTorch žádné podporované CUDA zařízení nevidí.")
        if total_gb and total_gb < 6.0:
            raise RuntimeError(
                f"CUDA GPU má jen {total_gb:.1f} GB VRAM. Pro stabilní XTTS-v2 vyžaduje Dubber alespoň 6 GB; použijte CPU."
            )
        return "cuda"

    # Auto is intentionally conservative: old/low-VRAM cards stay on CPU.
    return "cuda" if cuda_ok and total_gb >= 6.0 else "cpu"


def _package_version() -> str:
    try:
        return importlib.metadata.version("coqui-tts")
    except Exception:
        return "unknown"


def _load(home: Path, requested_device: str):
    _configure_home(home)
    with contextlib.redirect_stdout(sys.stderr):
        import torch
        from TTS.api import TTS

        device = _resolve_device(requested_device, torch)
        model = TTS(model_name=MODEL_NAME, progress_bar=False).to(device)

    _marker(home).write_text(
        json.dumps(
            {
                "model": MODEL_NAME,
                "model_version": MODEL_VERSION,
                "coqui_tts": _package_version(),
                "device_last_loaded": device,
                "updated_at": time.time(),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return model, device


def _wav_duration(path: Path) -> float:
    with wave.open(str(path), "rb") as w:
        return w.getnframes() / float(w.getframerate())


def _serve(home: Path, requested_device: str) -> int:
    _emit({"type": "status", "stage": "loading", "message": "Načítám XTTS-v2 model do paměti…"})
    model_api, device = _load(home, requested_device)
    tts_model = model_api.synthesizer.tts_model
    embeddings: dict[str, tuple[object, object]] = {}

    _emit(
        {
            "type": "ready",
            "model": MODEL_NAME,
            "model_version": MODEL_VERSION,
            "coqui_tts": _package_version(),
            "device": device,
        }
    )

    for raw in sys.stdin:
        raw = raw.strip()
        if not raw:
            continue
        try:
            cmd = json.loads(raw)
            op = cmd.get("op")
            request_id = cmd.get("request_id", "")

            if op == "shutdown":
                _emit({"type": "bye", "request_id": request_id})
                return 0

            if op != "synthesize":
                raise ValueError(f"Neznámá XTTS operace: {op}")

            text = str(cmd.get("text") or "")
            output = Path(str(cmd.get("output") or ""))
            reference = Path(str(cmd.get("reference_wav") or ""))
            profile_key = str(cmd.get("profile_key") or reference)
            speed = float(cmd.get("speed", 1.0))
            temperature = float(cmd.get("temperature", 0.85))
            top_p = float(cmd.get("top_p", 0.85))
            top_k = int(cmd.get("top_k", 50))

            if not text:
                raise ValueError("XTTS dostal prázdný text.")
            if not reference.exists():
                raise FileNotFoundError(f"Referenční WAV nebyl nalezen: {reference}")
            if not output:
                raise ValueError("Chybí výstupní WAV.")

            started = time.perf_counter()
            embedding_cached = profile_key in embeddings
            if not embedding_cached:
                with contextlib.redirect_stdout(sys.stderr):
                    gpt_cond_latent, speaker_embedding = tts_model.get_conditioning_latents(
                        audio_path=[str(reference)],
                        gpt_cond_len=12,
                        gpt_cond_chunk_len=4,
                        max_ref_length=10,
                    )
                embeddings[profile_key] = (gpt_cond_latent, speaker_embedding)

            gpt_cond_latent, speaker_embedding = embeddings[profile_key]
            output.parent.mkdir(parents=True, exist_ok=True)
            with contextlib.redirect_stdout(sys.stderr):
                result = tts_model.inference(
                    text=text,
                    language="cs",
                    gpt_cond_latent=gpt_cond_latent,
                    speaker_embedding=speaker_embedding,
                    speed=max(0.5, min(2.0, speed)),
                    temperature=max(0.05, min(1.5, temperature)),
                    top_p=max(0.1, min(1.0, top_p)),
                    top_k=max(1, min(100, top_k)),
                    enable_text_splitting=False,
                )
                model_api.synthesizer.save_wav(wav=result["wav"], path=str(output))

            elapsed = time.perf_counter() - started
            _emit(
                {
                    "type": "result",
                    "request_id": request_id,
                    "output": str(output),
                    "duration": _wav_duration(output),
                    "generation_seconds": elapsed,
                    "device": device,
                    "model": MODEL_NAME,
                    "model_version": MODEL_VERSION,
                    "coqui_tts": _package_version(),
                    "embedding_cached": embedding_cached,
                }
            )
        except Exception as exc:
            _emit(
                {
                    "type": "error",
                    "request_id": locals().get("request_id", ""),
                    "message": str(exc),
                    "traceback": traceback.format_exc(),
                }
            )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["probe", "download", "serve"], required=True)
    parser.add_argument("--home", required=True)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()

    home = Path(args.home)
    _configure_home(home)

    if args.mode == "probe":
        _emit(
            {
                "type": "probe",
                "ready": _marker(home).exists(),
                "marker": json.loads(_marker(home).read_text(encoding="utf-8")) if _marker(home).exists() else None,
                "coqui_tts": _package_version(),
            }
        )
        return 0

    if args.mode == "download":
        if os.environ.get("COQUI_TOS_AGREED") != "1":
            _emit({"type": "error", "message": "XTTS-v2 vyžaduje odsouhlasení Coqui Public Model License."})
            return 2
        try:
            _, device = _load(home, args.device)
            _emit(
                {
                    "type": "downloaded",
                    "ready": True,
                    "device": device,
                    "model": MODEL_NAME,
                    "model_version": MODEL_VERSION,
                    "coqui_tts": _package_version(),
                }
            )
            return 0
        except Exception as exc:
            _emit({"type": "error", "message": str(exc), "traceback": traceback.format_exc()})
            return 1

    if not _marker(home).exists():
        _emit({"type": "error", "message": "XTTS-v2 model není připraven. Nejprve jej nainstalujte v Dubberu."})
        return 3
    return _serve(home, args.device)


if __name__ == "__main__":
    raise SystemExit(main())
