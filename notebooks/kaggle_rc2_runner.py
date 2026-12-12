"""Kaggle RC2 MOSS GPU runner with explicit per-segment generation seeds.

Usage in a Kaggle GPU notebook:
    %run /kaggle/working/kaggle_rc2_runner.py --job /kaggle/input/.../dub_job.dubjob

Install compatible torch, transformers, soundfile and OpenMOSS dependencies first.
The legacy RC1 notebook must NOT be used for RC2 jobs.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
import time
import traceback
import wave
import zipfile
from pathlib import Path

from kaggle_interchange import finish_manifest, seed_for_segment, select_job

MODEL_ID = "OpenMOSS-Team/MOSS-TTS-Local-Transformer-v1.5"
TTS_REV = "d6c6076c164060c822fbc6ef9fce409cb5f99cc6"
CODEC_REV = "f6e20e543b33d2c252a7ef71bdf8aa71e5ff9169"


def run(job: str, output: str, device: str = "cuda"):
    import torch
    import soundfile as sf
    from transformers import AutoModel, AutoProcessor

    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("RC2 runner requires a Kaggle GPU runtime (CUDA unavailable).")
    path, digest, manifest = select_job(explicit=job)
    if manifest["schema_version"] != 2:
        raise ValueError("This runner expects an RC2 seeded job.")
    if manifest.get("sampling_contract") != "moss-rc2-seed-per-segment":
        raise ValueError("Unsupported sampling contract.")
    torch.set_num_threads(8)
    dtype = torch.float16 if device == "cuda" else torch.float32
    print("Loading OpenMOSS model", MODEL_ID, "on", device, flush=True)
    processor = AutoProcessor.from_pretrained(MODEL_ID, trust_remote_code=True)
    processor.audio_tokenizer = processor.audio_tokenizer.to(device)
    model = AutoModel.from_pretrained(
        MODEL_ID, trust_remote_code=True, attn_implementation="eager",
        dtype=dtype, low_cpu_mem_usage=True,
    ).to(device)
    model.eval()
    reference_codes = {}
    results = {}
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "r") as source, zipfile.ZipFile(
        output, "w", compression=zipfile.ZIP_DEFLATED
    ) as dest:
        voices = {voice["id"]: voice["file"] for voice in manifest["voices"]}
        for number, item in enumerate(manifest["segments"], 1):
            segment_id = item["id"]
            seed = seed_for_segment(manifest, item)
            print(f"[{number}/{len(manifest['segments'])}] {segment_id} seed={seed}", flush=True)
            try:
                voice_file = voices[item["voice_id"]]
                if voice_file not in reference_codes:
                    samples, sampling_rate = sf.read(
                        io.BytesIO(source.read(voice_file)), dtype="float32", always_2d=True
                    )
                    if samples.shape[0] == 0:
                        raise ValueError("Empty reference audio")
                    waveform = torch.from_numpy(samples.T.copy())
                    with torch.inference_mode():
                        reference_codes[voice_file] = processor.encode_audios_from_wav(
                            [waveform], sampling_rate=int(sampling_rate)
                        )[0]
                torch.manual_seed(seed)
                if device == "cuda":
                    torch.cuda.manual_seed_all(seed)
                request = processor(
                    [[processor.build_user_message(
                        text=item["text"], language="Czech",
                        reference=[reference_codes[voice_file]],
                    )]], mode="generation",
                )
                target = float(item["target_seconds"])
                if not 0 < target < 36000:
                    raise ValueError("Invalid target duration")
                max_duration = max(3.5, target * 1.8 + 1.0)
                max_tokens = max(64, min(2048, int(max_duration * 12.5) + 12))
                started = time.monotonic()
                with torch.inference_mode():
                    tokens = model.generate(
                        input_ids=request["input_ids"].to(device),
                        attention_mask=request["attention_mask"].to(device),
                        max_new_tokens=max_tokens, do_sample=True,
                        audio_temperature=1.7, audio_top_p=0.8, audio_top_k=25,
                        audio_repetition_penalty=1.0,
                    )
                    decoded = processor.decode(tokens)
                message = next(
                    (part for part in decoded if part is not None and part.audio_codes_list),
                    None,
                )
                if message is None:
                    raise RuntimeError("MOSS generated no audio")
                audio = message.audio_codes_list[0].detach().cpu()
                if audio.ndim == 1:
                    audio = audio.unsqueeze(0)
                if audio.ndim != 2:
                    raise ValueError("Unexpected MOSS audio output shape")
                buffer = io.BytesIO()
                sf.write(buffer, audio.float().numpy().T,
                         int(processor.model_config.sampling_rate),
                         format="WAV", subtype="PCM_16")
                buffer.seek(0)
                with wave.open(buffer, "rb") as wav:
                    duration = wav.getnframes() / wav.getframerate()
                if duration > max_duration:
                    raise ValueError(f"Generated take too long: {duration:.2f} s")
                dest.writestr(f"audio/{segment_id}.wav", buffer.getvalue())
                results[segment_id] = {"status": "ok"}
                print(f"  {duration:.2f}s audio in {time.monotonic()-started:.1f}s", flush=True)
            except Exception as exc:
                results[segment_id] = {"status": "error", "message": str(exc)}
                traceback.print_exc()
        meta = finish_manifest(
            manifest, source_sha256=digest, results=results,
            tts_revision=TTS_REV, codec_revision=CODEC_REV,
        )
        dest.writestr("manifest.json", json.dumps(meta, ensure_ascii=False))
    print("Completed:", output, "results:",
          {sid: value["status"] for sid, value in results.items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Kaggle MOSS RC2 seeded dubbing runner")
    parser.add_argument("--job", required=True, help="Absolute path of the .dubjob archive")
    parser.add_argument("--output", default="/kaggle/working/dub_result.zip")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    args = parser.parse_args()
    run(args.job, args.output, args.device)
