"""Isolated MOSS 4B worker; stdout is newline-delimited JSON only."""
from __future__ import annotations

import json
import sys
import time
import traceback
from pathlib import Path


def emit(payload):
    print(json.dumps(payload, ensure_ascii=False), flush=True)



def encode_reference_with_soundfile(processor, wav_path, torch_module, sf_module):
    """Use MOSS tensor input instead of its torchaudio.load/TorchCodec path.

    The processor itself handles resampling from the WAV sampling rate.
    """
    samples, sample_rate = sf_module.read(
        str(wav_path), dtype="float32", always_2d=True)
    if samples.shape[0] == 0:
        raise ValueError(f"Referenční WAV je prázdný: {wav_path}")
    # SoundFile is [frames, channels]; MOSS expects [channels, frames].
    waveform = torch_module.from_numpy(samples.T.copy())
    with torch_module.inference_mode():
        return processor.encode_audios_from_wav(
            [waveform], sampling_rate=int(sample_rate))[0]


def run():
    import torch
    import soundfile as sf
    from transformers import AutoModel, AutoProcessor

    model_id = "OpenMOSS-Team/MOSS-TTS-Local-Transformer-v1.5"
    torch.set_num_threads(8)
    processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
    processor.audio_tokenizer = processor.audio_tokenizer.to("cpu")
    model = AutoModel.from_pretrained(
        model_id, trust_remote_code=True, attn_implementation="eager",
        dtype=torch.float32, low_cpu_mem_usage=True,
    ).to("cpu")
    model.eval()
    emit({"type": "ready", "device": "cpu"})
    reference_cache = {}
    for line in sys.stdin:
        request = {}
        try:
            request = json.loads(line)
            if request.get("op") == "shutdown":
                return
            if request.get("op") != "synthesize":
                raise ValueError("Neznámá operace MOSS.")
            text = str(request.get("text") or "").strip()
            if not text:
                raise ValueError("Prázdná česká replika.")
            params = {"text": text, "language": "Czech"}
            reference = request.get("reference")
            if reference:
                wav_path = Path(reference).resolve()
                stat = wav_path.stat()
                key = (str(wav_path), stat.st_size, stat.st_mtime_ns)
                if key not in reference_cache:
                    # Encode once per WAV/profile during this worker session.
                    # Passing audio codes avoids torchaudio.load -> TorchCodec.
                    reference_cache.clear()
                    reference_cache[key] = encode_reference_with_soundfile(
                        processor, wav_path, torch, sf)
                params["reference"] = [reference_cache[key]]
            started = time.perf_counter()
            torch.manual_seed(int(request.get("seed", 42)))
            batch = processor(
                [[processor.build_user_message(**params)]], mode="generation")
            with torch.inference_mode():
                outputs = model.generate(
                    input_ids=batch["input_ids"].to("cpu"),
                    attention_mask=batch["attention_mask"].to("cpu"),
                    max_new_tokens=int(request.get("max_new_tokens", 512)),
                    do_sample=True, audio_temperature=1.7,
                    audio_top_p=0.8, audio_top_k=25,
                    audio_repetition_penalty=1.0,
                )
                decoded = processor.decode(outputs)
            message = next(
                (item for item in decoded
                 if item is not None and item.audio_codes_list), None)
            if message is None:
                raise RuntimeError("MOSS nevrátil zvuk.")
            audio = message.audio_codes_list[0].detach().cpu()
            if audio.ndim == 1:
                audio = audio.unsqueeze(0)
            if audio.ndim != 2:
                raise RuntimeError(f"Nečekaný tvar zvuku {tuple(audio.shape)}")
            destination = Path(request["output"])
            destination.parent.mkdir(parents=True, exist_ok=True)
            sf.write(str(destination), audio.to(torch.float32).numpy().T,
                     int(processor.model_config.sampling_rate), subtype="PCM_16")
            emit({"type": "result", "request_id": request["request_id"],
                  "seconds": round(time.perf_counter() - started, 2)})
        except Exception as exc:
            traceback.print_exc(file=sys.stderr)
            emit({"type": "error", "request_id": request.get("request_id"),
                  "message": str(exc)})


if __name__ == "__main__":
    try:
        run()
    except Exception as exc:
        traceback.print_exc(file=sys.stderr)
        emit({"type": "error", "message": str(exc)})
