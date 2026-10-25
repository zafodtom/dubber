"""Isolated CPU-only MOSS-TTS Local 4B v1.5 comparison for Dubber.

Requires a separate experimental Python environment with torch, soundfile,
transformers and accelerate. No imports from those packages occur in --dry-run.
The existing XTTS environment and Dubber settings are never modified.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import time
from pathlib import Path

MODEL_ID = "OpenMOSS-Team/MOSS-TTS-Local-Transformer-v1.5"
FRAMES_PER_SECOND = 12.5


def load_segments(path: Path, selected_ids: set[str], count: int) -> list[dict]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("format") != "dubber-czech-scenario":
        raise ValueError("Očekávám export českého scénáře Dubberu (*.json).")
    rows = payload.get("segments")
    if not isinstance(rows, list):
        raise ValueError("Ve scénáři chybí seznam segments.")
    found = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Neplatný segment scénáře.")
        seg_id = str(row.get("id", ""))
        if selected_ids and seg_id not in selected_ids:
            continue
        if not str(row.get("czech_text") or "").strip():
            raise ValueError(f"Replika {seg_id} nemá český text.")
        start, end = float(row["start"]), float(row["end"])
        if end <= start:
            raise ValueError(f"Replika {seg_id} má neplatné časování.")
        found.append({
            "id": seg_id,
            "text": row["czech_text"].strip(),
            "seconds": end - start,
        })
        if count and len(found) >= count:
            break
    if not found:
        raise ValueError("Ve scénáři nebyly nalezeny požadované repliky.")
    missing = selected_ids - {row["id"] for row in found}
    if missing:
        raise ValueError("Nenalezená ID replik: " + ", ".join(sorted(missing)))
    return found


def safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]", "_", value)[:50] or "segment"


def frame_count(seconds: float) -> int:
    return max(1, round(seconds * FRAMES_PER_SECOND))


def run(args: argparse.Namespace) -> None:
    if args.reference and not args.reference.is_file():
        raise FileNotFoundError(f"Referenční WAV chybí: {args.reference}")
    rows = load_segments(args.scenario, set(args.ids or []), args.count)
    print(f"MOSS-TTS Local 4B v1.5 | {len(rows)} replik | CPU float32")
    print(f"Model: {MODEL_ID}")
    print(f"Referenční hlas: {args.reference or 'bez reference'}")
    for row in rows:
        print(f"  {row['id']}: {row['seconds']:.2f} s | {row['text']}")
    if args.dry_run:
        print("Pouze kontrola scénáře. Model nebyl načten ani stažen.")
        return

    # Import only when actual generation is explicitly requested.
    import torch
    import soundfile as sf
    from transformers import AutoModel, AutoProcessor

    if args.threads:
        torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    torch.backends.cuda.enable_cudnn_sdp(False)
    print("Načítám model do RAM. První spuštění stáhne modelové váhy (~9 GB).", flush=True)
    load_started = time.perf_counter()
    processor = AutoProcessor.from_pretrained(MODEL_ID, trust_remote_code=True)
    processor.audio_tokenizer = processor.audio_tokenizer.to("cpu")
    model = AutoModel.from_pretrained(
        MODEL_ID,
        trust_remote_code=True,
        attn_implementation="eager",
        torch_dtype=torch.float32,
        low_cpu_mem_usage=True,
    ).to("cpu")
    model.eval()
    print(f"Model načten za {time.perf_counter() - load_started:.1f} s.", flush=True)

    args.output.mkdir(parents=True, exist_ok=True)
    report = {
        "model": MODEL_ID,
        "device": "cpu",
        "reference": str(args.reference) if args.reference else None,
        "duration_control": bool(args.duration_control),
        "results": [],
    }
    for i, row in enumerate(rows, 1):
        print(f"[{i}/{len(rows)}] Generuji {row['id']}...", flush=True)
        kwargs = {"text": row["text"], "language": "Czech"}
        if args.reference:
            kwargs["reference"] = [str(args.reference.resolve())]
        if args.duration_control:
            kwargs["tokens"] = frame_count(row["seconds"])
        conversation = [[processor.build_user_message(**kwargs)]]
        batch = processor(conversation, mode="generation")
        started = time.perf_counter()
        with torch.inference_mode():
            outputs = model.generate(
                input_ids=batch["input_ids"].to("cpu"),
                attention_mask=batch["attention_mask"].to("cpu"),
                max_new_tokens=args.max_new_tokens,
                do_sample=True,
                audio_temperature=1.7,
                audio_top_p=0.8,
                audio_top_k=25,
                audio_repetition_penalty=1.0,
            )
            decoded = processor.decode(outputs)
        message = next((x for x in decoded if x is not None and x.audio_codes_list), None)
        if message is None:
            raise RuntimeError(f"MOSS-TTS nevrátil audio pro repliku {row['id']}.")
        audio = message.audio_codes_list[0].detach().cpu()
        if audio.ndim == 1:
            audio = audio.unsqueeze(0)
        if audio.ndim != 2:
            raise RuntimeError(f"Neočekávaný tvar audio tensoru: {tuple(audio.shape)}")
        path = args.output / f"{safe_name(row['id'])}_moss.wav"
        sample_rate = int(processor.model_config.sampling_rate)
        # SoundFile writes PCM WAV without TorchCodec/FFmpeg DLL dependencies on Windows.
        sf.write(str(path), audio.to(torch.float32).numpy().T, sample_rate, subtype="PCM_16")
        duration = audio.shape[-1] / sample_rate
        elapsed = time.perf_counter() - started
        report["results"].append({
            "id": row["id"], "text": row["text"],
            "target_seconds": row["seconds"],
            "audio_seconds": round(duration, 3),
            "generation_seconds": round(elapsed, 2),
            "wav": str(path),
        })
        # Preserve partial results if a following segment is slow or interrupted.
        (args.output / "comparison.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"  {duration:.2f} s audia za {elapsed:.1f} s | {path}", flush=True)
    print("Dokončeno. Porovnej WAV s odpovídajícími replikami XTTS.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Test MOSS-TTS 4B na českém scénáři Dubberu.")
    parser.add_argument("--scenario", type=Path, required=True)
    parser.add_argument("--reference", type=Path, help="WAV hlasového profilu; jinak přímý hlas modelu.")
    parser.add_argument("--output", type=Path, default=Path("moss_comparison"))
    parser.add_argument("--ids", nargs="+", help="Přesná ID replik, např. 000 001 003.")
    parser.add_argument("--count", type=int, default=3, help="Počet prvních vybraných replik (0 = všechny).")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--duration-control", action="store_true", help="Experiment: vynutit délku pomocí 12,5 tokenu/s.")
    parser.add_argument("--dry-run", action="store_true", help="Ověřit scénář bez instalace/stahování modelu.")
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())
