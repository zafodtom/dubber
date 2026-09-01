from __future__ import annotations

import json
import tempfile
import uuid
from dataclasses import asdict
from pathlib import Path
from typing import Callable

from .media import MediaError, build_dub_track, change_tempo, mux_video, safe_rmtree, trim_edge_silence, wav_duration
from .models import DubbingSegment
from .openai_service import OpenAIService
from .subtitles import build_groups, parse_srt, read_transcript, write_srt

LogFn = Callable[[str], None]
ProgressFn = Callable[[int], None]


class DubberPipeline:
    def __init__(
        self,
        api_key: str,
        text_model: str,
        tts_model: str,
        voice: str,
        log: LogFn | None = None,
        progress: ProgressFn | None = None,
    ) -> None:
        self.ai = OpenAIService(api_key, text_model=text_model, tts_model=tts_model)
        self.voice = voice
        self.log = log or (lambda _: None)
        self.progress = progress or (lambda _: None)

    def prepare(
        self,
        en_srt: str,
        cz_srt: str | None,
        transcript_en_path: str | None,
        transcript_cz_path: str | None,
    ) -> tuple[list[DubbingSegment], str]:
        self.progress(2)
        self.log("Načítám a seskupuji titulky do přirozených mluvených úseků…")
        en = parse_srt(en_srt)
        if not en:
            raise ValueError("Anglické SRT neobsahuje žádné čitelné titulky.")
        cz = parse_srt(cz_srt) if cz_srt else []
        segments = build_groups(en, cz)
        transcript_en = read_transcript(transcript_en_path)
        transcript_cz = read_transcript(transcript_cz_path)

        self.progress(8)
        self.log(f"Připraveno {len(segments)} mluvených úseků. Analyzuji styl videa…")
        voice_instruction = self.ai.analyze_voice(transcript_en, transcript_cz, segments)
        self.progress(14)
        self.log("Upravuji české texty pro dabing, návaznost a dostupné časování…")
        self.ai.polish_segments(segments, transcript_en, transcript_cz, log=self.log)
        self.progress(25)
        return segments, voice_instruction

    def render(
        self,
        video: str,
        segments: list[DubbingSegment],
        voice_instruction: str,
        output_dir: str,
        original_db: float = -22.0,
        generate_cz_only: bool = True,
    ) -> dict[str, str]:
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        stem = Path(video).stem

        # IMPORTANT on Windows: never include the (possibly very long) video stem
        # in every temporary audio path. build_dub_track passes all segment paths
        # to one FFmpeg process and CreateProcess has a finite command-line length.
        work = Path(tempfile.gettempdir()) / f"dubber_{uuid.uuid4().hex[:8]}"
        audio_dir = work / "a"
        audio_dir.mkdir(parents=True, exist_ok=True)
        self.log(f"Pracovní audio: {work}")

        write_srt(out_dir / f"{stem}_CZ_dubbing.srt", segments)
        (out_dir / f"{stem}_voice_instruction.txt").write_text(voice_instruction, encoding="utf-8")

        total = max(1, len(segments))
        self.progress(26)
        for i, seg in enumerate(segments):
            self.log(f"TTS {i + 1}/{total}: {seg.czech_text[:75]}")
            next_start = segments[i + 1].start if i + 1 < len(segments) else seg.end + 0.7
            available = max(0.45, next_start - seg.start - 0.05)

            # Up to two language-level shorten/regenerate attempts before changing tempo.
            for attempt in range(3):
                raw = audio_dir / f"{seg.id}r.wav"
                trimmed = audio_dir / f"{seg.id}t.wav"
                instructions = voice_instruction.strip()
                if seg.delivery:
                    instructions += f" Segment delivery: {seg.delivery}"
                self.ai.synthesize(seg.czech_text, raw, self.voice, instructions)
                trim_edge_silence(raw, trimmed)
                duration = wav_duration(trimmed)

                if duration <= available * 1.18 or attempt == 2:
                    break
                self.log(
                    f"  Replika {seg.id} je dlouhá ({duration:.2f} s / {available:.2f} s), "
                    "zkouším kratší formulaci…"
                )
                seg.czech_text = self.ai.shorten_segment(seg, target_seconds=available * 0.95)

            final_audio = audio_dir / f"{seg.id}.wav"
            factor = 1.0
            if duration > available:
                factor = duration / available
                self.log(f"  Časové dorovnání repliky {seg.id}: {factor:.3f}×")
                change_tempo(trimmed, final_audio, factor)
            else:
                final_audio.write_bytes(trimmed.read_bytes())

            seg.audio_path = str(final_audio)
            seg.audio_duration = wav_duration(final_audio)
            seg.speed = factor
            self.progress(26 + int(56 * (i + 1) / total))

        write_srt(out_dir / f"{stem}_CZ_dubbing.srt", segments)
        project_data = {
            "video": str(Path(video).resolve()),
            "voice": self.voice,
            "voice_instruction": voice_instruction,
            "segments": [asdict(s) for s in segments],
        }
        (out_dir / f"{stem}_dubbing_project.json").write_text(
            json.dumps(project_data, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        self.progress(84)
        self.log("Skládám českou zvukovou stopu…")
        dub_track = out_dir / f"{stem}_CZ_dubbing.wav"
        build_dub_track(segments, dub_track)
        self.progress(90)

        self.log("Vytvářím hlavní výsledné MP4…")
        final_mix = out_dir / f"{stem}_CZ_dubbed.mp4"
        mux_video(video, dub_track, final_mix, original_db=original_db)
        result = {"mixed_video": str(final_mix), "audio": str(dub_track)}
        self.progress(96)

        if generate_cz_only:
            self.log("Vytvářím doplňkovou variantu pouze s českým hlasem…")
            cz_only = out_dir / f"{stem}_CZ_only.mp4"
            try:
                mux_video(video, dub_track, cz_only, original_db=None)
                result["cz_only_video"] = str(cz_only)
            except MediaError as exc:
                self.log(f"Varování: CZ-only variantu se nepodařilo vytvořit: {exc}")

        # Audio segments are no longer needed after the final track is assembled.
        safe_rmtree(work)
        self.progress(100)
        self.log("Hotovo – hlavní výstup je dokončen.")
        return result
