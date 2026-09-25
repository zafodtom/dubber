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
from .subtitles import build_exact_czech_segments, build_groups, parse_srt, read_transcript, write_srt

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
        en = parse_srt(en_srt)
        if not en:
            raise ValueError("Anglické SRT neobsahuje žádné čitelné titulky.")

        cz = parse_srt(cz_srt) if cz_srt else []
        exact_czech = bool(cz)
        if exact_czech:
            self.log("České SRT nalezeno – používám přesný český text a jeho časování bez přepisování.")
            segments = build_exact_czech_segments(cz, en)
        else:
            self.log("České SRT není zadáno – seskupuji anglické titulky pro automatický překlad…")
            segments = build_groups(en)

        transcript_en = read_transcript(transcript_en_path)
        transcript_cz = read_transcript(transcript_cz_path)

        self.progress(8)
        self.log(f"Připraveno {len(segments)} mluvených úseků. Analyzuji styl videa…")
        voice_instruction = self.ai.analyze_voice(transcript_en, transcript_cz, segments)
        self.progress(14)

        if exact_czech:
            self.log("Český text je uzamčen podle SRT; OpenAI jej nebude překládat, upravovat ani zkracovat.")
            self.progress(25)
        else:
            self.log("Upravuji automaticky přeložené české texty pro dabing a návaznost…")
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

            next_start = segments[i + 1].start if i + 1 < len(segments) else None
            own_window = max(0.45, seg.end - seg.start)

            if seg.locked_text:
                # Exact-CZ mode: respect the subtitle's own window first, but allow
                # at most 0.60 s of a real gap before the next subtitle. This avoids
                # unnecessary robotic speeding while keeping subsequent cues aligned.
                if next_start is None:
                    extra_gap = 0.35
                else:
                    extra_gap = min(0.60, max(0.0, next_start - seg.end))
                available = max(0.45, own_window + extra_gap - 0.03)
            else:
                hard_end = next_start if next_start is not None else seg.end + 0.70
                available = max(0.45, hard_end - seg.start - 0.05)

            raw = audio_dir / f"{seg.id}r.wav"
            trimmed = audio_dir / f"{seg.id}t.wav"
            instructions = voice_instruction.strip()
            if seg.delivery:
                instructions += f" Segment delivery: {seg.delivery}"

            if seg.locked_text:
                # Never rewrite exact Czech subtitles. Generate once, preserve every
                # word, then solve an overlong clip only by changing its tempo.
                self.ai.synthesize(seg.czech_text, raw, self.voice, instructions)
                trim_edge_silence(raw, trimmed)
                duration = wav_duration(trimmed)
            else:
                # Automatic-translation mode may still shorten wording before tempo
                # correction, because no user-provided Czech script is being locked.
                for attempt in range(3):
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
                mode = "přesný CZ text – pouze tempo" if seg.locked_text else "časové dorovnání"
                self.log(
                    f"  {mode}: {duration:.2f} s -> {available:.2f} s "
                    f"({factor:.3f}×, text beze změny)"
                )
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

        safe_rmtree(work)
        self.progress(100)
        self.log("Hotovo – hlavní výstup je dokončen.")
        return result
