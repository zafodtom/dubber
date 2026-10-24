from __future__ import annotations

import json
import tempfile
import uuid
from dataclasses import asdict
from pathlib import Path
from typing import Callable

from .media import (
    MediaError,
    build_dub_track,
    change_tempo,
    mux_video_cz_only,
    mux_video_dual_audio,
    safe_rmtree,
    trim_edge_silence,
    wav_duration,
)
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
        timing_mode: str = "adaptive",
        verify_tts_text: bool = True,
        fallback_on_mismatch: bool = True,
        fallback_tts_model: str = "gpt-4o-mini-tts-2025-12-15",
        log: LogFn | None = None,
        progress: ProgressFn | None = None,
    ) -> None:
        self.ai = OpenAIService(api_key, text_model=text_model, tts_model=tts_model)
        self.voice = voice
        self.timing_mode = timing_mode
        self.verify_tts_text = verify_tts_text
        self.fallback_on_mismatch = fallback_on_mismatch
        self.fallback_tts_model = fallback_tts_model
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

    @staticmethod
    def _available_seconds(segments: list[DubbingSegment], index: int) -> float:
        seg = segments[index]
        next_start = segments[index + 1].start if index + 1 < len(segments) else None
        own_window = max(0.45, seg.end - seg.start)

        if seg.locked_text:
            # Keep authoritative Czech timing. We only borrow a tiny real gap to
            # avoid an unnecessary hard speed correction.
            extra_gap = 0.12 if next_start is None else min(0.20, max(0.0, next_start - seg.end))
            return max(0.45, own_window + extra_gap - 0.03)

        hard_end = next_start if next_start is not None else seg.end + 0.70
        return max(0.45, hard_end - seg.start - 0.05)

    @staticmethod
    def _timing_correction(duration: float, target: float) -> str:
        if duration > target:
            pct = max(1, int(round((duration / target - 1.0) * 100)))
            return (
                f"The previous take lasted {duration:.2f} seconds but the target is {target:.2f} seconds. "
                f"Speak the exact same text about {pct}% faster through natural articulation and shorter pauses. "
                "Do not sound rushed and do not omit or change any word."
            )
        pct = max(1, int(round((1.0 - duration / target) * 100)))
        return (
            f"The previous take lasted {duration:.2f} seconds but the target is {target:.2f} seconds. "
            f"Speak the exact same text about {pct}% more slowly with natural micro-pauses and phrasing. "
            "Do not add words or artificial silence."
        )

    def render(
        self,
        video: str,
        segments: list[DubbingSegment],
        voice_instruction: str,
        output_dir: str,
        generate_cz_only: bool = True,
    ) -> dict[str, str]:
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        stem = Path(video).stem

        work = Path(tempfile.gettempdir()) / f"dubber_{uuid.uuid4().hex[:8]}"
        audio_dir = work / "a"
        audio_dir.mkdir(parents=True, exist_ok=True)
        self.log(f"Pracovní audio: {work}")
        self.log(
            f"Hlasový engine: {self.ai.tts_model} | hlas: {self.voice} | "
            f"časování: {self.timing_mode} | kontrola textu: {'ano' if self.verify_tts_text else 'ne'} | "
            f"fallback: {self.fallback_tts_model if self.fallback_on_mismatch else 'vypnutý'}"
        )

        write_srt(out_dir / f"{stem}_CZ_dubbing.srt", segments)
        (out_dir / f"{stem}_voice_instruction.txt").write_text(voice_instruction, encoding="utf-8")

        total = max(1, len(segments))
        self.progress(26)

        try:
            with self.ai.speech_session(
                voice=self.voice,
                voice_instruction=voice_instruction,
                log=self.log,
            ) as speech:
                for i, seg in enumerate(segments):
                    available = self._available_seconds(segments, i)
                    self.log(
                        f"TTS {i + 1}/{total}: cíl {available:.2f} s | "
                        f"{seg.czech_text[:75]}"
                    )

                    raw = audio_dir / f"{seg.id}r.wav"
                    trimmed = audio_dir / f"{seg.id}t.wav"
                    correction = ""
                    take = None
                    duration = 0.0

                    seg.tts_model_used = self.ai.tts_model
                    seg.fallback_used = False
                    seg.fallback_reason = ""

                    is_realtime = self.ai.tts_model.startswith("gpt-realtime-")
                    fallback_speech = None
                    if is_realtime and self.fallback_on_mismatch:
                        fallback_speech = self.ai.legacy_speech_session(
                            model=self.fallback_tts_model,
                            voice=self.voice,
                            voice_instruction=voice_instruction,
                            log=self.log,
                        )

                    # One corrective retry is enough. If Realtime still refuses or
                    # changes the script, discard that audio and switch this segment
                    # to the legacy text-to-speech endpoint.
                    max_takes = 2 if is_realtime else 2
                    fallback_reason = ""
                    for attempt in range(max_takes):
                        take = speech.synthesize(
                            seg.czech_text,
                            raw,
                            target_seconds=available,
                            local_instruction=seg.delivery,
                            correction_instruction=correction,
                            verify_text=self.verify_tts_text,
                            segment_id=seg.id,
                        )
                        trim_edge_silence(raw, trimmed)
                        duration = wav_duration(trimmed)
                        ratio = duration / available

                        if is_realtime and take.refusal and take.text_match is not True:
                            self.log(
                                f"  Realtime odmítl text. Transkript: {take.transcript[:160]!r}"
                            )
                            fallback_reason = "realtime_refusal"
                            break

                        text_bad = is_realtime and self.verify_tts_text and take.text_match is False
                        if text_bad:
                            self.log(
                                f"  Realtime kontrola textu: neshoda. "
                                f"Transkript: {take.transcript[:160]!r}"
                            )
                            if attempt + 1 < max_takes:
                                correction = (
                                    "The previous take did not match the script exactly. "
                                    "Repeat the user input verbatim, word for word, with no additions or omissions. "
                                    + self._timing_correction(duration, available)
                                )
                                self.log("  Opakuji stejný titulek jednou kvůli přesnosti textu…")
                                continue
                            fallback_reason = "realtime_text_mismatch"
                            break

                        # A shorter take is perfectly valid dubbing: keep its natural
                        # pace and leave the remaining subtitle window silent. Retry
                        # only when speech is too long to fit.
                        timing_retry = (
                            self.timing_mode in {"adaptive", "model_only"}
                            and ratio > 1.12
                        )
                        if timing_retry and attempt + 1 < max_takes:
                            correction = self._timing_correction(duration, available)
                            self.log(
                                f"  Replika je příliš dlouhá: {duration:.2f} s / {available:.2f} s. "
                                "Generuji nový take s rychlejším přirozeným tempem…"
                            )
                            continue
                        break

                    if fallback_reason:
                        if fallback_speech is None:
                            raise RuntimeError(
                                f"Segment {seg.id}: Realtime nevygeneroval přesný text "
                                f"({fallback_reason}) a legacy fallback je vypnutý."
                            )

                        self.log(
                            f"  Fallback: zahazuji Realtime audio a generuji stejný přesný text přes "
                            f"{self.fallback_tts_model}…"
                        )
                        fallback_take = fallback_speech.synthesize(
                            seg.czech_text,
                            raw,
                            target_seconds=available,
                            local_instruction=seg.delivery,
                            correction_instruction="",
                            verify_text=False,
                            segment_id=seg.id,
                        )
                        trim_edge_silence(raw, trimmed)
                        duration = wav_duration(trimmed)
                        take = fallback_take
                        seg.tts_model_used = self.fallback_tts_model
                        seg.fallback_used = True
                        seg.fallback_reason = fallback_reason
                        self.log(
                            f"  Fallback hotov: {duration:.2f} s / cíl {available:.2f} s. "
                            "Realtime odmítací audio nebylo použito."
                        )

                    final_audio = audio_dir / f"{seg.id}.wav"
                    post_factor = 1.0
                    if self.timing_mode == "model_only":
                        final_audio.write_bytes(trimmed.read_bytes())
                        if duration > available:
                            self.log(
                                f"  Pouze model: audio je o {duration - available:.2f} s delší než okno; "
                                "FFmpeg tempo záměrně nepoužívám."
                            )
                    else:
                        tolerance = 1.01 if self.timing_mode == "precise" else 1.05
                        if duration > available * tolerance:
                            post_factor = duration / available
                            self.log(
                                f"  Finální jemné dorovnání: {duration:.2f} s -> {available:.2f} s "
                                f"(atempo {post_factor:.3f}×)"
                            )
                            change_tempo(trimmed, final_audio, post_factor)
                        else:
                            final_audio.write_bytes(trimmed.read_bytes())

                    seg.audio_path = str(final_audio)
                    seg.audio_duration = wav_duration(final_audio)
                    seg.speed = post_factor
                    self.progress(26 + int(56 * (i + 1) / total))
        except Exception:
            # Keep the work folder on failure so a generated take can be inspected.
            self.log(f"Pracovní audio ponecháno kvůli chybě: {work}")
            raise

        write_srt(out_dir / f"{stem}_CZ_dubbing.srt", segments)
        project_data = {
            "video": str(Path(video).resolve()),
            "voice": self.voice,
            "tts_model": self.ai.tts_model,
            "timing_mode": self.timing_mode,
            "verify_tts_text": self.verify_tts_text,
            "fallback_on_mismatch": self.fallback_on_mismatch,
            "fallback_tts_model": self.fallback_tts_model,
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

        self.log("Vytvářím hlavní MP4 se dvěma zvukovými stopami…")
        final_dual = out_dir / f"{stem}_CZ_dubbed.mp4"
        mux_video_dual_audio(video, dub_track, final_dual, log=self.log)
        result = {"dual_audio_video": str(final_dual), "audio": str(dub_track)}
        self.progress(96)

        if generate_cz_only:
            self.log("Vytvářím doplňkovou variantu pouze s českým hlasem…")
            cz_only = out_dir / f"{stem}_CZ_only.mp4"
            try:
                mux_video_cz_only(video, dub_track, cz_only, log=self.log)
                result["cz_only_video"] = str(cz_only)
            except MediaError as exc:
                self.log(f"Varování: CZ-only variantu se nepodařilo vytvořit: {exc}")

        safe_rmtree(work)
        self.progress(100)
        self.log("Hotovo – hlavní MP4 obsahuje původní zvuk a český dabing jako dvě samostatné stopy.")
        return result
