from __future__ import annotations

import json
from contextlib import nullcontext
import re
import shutil
import tempfile
import time
import uuid
from dataclasses import asdict
from pathlib import Path
from typing import Callable

from .media import (
    MediaError,
    build_dub_track,
    bounded_tempo_factor,
    build_mixed_track,
    change_tempo,
    detect_speech_onset,
    detect_xtts_tail_burst,
    match_dub_loudness_to_original,
    natural_slowdown_factor,
    polish_xtts_audio,
    mux_video_cz_only,
    mux_video_dual_audio,
    mux_video_mixed,
    mux_video_three_audio,
    safe_rmtree,
    soften_xtts_tail,
    transfer_source_pause_rhythm,
    trim_edge_silence,
    wav_duration,
    plan_dub_timing,
    source_video_duration,
)
from .models import DubbingSegment
from .subtitle_alignment import apply_czech_translation
from .semantic_alignment import align_czech_semantically
from .openai_service import OpenAIService
from .subtitles import (
    build_descript_vtt_segments, build_exact_czech_segments, build_groups,
    parse_descript_vtt, parse_descript_srt, parse_srt, read_transcript, write_srt,
)
from .tts_cache import TTSCache
from .tts_provider import GenerationCancelled, TTSTake, TTSProviderError
from .xtts import XttsProfileStore, XttsSession, default_xtts_home
from .moss import MossSession, moss_max_duration
from .cloud import payload_for as cloud_payload_for

LogFn = Callable[[str], None]
ProgressFn = Callable[[int], None]
CancelFn = Callable[[], bool]


class DubberPipeline:
    def __init__(
        self,
        api_key: str,
        text_model: str,
        xtts_home: str = "",
        xtts_device: str = "auto",
        xtts_default_profile: str = "",
        xtts_speed: float = 1.08,
        xtts_compact_pauses: bool = True,
        match_srt_duration: bool = True,
        natural_voice_mode: bool = False,
        adapt_czech_timing: bool = False,
        ai_directing: bool = False,
        loudness_match: bool = True,
        loudness_offset_lu: float = 0.0,
        max_tempo_factor: float = 1.25,
        cache_enabled: bool = True,
        force_segment_ids: set[str] | None = None,
        tts_provider: str = "xtts",
        cancel: CancelFn | None = None,
        log: LogFn | None = None,
        progress: ProgressFn | None = None,
    ) -> None:
        self.api_key = api_key.strip()
        self.text_model = text_model
        self.ai = OpenAIService(self.api_key, text_model=text_model) if self.api_key else None
        self.xtts_home = str(Path(xtts_home) if xtts_home else default_xtts_home())
        self.xtts_device = xtts_device
        self.xtts_default_profile = xtts_default_profile
        self.xtts_speed = max(0.5, min(1.5, float(xtts_speed)))
        self.xtts_compact_pauses = bool(xtts_compact_pauses)
        self.match_srt_duration = bool(match_srt_duration)
        self.natural_voice_mode = bool(natural_voice_mode)
        self.adapt_czech_timing = bool(adapt_czech_timing)
        self.ai_directing = bool(ai_directing)
        self.loudness_match = bool(loudness_match)
        self.loudness_offset_lu = max(-12.0, min(12.0, float(loudness_offset_lu)))
        self.max_tempo_factor = max(1.05, min(4.0, float(max_tempo_factor)))
        self.cache_enabled = bool(cache_enabled)
        self.force_segment_ids = set(force_segment_ids or set())
        self.cancel = cancel or (lambda: False)
        self.log = log or (lambda _: None)
        self.progress = progress or (lambda _: None)
        self.cache = TTSCache()
        self.xtts_profiles = XttsProfileStore().available()
        if tts_provider not in {"xtts", "moss"}:
            raise ValueError("Neznámý hlasový engine.")
        self.tts_provider = tts_provider

    def prepare(
        self,
        en_srt: str,
        cz_srt: str | None,
        transcript_en_path: str | None,
        transcript_cz_path: str | None,
        en_vtt: str | None = None,
        ai_polish_translation: bool = False,
        alignment_method: str = "local",
        output_dir: str | None = None,
        group_short_vtt_units: bool = False,
        ai_speech_structure: bool = False,
    ) -> tuple[list[DubbingSegment], str]:
        self.progress(2)
        vtt_chunks = []
        if en_vtt:
            en, vtt_chunks = parse_descript_vtt(en_vtt)
            self.log(
                f"Descript VTT: načteno {len(en)} bloků a {len(vtt_chunks)} "
                "časovaných částí textu; VTT má přednost před EN SRT."
            )
        else:
            en = parse_descript_srt(en_srt) if en_srt else []
        cz = parse_srt(cz_srt) if cz_srt else []

        structured = None
        if en_vtt and vtt_chunks and ai_speech_structure:
            if self.ai is None:
                raise ValueError("AI členění promluv vyžaduje OpenAI API klíč.")
            from .speech_structure import analyze_speech_structure
            units = build_descript_vtt_segments(en, vtt_chunks, merge_display_cues=False)
            out = Path(output_dir) if output_dir else None
            structured = analyze_speech_structure(
                units, self.ai,
                checkpoint=out/"ai_structure_checkpoint.json" if out else None,
                report=out/"ai_structure_comparison.json" if out else None,
                log=self.log, check_cancel=self._check_cancel, progress=self.progress,
            )
        has_czech_draft = bool(cz)
        if cz and en_vtt and vtt_chunks:
            segments = structured if structured is not None else build_descript_vtt_segments(en, vtt_chunks)
            from .subtitles import vtt_boundary_diagnostics
            self.log(vtt_boundary_diagnostics(en))
            self.log(
                f"VTT: {len(en)} zobrazovacích bloků → {len(segments)} dabingových replik. "
                "České SRT je pouze zdroj překladu."
            )
            if alignment_method == "ai":
                if self.ai is None:
                    raise ValueError("Významové párování vyžaduje OpenAI API klíč.")
                segments = align_czech_semantically(
                    cz, segments, self.ai,
                    checkpoint=Path(output_dir)/(
                        "ai_alignment_structured_checkpoint.json" if structured is not None
                        else "ai_alignment_checkpoint.json") if output_dir else None,
                    log=self.log, check_cancel=self._check_cancel, progress=self.progress,
                )
            elif alignment_method == "local":
                segments = apply_czech_translation(cz, segments)
                self.log("Lokální párování podle pořadí slov a interpunkce. "
                         "Před exportem zkontrolujte významové přiřazení.")
            else:
                raise ValueError("Neznámá metoda párování.")
        elif cz:
            segments = build_exact_czech_segments(cz, en)
            self.log("České SRT bez VTT: používám český překlad i časování.")
        elif en:
            if en_vtt and vtt_chunks:
                segments = structured if structured is not None else build_descript_vtt_segments(en, vtt_chunks)
                self.log(
                    f"Descript VTT: vytvořeno {len(segments)} promluv z {len(en)} bloků "
                    "podle časování textu a interpunkce."
                )
            else:
                segments = build_groups(en)
                self.log("Používám seskupování EN SRT/VTT podle časů a vět.")
            speakers = sorted({seg.speaker for seg in segments if seg.speaker})
            if speakers:
                self.log("Descript: nalezeni mluvčí: " + ", ".join(speakers) +
                         ". Hlasové profily přiřaďte ve scénáři před exportem.")
            self.log("České SRT není zadáno – překládám anglický podklad do češtiny.")
        else:
            raise ValueError("Zadejte české SRT, nebo anglické Descript VTT / SRT.")

        # Group only after alignment so the paid per-VTT-unit checkpoint
        # remains compatible with existing projects and the original mapping.
        if en_vtt and vtt_chunks and group_short_vtt_units and structured is None:
            from .subtitles import group_short_speech_units
            before = len(segments)
            if any(not seg.speaker for seg in segments):
                self.log("VTT: chybí označení některých mluvčích; "
                         "zkontrolujte, zda spojené promluvy patří stejnému hlasu.")
            segments = group_short_speech_units(segments)
            self.log(f"VTT souvislé promluvy: {before} → {len(segments)} replik. "
                     "Zachovány krajní časové značky a texty.")

        transcript_en = read_transcript(transcript_en_path)
        transcript_cz = read_transcript(transcript_cz_path)

        self.progress(8)
        if has_czech_draft:
            if ai_polish_translation:
                if self.ai is None:
                    raise ValueError("AI vylepšení českého překladu vyžaduje OpenAI API klíč.")
                self.log("OpenAI: vylepšuji existující český překlad podle anglického kontextu.")
                self.ai.polish_segments(segments, transcript_en, transcript_cz,
                                        log=self.log, preserve_draft_on_error=True,
                                        checkpoint=Path(output_dir)/(
                                            "ai_polish_structured_checkpoint.json" if structured is not None
                                            else "ai_polish_checkpoint.json") if output_dir else None,
                                        check_cancel=self._check_cancel)
            else:
                self.log("AI vylepšení překladu vypnuto – český text ponechán jako návrh.")
            voice_instruction = (
                "Local XTTS-v2 voice profile; exact Czech subtitle text."
                if not en_vtt and not ai_polish_translation
                else "Czech dubbing from existing Czech subtitle translation."
            )
            self.progress(25)
        else:
            if self.ai is None:
                raise ValueError(
                    "Pro překlad z EN do češtiny je potřeba OpenAI API key. "
                    "Pokud dodáte CZ SRT, automatický překlad není potřeba."
                )
            self.log("OpenAI: vytvářím český překlad anglického podkladu…")
            self.ai.polish_segments(segments, transcript_en, transcript_cz,
                                    log=self.log)
            voice_instruction = "Local voice profile; Czech translation prepared by OpenAI."
            self.progress(25)

        if self.ai is not None and self.ai_directing:
            self.log("AI režie: analyzuji kontinuitu a způsob přednesu po překladu…")
            try:
                self.ai.direct_segments(segments, transcript_en, transcript_cz, log=self.log)
                voice_instruction = self.ai.analyze_voice(transcript_en, transcript_cz, segments)
                self.log(f"AI režie: globální hlasový kontext uložen ({len(voice_instruction)} znaků).")
            except Exception as exc:
                self.log(f"AI režie: globální kontext není k dispozici ({exc}); pokračuji bez něj.")

        return segments, voice_instruction

    @staticmethod
    def _delivery_speed_factor(seg: DubbingSegment) -> float:
        """Pace hints are bounded; emotion notes are project metadata only."""
        try:
            direction = json.loads(seg.delivery) if seg.delivery else {}
        except (ValueError, TypeError):
            return 1.0
        if not isinstance(direction, dict):
            return 1.0
        return {"slow": 0.96, "normal": 1.0, "brisk": 1.04}.get(
            str(direction.get("pace", "normal")).lower(), 1.0
        )

    @staticmethod
    def _available_seconds(segments: list[DubbingSegment], index: int) -> float:
        # Subtitle timing is treated as the real speech window. Do not borrow
        # time from the following gap; that would shift dubbing away from the
        # source speaker's actual start/end.
        seg = segments[index]
        return max(0.45, seg.end - seg.start)

    def _check_cancel(self) -> None:
        if self.cancel():
            raise GenerationCancelled()

    def _tts_session(self):
        if self.tts_provider == "moss":
            return MossSession(
                profiles=self.xtts_profiles,
                default_profile=self.xtts_default_profile,
                log=self.log, cancel=self.cancel,
            )
        return self._xtts_session()

    def _xtts_session(self) -> XttsSession:
        return XttsSession(
            home=self.xtts_home,
            device=self.xtts_device,
            profiles=self.xtts_profiles,
            default_profile=self.xtts_default_profile,
            log=self.log,
            cancel=self.cancel,
        )

    def _cache_payload(
        self,
        *,
        seg: DubbingSegment,
        session: XttsSession,
        speed: float,
        seed_variant: int = 0,
    ) -> dict:
        profile_name = seg.voice_profile or self.xtts_default_profile
        return {
            "schema": 3,
            "text": seg.czech_text,
            "provider": "xtts",
            "model": session.model_id,
            "profile": session.profile_identity(profile_name),
            "language": "cs",
            "speed": round(float(speed), 4),
            **({"seed_variant": seed_variant} if seed_variant else {}),
        }

    def _synthesize_cached(
        self,
        *,
        session: XttsSession,
        seg: DubbingSegment,
        raw: Path,
        available: float,
        speed: float,
        seed_variant: int = 0,
    ) -> tuple[TTSTake, str]:
        payload = self._cache_payload(seg=seg, session=session, speed=speed, seed_variant=seed_variant)
        cache_key = self.cache.key(payload)

        if self.cache_enabled and seg.id not in self.force_segment_ids:
            meta = self.cache.restore(payload, raw)
            if meta is not None:
                take = TTSTake(
                    transcript="",
                    text_match=None,
                    refusal=False,
                    provider_id="xtts",
                    model_id=str(meta.get("model_id") or session.model_id),
                    device=str(meta.get("device") or session.device),
                    generation_seconds=0.0,
                    cache_hit=True,
                )
                self.log(f"  Cache HIT: {cache_key[:12]} (xtts/{take.model_id})")
                return take, cache_key

        started = time.perf_counter()
        take = session.synthesize(
            seg.czech_text,
            raw,
            target_seconds=available,
            segment_id=seg.id,
            voice_profile=seg.voice_profile or self.xtts_default_profile,
            speed=speed,
            seed_variant=seed_variant,
        )
        if not take.generation_seconds:
            take.generation_seconds = time.perf_counter() - started

        if self.cache_enabled:
            self.cache.store(
                payload,
                raw,
                {
                    "provider_id": "xtts",
                    "model_id": take.model_id,
                    "device": take.device,
                    "generation_seconds": take.generation_seconds,
                },
            )
        return take, cache_key

    def _save_project(
        self,
        *,
        path: Path,
        video: str,
        voice_instruction: str,
        segments: list[DubbingSegment],
    ) -> None:
        project_data = {
            "video": str(Path(video).resolve()),
            "tts_provider": self.tts_provider,
            "text_model": self.text_model,
            "xtts_home": self.xtts_home,
            "xtts_device": self.xtts_device,
            "xtts_default_profile": self.xtts_default_profile,
            "xtts_speed": self.xtts_speed,
            "xtts_compact_pauses": self.xtts_compact_pauses,
            "match_srt_duration": self.match_srt_duration,
            "natural_voice_mode": self.natural_voice_mode,
            "adapt_czech_timing": self.adapt_czech_timing,
            "ai_directing": self.ai_directing,
            "loudness_match": self.loudness_match,
            "loudness_offset_lu": self.loudness_offset_lu,
            "max_tempo_factor": self.max_tempo_factor,
            "cache_enabled": self.cache_enabled,
            "voice_instruction": voice_instruction,
            "segments": [asdict(s) for s in segments],
        }
        path.write_text(json.dumps(project_data, ensure_ascii=False, indent=2), encoding="utf-8")

    @staticmethod
    def _output_stem(out_dir: Path, video: str, profile: str, segment_limit: int) -> str:
        """Keep different voices, previews and repeated runs independent."""
        voice = re.sub(r"[^a-zA-Z0-9_-]+", "_", str(profile or "").strip()).strip("_") or "voice"
        voice = voice[:48]
        base = f"{Path(video).stem}_CZ_{voice}"
        if segment_limit:
            base += f"_test{segment_limit}"
        candidate = base
        index = 2
        while any((out_dir / (candidate + suffix)).exists() for suffix in (
            "_CZ_dubbed.mp4", "_CZ_dubbing.wav", "_CZ_mix.wav",
            "_CZ_dubbing.srt", "_dubbing_project.json", "_voice_instruction.txt",
        )):
            candidate = f"{base}_{index}"
            index += 1
        return candidate

    def _moss_repair_plan(self, duration: float, available: float, index: int, total: int) -> tuple[int, float]:
        """Choose low-cost text corrections after a measured MOSS take.

        Very short standalone clips are poor candidates for repeated costly
        synthesis. The final two clips get a tighter duration target because
        any remaining overflow can invalidate the whole video.
        """
        if not self.adapt_czech_timing or self.ai is None:
            return 0, available
        tail = index >= total - 2
        if duration <= available * self.max_tempo_factor * 1.025:
            return 0, available
        if available < 1.35 and not tail:
            return 0, available
        retries = 2 if tail or duration > available * 1.65 else 1
        target = available * (0.78 if tail else 0.94)
        return retries, target

    def repair_moss_timing(self, segments: list[DubbingSegment]) -> dict[str, int]:
        """Propose concise Czech lines using measured cached speech durations.

        This phase never loads MOSS or changes existing cached WAVs. Only
        changed text produces a new cache key at the subsequent render.
        """
        if self.tts_provider != "moss":
            raise ValueError("Oprava délky je určena pro MOSS.")
        if self.ai is None:
            raise ValueError("Pro přeformulování je potřeba OpenAI API key.")
        changed = 0
        unresolved = 0
        ordered = sorted(segments, key=lambda s: (s.start, s.id))
        for i, seg in enumerate(ordered):
            self._check_cancel()
            if not seg.czech_text.strip():
                continue
            duration = max(0.0, float(seg.audio_duration))
            if not duration:
                # Missing speech requires re-generation, not a guessed rewrite.
                unresolved += 1
                self.log(f"Oprava [{seg.id}]: chybí audio; použijte přegenerování.")
                continue
            window = max(0.45, seg.end - seg.start)
            if i + 1 < len(ordered):
                window = min(window, max(0.45, ordered[i + 1].start - seg.start))
            if duration <= window * 1.08:
                continue
            if seg.locked_text:
                unresolved += 1
                self.log(f"Oprava [{seg.id}]: text je uzamčen, přeskočeno.")
                continue
            try:
                candidate = self.ai.retime_czech_segment(
                    seg, actual_seconds=duration, target_seconds=window
                ).strip()
            except Exception as exc:
                unresolved += 1
                self.log(f"Oprava [{seg.id}]: přeformulování selhalo: {exc}")
                continue
            if not candidate or candidate == seg.czech_text or len(candidate) >= len(seg.czech_text):
                unresolved += 1
                self.log(f"Oprava [{seg.id}]: bez kratší smysluplné varianty.")
                continue
            old_len = len(seg.czech_text)
            seg.czech_text = candidate
            seg.audio_path = ""
            seg.audio_duration = 0.0
            seg.cache_key = ""
            seg.cache_hit = False
            seg.generation_error = ""
            seg.timing_warning = "Zkrácený text čeká na syntézu."
            changed += 1
            self.log(f"Oprava [{seg.id}]: {old_len} -> {len(candidate)} znaků; "
                     f"původní hlas {duration:.2f} s / okno {window:.2f} s.")
        return {"changed": changed, "unresolved": unresolved}

    def render(
        self,
        video: str,
        segments: list[DubbingSegment],
        voice_instruction: str,
        output_dir: str,
        generate_cz_only: bool = True,
        generate_mixed: bool = True,
        segment_limit: int = 0,
        save_support_files: bool = True,
        reuse_cached_only: bool = False,
        synthesize_only_ids: set[str] | None = None,
    ) -> dict[str, str]:
        if synthesize_only_ids is not None:
            synthesize_only_ids = set(synthesize_only_ids)
            unknown = synthesize_only_ids - {s.id for s in segments}
            if not synthesize_only_ids or unknown:
                raise ValueError(f"Neplatný výběr replik pro regeneraci: {sorted(unknown)}")
            if reuse_cached_only:
                raise ValueError("Samostatnou regeneraci nelze kombinovat se sestavením z cache.")
        if reuse_cached_only and self.tts_provider != "moss":
            raise ValueError("Sestavení pouze z cache je zatím dostupné pro MOSS.")
        if reuse_cached_only:
            self.cache_enabled = True
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        output_profile = (f"MOSS_{self.xtts_default_profile}"
                          if self.tts_provider == "moss" else self.xtts_default_profile)
        stem = self._output_stem(out_dir, video, output_profile, segment_limit)
        self.log(f"Výstupní varianta: {stem}")
        work = Path(tempfile.gettempdir()) / f"dubber_{uuid.uuid4().hex[:8]}"
        audio_dir = work / "a"
        audio_dir.mkdir(parents=True, exist_ok=True)
        # MOSS jobs can run for hours: always preserve the generated project,
        # subtitles and assembled WAVs even if MP4 validation later fails.
        artifact_dir = out_dir if save_support_files or self.tts_provider == "moss" else work
        project_path = artifact_dir / f"{stem}_dubbing_project.json"

        self.log(f"Pracovní audio: {work}")
        self.log(
            f"Hlasový engine: {self.tts_provider.upper()} | zařízení: "
            f"{'cpu' if self.tts_provider == 'moss' else self.xtts_device} | "
            f"profil: {self.xtts_default_profile or '-'} | cache: {'ano' if self.cache_enabled else 'ne'}"
        )

        write_srt(artifact_dir / f"{stem}_CZ_dubbing.srt", segments)
        (artifact_dir / f"{stem}_voice_instruction.txt").write_text(voice_instruction, encoding="utf-8")

        total = max(1, len(segments))
        failed: list[str] = []
        self.progress(26)

        try:
            session = self._tts_session()
            with (nullcontext(session) if reuse_cached_only else session) as speech:
                for i, seg in enumerate(segments):
                    self._check_cancel()
                    if synthesize_only_ids is not None and seg.id not in synthesize_only_ids:
                        # Keep every other line (text, seed, audio metadata,
                        # cache identity) exactly as loaded from the project.
                        continue
                    available = self._available_seconds(segments, i)
                    seg.generation_error = ""
                    seg.timing_warning = ""
                    seg.cache_hit = False
                    seg.fallback_used = False
                    seg.fallback_reason = ""
                    seg.generation_seconds = 0.0

                    if self.tts_provider == "moss":
                        # MOSS has no XTTS-style speed/seed adaptation; one natural
                        # generation per segment, cached by model, text and WAV hash.
                        try:
                            final_audio = audio_dir / f"{seg.id}.wav"
                            profile_name = seg.voice_profile or self.xtts_default_profile
                            # Optional text timing adaptation runs only for a
                            # truly long Czech line. Cache-only rebuild never
                            # changes wording or calls OpenAI.
                            if (not reuse_cached_only and self.adapt_czech_timing
                                    and self.ai is not None and not seg.locked_text):
                                word_count = len(seg.czech_text.split())
                                estimated = word_count / 2.1
                                if word_count >= 5 and estimated > available * self.max_tempo_factor * 1.18:
                                    try:
                                        shorter = self.ai.retime_czech_segment(
                                            seg, actual_seconds=estimated,
                                            target_seconds=available,
                                        ).strip()
                                        if shorter and len(shorter) < len(seg.czech_text):
                                            self.log(
                                                f"MOSS [{seg.id}]: zkrácení CZ textu "
                                                f"{len(seg.czech_text)} -> {len(shorter)} znaků "
                                                "před syntézou."
                                            )
                                            seg.czech_text = shorter
                                    except Exception as exc:
                                        self.log(f"MOSS [{seg.id}]: adaptace textu přeskočena: {exc}")
                            limit = moss_max_duration(available)
                            take = None
                            cache_key = ""
                            # A previous run may have cached a runaway 40.96 s
                            # take. Always validate restored WAVs as well.
                            for attempt in range(3):
                                self._check_cancel()
                                seed_variant = seg.seed_variant + attempt
                                payload = {
                                    "schema": 5, "provider": "moss",
                                    "model": speech.model_id, "text": seg.czech_text,
                                    "profile": speech.profile_identity(profile_name),
                                    "language": "cs", "seed_variant": seed_variant,
                                }
                                cache_key = self.cache.key(payload)
                                restored = (
                                    self.cache.restore(payload, final_audio)
                                    if self.cache_enabled and seg.id not in self.force_segment_ids
                                    else None
                                )
                                if reuse_cached_only and attempt == 0 and restored is None:
                                    # RC2 cloud takes carry their own seed in
                                    # the cache key. Prefer a local candidate
                                    # when one exists, otherwise reuse the
                                    # imported cloud take for that exact seed.
                                    cloud_payload = cloud_payload_for(seg, speech, available)
                                    cloud_meta = self.cache.restore(cloud_payload, final_audio)
                                    if cloud_meta is not None:
                                        restored = cloud_meta
                                        cache_key = self.cache.key(cloud_payload)
                                        self.log(f"MOSS [{seg.id}]: Kaggle cache HIT (seed {seg.seed_variant})")
                                if restored is None:
                                    if reuse_cached_only:
                                        self.log(f"MOSS [{seg.id}]: bez hotového WAV v cache; přeskočeno.")
                                        continue
                                    take = speech.synthesize(
                                        seg.czech_text, final_audio,
                                        target_seconds=available,
                                        segment_id=seg.id, voice_profile=profile_name,
                                        seed_variant=seed_variant,
                                    )
                                else:
                                    take = TTSTake(
                                        provider_id="moss", model_id=speech.model_id,
                                        device="cpu", cache_hit=True,
                                    )
                                duration = wav_duration(final_audio)
                                if duration > limit:
                                    self.log(
                                        f"MOSS [{seg.id}] pokus {attempt+1}/3: "
                                        f"vadná délka {duration:.2f} s "
                                        f"(okno {available:.2f} s, limit {limit:.2f} s)."
                                    )
                                    final_audio.unlink(missing_ok=True)
                                    take = None
                                    # A runaway take must not block text repair:
                                    # retry a meaning-preserving SHORTER line
                                    # before spending CPU on another seed.
                                    if (attempt == 0 and not reuse_cached_only
                                            and self.adapt_czech_timing and self.ai is not None
                                            and not seg.locked_text):
                                        try:
                                            shorter = self.ai.retime_czech_segment(
                                                seg, actual_seconds=duration,
                                                target_seconds=available * 0.85,
                                            ).strip()
                                        except Exception as exc:
                                            self.log(f"MOSS [{seg.id}]: oprava vadného WAV selhala: {exc}")
                                        else:
                                            if shorter and len(shorter) < len(seg.czech_text):
                                                self.log(
                                                    f"MOSS [{seg.id}]: vadný WAV – před dalším "
                                                    f"pokusem měním text {len(seg.czech_text)} "
                                                    f"→ {len(shorter)} znaků."
                                                )
                                                seg.czech_text = shorter
                                    continue
                                if self.cache_enabled and restored is None:
                                    self.cache.store(payload, final_audio, {
                                        "provider_id": "moss",
                                        "model_id": take.model_id,
                                        "device": "cpu",
                                        "generation_seconds": take.generation_seconds,
                                    })
                                # Keep the actual successful seed in the project:
                                # a later cache-only rebuild must not look up
                                # the failed first seed for the revised wording.
                                seg.seed_variant = seed_variant
                                break
                            if take is None:
                                if reuse_cached_only:
                                    raise TTSProviderError(f"Replika {seg.id}: bez platného WAV v cache.", kind="runtime")
                                raise TTSProviderError(
                                    f"Replika {seg.id}: MOSS ani po 3 pokusech "
                                    f"nevytvořil přiměřeně dlouhý hlas "
                                    f"(časové okno {available:.2f} s). "
                                    "Žádný výstup nebyl uříznut.",
                                    kind="runtime",
                                )
                            # Fit measured MOSS speech to the original timing. Rephrase
                            # only when the user enabled adaptation; never truncate speech.
                            if (not reuse_cached_only and self.adapt_czech_timing
                                    and self.ai is not None and not seg.locked_text):
                                retry_budget, text_target = self._moss_repair_plan(
                                    duration, available, i, total,
                                )
                                for revision in range(retry_budget):
                                    if duration <= available * self.max_tempo_factor * 1.025:
                                        break
                                    self._check_cancel()
                                    try:
                                        candidate_text = self.ai.retime_czech_segment(
                                            seg, actual_seconds=duration, target_seconds=text_target,
                                        ).strip()
                                    except Exception as exc:
                                        self.log(f"MOSS [{seg.id}]: korekce textu selhala: {exc}")
                                        break
                                    if (not candidate_text or candidate_text == seg.czech_text
                                            or len(candidate_text) >= len(seg.czech_text)):
                                        self.log(f"MOSS [{seg.id}]: bez smysluplné kratší varianty.")
                                        break
                                    proposal = audio_dir / f"{seg.id}_fit{revision}.wav"
                                    proposal_payload = {
                                        "schema": 5, "provider": "moss", "model": speech.model_id,
                                        "text": candidate_text,
                                        "profile": speech.profile_identity(profile_name),
                                        "language": "cs", "seed_variant": seg.seed_variant,
                                    }
                                    proposal_key = self.cache.key(proposal_payload)
                                    proposal_restored = (
                                        self.cache.restore(proposal_payload, proposal)
                                        if self.cache_enabled and seg.id not in self.force_segment_ids
                                        else None
                                    )
                                    if proposal_restored is None:
                                        proposal_take = speech.synthesize(
                                            candidate_text, proposal,
                                            target_seconds=available, segment_id=seg.id,
                                            voice_profile=profile_name,
                                            seed_variant=seg.seed_variant,
                                        )
                                    else:
                                        proposal_take = TTSTake(
                                            provider_id="moss", model_id=speech.model_id,
                                            device="cpu", cache_hit=True,
                                        )
                                    proposal_duration = wav_duration(proposal)
                                    if (proposal_duration >= duration - 0.10
                                            or proposal_duration > moss_max_duration(available)):
                                        proposal.unlink(missing_ok=True)
                                        self.log(
                                            f"MOSS [{seg.id}]: kratší text nezlepšil délku "
                                            f"({duration:.2f} → {proposal_duration:.2f} s)."
                                        )
                                        break
                                    if self.cache_enabled and not proposal_take.cache_hit:
                                        self.cache.store(proposal_payload, proposal, {
                                            "provider_id": "moss", "model_id": speech.model_id,
                                            "device": "cpu",
                                            "generation_seconds": proposal_take.generation_seconds,
                                        })
                                    shutil.copy2(proposal, final_audio)
                                    proposal.unlink(missing_ok=True)
                                    self.log(
                                        f"MOSS [{seg.id}]: opravena délka {duration:.2f} → "
                                        f"{proposal_duration:.2f} s / okno {available:.2f} s."
                                    )
                                    seg.czech_text = candidate_text
                                    duration = proposal_duration
                                    cache_key = proposal_key
                                    take = proposal_take

                            tempo_applied = 1.0
                            if duration > available * 1.03:
                                tempo_applied = min(duration / available, self.max_tempo_factor)
                                if tempo_applied > 1.001:
                                    faster_audio = audio_dir / f"{seg.id}_tempo.wav"
                                    change_tempo(final_audio, faster_audio, tempo_applied)
                                    shutil.copy2(faster_audio, final_audio)
                                    faster_audio.unlink(missing_ok=True)
                                    duration = wav_duration(final_audio)
                                    self.log(
                                        f"MOSS [{seg.id}]: omezené finální tempo "
                                        f"{tempo_applied:.3f}×; výsledek {duration:.2f}/{available:.2f} s."
                                    )
                            if duration > available * 1.07:
                                seg.timing_warning = (
                                    f"MOSS [{seg.id}]: replika stále přesahuje okno o "
                                    f"{duration - available:.2f} s. "
                                    "Zkontrolujte a případně zkraťte českou formulaci."
                                )
                                self.log("VAROVÁNÍ: " + seg.timing_warning)
                            seg.audio_path = str(final_audio)
                            seg.audio_duration = wav_duration(final_audio)
                            seg.speed = tempo_applied
                            seg.tts_model_used = speech.model_id
                            seg.cache_key = cache_key
                            seg.cache_hit = bool(take.cache_hit)
                            seg.generation_seconds = float(take.generation_seconds)
                            self.log(
                                f"MOSS {i+1}/{total} [{seg.id}]: "
                                f"{seg.audio_duration:.2f}/{available:.2f} s | "
                                f"{'cache HIT' if take.cache_hit else f'CPU {take.generation_seconds:.1f} s'}"
                            )
                        except GenerationCancelled:
                            raise
                        except Exception as exc:
                            seg.audio_path = ""
                            seg.audio_duration = 0.0
                            seg.generation_error = str(exc)
                            failed.append(seg.id)
                            self.log(f"CHYBA MOSS [{seg.id}]: {exc}")
                        self._save_project(
                            path=project_path, video=video,
                            voice_instruction=voice_instruction, segments=segments)
                        self.progress(26 + int(56 * (i + 1) / total))
                        continue

                    profile_label = seg.voice_profile or self.xtts_default_profile
                    self.log(
                        f"TTS {i + 1}/{total}: {len(seg.czech_text)} znaků | cíl {available:.2f} s | "
                        f"{seg.czech_text[:75]}"
                        + (f" | profil {profile_label}" if profile_label else "")
                    )

                    final_audio = audio_dir / f"{seg.id}.wav"
                    best_audio = audio_dir / f"{seg.id}best.wav"
                    native_speed = (1.0 if self.natural_voice_mode else max(0.85, min(1.15,
                        self.xtts_speed * self._delivery_speed_factor(seg))))
                    if seg.delivery:
                        self.log(
                            f"  AI režie: {seg.delivery[:180]} | "
                            f"XTTS speed={native_speed:.3f}×"
                        )
                    take: TTSTake | None = None
                    cache_key = ""
                    best_take: TTSTake | None = None
                    best_cache_key = ""
                    best_duration = 0.0
                    best_raw_duration = 0.0
                    best_pause_compacted = 0.0
                    best_speed = native_speed
                    best_error = float("inf")
                    best_text = seg.czech_text
                    best_seed_variant = seg.seed_variant
                    adaptations_done = 0
                    seed_variant = seg.seed_variant

                    try:
                        for attempt in range(4):
                            self._check_cancel()
                            raw = audio_dir / f"{seg.id}r{attempt}.wav"
                            trimmed = audio_dir / f"{seg.id}t{attempt}.wav"

                            take, cache_key = self._synthesize_cached(
                                session=speech,
                                seg=seg,
                                raw=raw,
                                available=available,
                                speed=native_speed,
                                seed_variant=seed_variant,
                            )

                            raw_duration = wav_duration(raw)
                            trim_edge_silence(raw, trimmed)
                            softened = audio_dir / f"{seg.id}s{attempt}.wav"
                            soften_xtts_tail(trimmed, softened)
                            softened.replace(trimmed)
                            duration = wav_duration(trimmed)

                            before_pause_compaction = duration
                            # Only compress abnormal internal pauses when the take
                            # is actually too long. Never shorten pauses in a take
                            # that already finishes before the source speech window.
                            if (not self.natural_voice_mode and self.xtts_compact_pauses
                                    and duration > available * 1.05):
                                polished = audio_dir / f"{seg.id}p{attempt}.wav"
                                before_pause = duration
                                polish_xtts_audio(trimmed, polished)
                                polished.replace(trimmed)
                                duration = wav_duration(trimmed)
                                if before_pause - duration >= 0.08:
                                    self.log(
                                        f"  Dlouhé XTTS pauzy: {before_pause:.2f} s -> {duration:.2f} s "
                                        f"(−{before_pause - duration:.2f} s)"
                                    )

                            ratio = duration / available
                            try:
                                tail_burst = detect_xtts_tail_burst(trimmed)
                            except (OSError, ValueError, MediaError) as exc:
                                tail_burst = False
                                self.log(f"  KONTROLA XTTS konce není dostupná: {exc}")
                            # Naturalness outweighs a cosmetically perfect time fit.
                            error = abs(1.0 - ratio) + (0.65 if tail_burst else 0.0)
                            if tail_burst:
                                self.log(
                                    "  KONTROLA XTTS: podezřelá oddělená vokalizace na konci; "
                                    "upřednostním čistý take."
                                )
                            self.log(
                                f"  Take {attempt + 1}: speed={native_speed:.3f}× | "
                                f"audio={duration:.2f} s | cíl={available:.2f} s | "
                                f"odchylka={(ratio - 1.0) * 100:+.1f}%"
                            )

                            if error < best_error:
                                shutil.copy2(trimmed, best_audio)
                                best_error = error
                                best_duration = duration
                                best_raw_duration = raw_duration
                                best_pause_compacted = max(0.0, before_pause_compaction - duration)
                                best_speed = native_speed
                                best_take = take
                                best_cache_key = cache_key
                                best_text = seg.czech_text
                                best_seed_variant = seed_variant

                            # Text adaptation is most useful when the subtitle
                            # wording is much too SHORT. Overlong speech is safer to
                            # correct with native speed + final atempo because XTTS
                            # duration does not correlate monotonically with text
                            # length. Keep every previous take as a candidate.
                            if (
                                not self.natural_voice_mode
                                and self.adapt_czech_timing
                                and self.ai is not None
                                and ratio < 0.80
                                and adaptations_done < 2
                            ):
                                previous_text = seg.czech_text
                                try:
                                    adapted = self.ai.retime_czech_segment(
                                        seg,
                                        actual_seconds=duration,
                                        target_seconds=available,
                                    )
                                except Exception as exc:
                                    adapted = previous_text
                                    self.log(f"  OpenAI adaptace délky selhala: {exc}")
                                if adapted and adapted.strip() != previous_text.strip():
                                    seg.czech_text = adapted.strip()
                                    adaptations_done += 1
                                    self.log(
                                        f"  Textová adaptace podle času {adaptations_done}/2: "
                                        f"{len(previous_text)} -> {len(seg.czech_text)} znaků; "
                                        "regeneruji XTTS."
                                    )
                                    native_speed = max(0.85, min(1.15,
                                        self.xtts_speed * self._delivery_speed_factor(seg)))
                                    continue

                            # Regenerate a suspect tail once with a different,
                            # deterministically cached seed, even if timing fits.
                            if tail_burst and seed_variant == seg.seed_variant and attempt < 3:
                                seed_variant += 1
                                self.log("  Opakuji XTTS s alternativním seedem kvůli konci repliky.")
                                continue

                            if self.natural_voice_mode:
                                # Extremely overlong takes, especially brief
                                # interjections, are often XTTS sampling failures.
                                # Compare one alternate seed without changing pace.
                                if ratio > 1.30 and seed_variant == seg.seed_variant and attempt < 3:
                                    seed_variant += 1
                                    self.log(
                                        "  Přirozený XTTS: nepřiměřeně dlouhý take; "
                                        "zkouším ještě jiný seed bez změny rychlosti."
                                    )
                                    continue
                                break

                            # XTTS speed is not deterministic enough to act as a
                            # precise duration controller. Short takes are handled
                            # later by transferring pauses from the source audio.
                            if ratio <= 1.05:
                                break

                            # For an overlong take allow only one modest native
                            # speed correction, then choose the better take.
                            requested_speed = native_speed * min(ratio, 1.15)
                            next_speed = min(1.20, requested_speed)
                            if abs(next_speed - native_speed) < 0.025:
                                # A new seed can avoid a pathological long
                                # vocalization or trailing noise in short turns.
                                if (len(seg.czech_text) <= 25 and ratio > 1.25
                                        and seed_variant == seg.seed_variant and attempt < 3):
                                    seed_variant += 1
                                    self.log(
                                        "  XTTS krátká replika: zkouším alternativní seed "
                                        "kvůli neobvykle dlouhému výstupu."
                                    )
                                    continue
                                break
                            native_speed = next_speed
                            self.log(
                                f"  Replika je dlouhá; zkouším jeden mírně rychlejší XTTS take "
                                f"{native_speed:.3f}×."
                            )

                        if best_take is None or not best_audio.exists():
                            raise TTSProviderError("XTTS nevygeneroval použitelný take.", kind="runtime")

                        take = best_take
                        cache_key = best_cache_key
                        duration = best_duration
                        seg.czech_text = best_text
                        post_factor = 1.0
                        slow_factor = 1.0
                        pause_added = 0.0

                        # Gentle tempo adaptation BEFORE transferring natural pauses.
                        # Never stretch a short line to fill a whole subtitle window:
                        # this preserves intelligibility and leaves room for hesitation.
                        if self.match_srt_duration and not self.natural_voice_mode:
                            slow_factor = natural_slowdown_factor(duration, available)
                            if slow_factor < 0.995:
                                slowed = audio_dir / f"{seg.id}slow.wav"
                                change_tempo(best_audio, slowed, slow_factor)
                                shutil.copy2(slowed, best_audio)
                                duration = wav_duration(best_audio)
                                self.log(
                                    f"  Přirozené zpomalení: atempo={slow_factor:.3f}× | "
                                    f"výsledek {duration:.2f}/{available:.2f} s"
                                )

                        # For short takes preserve spoken samples and expand
                        # only low-energy gaps according to the original speaker's
                        # pause rhythm inside the same SRT window.
                        if (self.match_srt_duration and not self.natural_voice_mode
                                and duration < available * 0.97):
                            rhythmic = audio_dir / f"{seg.id}rhythm.wav"
                            rhythm = transfer_source_pause_rhythm(
                                video,
                                seg.start,
                                seg.end,
                                best_audio,
                                rhythmic,
                                log=self.log,
                            )
                            if rhythm["after"] > duration + 0.03:
                                shutil.copy2(rhythmic, best_audio)
                                pause_added = max(0.0, rhythm["after"] - duration)
                                duration = rhythm["after"]

                        if duration > available * 1.03 and not self.natural_voice_mode:
                            required_factor = duration / available
                            post_factor, exceeded_tempo_cap = bounded_tempo_factor(
                                duration, available, self.max_tempo_factor
                            )
                            if exceeded_tempo_cap:
                                seg.timing_warning = (
                                    f"Replika se nevejde do okna bez nepřirozeného zrychlení: "
                                    f"{duration:.2f}/{available:.2f} s; potřebovala by "
                                    f"{required_factor:.3f}×, omezeno na {post_factor:.3f}×. "
                                    "Konec může přesáhnout časové okno a překrýt další repliku."
                                )
                                self.log("  VAROVÁNÍ: " + seg.timing_warning)
                            self.log(
                                f"  Finální zrychlení: {duration:.2f} s -> {available:.2f} s "
                                f"(atempo {post_factor:.3f}×)"
                            )
                            change_tempo(best_audio, final_audio, post_factor)
                        else:
                            shutil.copy2(best_audio, final_audio)
                            if self.natural_voice_mode and duration > available * 1.03:
                                seg.timing_warning = (
                                    f"Přirozený hlas přesahuje časové okno: "
                                    f"{duration:.2f}/{available:.2f} s. "
                                    "Bez úpravy tempa; může překrýt další repliku."
                                )
                                self.log("  VAROVÁNÍ: " + seg.timing_warning)
                            if (not self.natural_voice_mode and self.match_srt_duration
                                    and duration < available * 0.90):
                                shortfall = available - duration
                                seg.timing_warning = (
                                    f"Po přenesení rytmu originálu je CZ replika stále o {shortfall:.2f} s "
                                    "kratší. Text je pro dané řečové okno lexikálně kratší; řeč dál "
                                    "uměle nezpomaluji."
                                )
                                self.log("  VAROVÁNÍ: " + seg.timing_warning)

                        seg.audio_path = str(final_audio)
                        seg.audio_duration = wav_duration(final_audio)
                        seg.speed = best_speed * slow_factor * post_factor
                        seg.tts_model_used = take.model_id or speech.model_id
                        seg.cache_key = cache_key
                        seg.seed_variant = best_seed_variant
                        seg.cache_hit = bool(take.cache_hit)
                        seg.generation_seconds = float(take.generation_seconds)

                        # Diagnostic measurements are read-only. Failure to
                        # analyze a take must not invalidate an otherwise good dub.
                        onset: float | None = None
                        try:
                            onset = detect_speech_onset(final_audio)
                        except Exception as exc:
                            self.log(f"  DIAG: nástup řeči nelze změřit: {exc}")
                        onset_display = f"+{onset:.2f} s" if onset is not None else "nezjištěn"
                        self.log(
                            f"  DIAG {i + 1}/{total} [{seg.id}]: "
                            f"SRT={seg.window:.2f} s (limit={available:.2f} s) | "
                            f"XTTS raw={best_raw_duration:.2f} s | "
                            f"vybraný take={best_duration:.2f} s | "
                            f"pauzy odebráno={best_pause_compacted:.2f} s, "
                            f"přidáno={pause_added:.2f} s | "
                            f"zpomalení={slow_factor:.3f}×, atempo={post_factor:.3f}× | "
                            f"výsledek={seg.audio_duration:.2f} s | "
                            f"nástup řeči={onset_display}"
                        )
                        if onset is not None and onset > 0.25:
                            self.log(
                                f"  DIAG VAROVÁNÍ [{seg.id}]: "
                                f"hlas začíná {onset:.2f} s po začátku SRT okna."
                            )
                        if onset is None:
                            self.log(f"  DIAG VAROVÁNÍ [{seg.id}]: nástup řeči nebyl detekován.")

                        self.log(
                            f"  Hotovo: engine=xtts | model={seg.tts_model_used} | "
                            f"device={take.device or speech.device} | audio={seg.audio_duration:.2f} s | "
                            f"native_speed={best_speed:.3f}× | cache={'HIT' if seg.cache_hit else 'MISS'}"
                        )
                    except GenerationCancelled:
                        raise
                    except Exception as exc:
                        seg.audio_path = ""
                        seg.audio_duration = 0.0
                        seg.generation_error = str(exc)
                        failed.append(seg.id)
                        self.log(f"  CHYBA segmentu {seg.id}: {exc}")

                    self._save_project(
                        path=project_path,
                        video=video,
                        voice_instruction=voice_instruction,
                        segments=segments,
                    )
                    self.progress(26 + int(56 * (i + 1) / total))
        except GenerationCancelled:
            self._save_project(
                path=project_path,
                video=video,
                voice_instruction=voice_instruction,
                segments=segments,
            )
            self.log("Generování bylo přerušeno. Již vytvořené segmenty zůstaly v cache.")
            self.log(f"Pracovní audio ponecháno: {work}")
            raise
        except Exception:
            self.log(f"Pracovní audio ponecháno kvůli chybě: {work}")
            raise

        write_srt(artifact_dir / f"{stem}_CZ_dubbing.srt", segments)
        self._save_project(
            path=project_path,
            video=video,
            voice_instruction=voice_instruction,
            segments=segments,
        )

        if synthesize_only_ids is not None:
            # One selected voice take is complete. Do not mix, mux, or run the
            # collision planner against the rest of the imported project.
            if failed:
                raise TTSProviderError(
                    f"Regenerace repliky {', '.join(failed)} selhala. "
                    "Ostatní repliky a cache zůstaly beze změny.",
                    kind="runtime",
                )
            selected = [s for s in segments if s.id in synthesize_only_ids]
            self.progress(100)
            self.log(
                f"Samostatná regenerace hotova: {', '.join(s.id for s in selected)}. "
                "Video nebylo znovu sestaveno; pro nový MP4 použijte Sestavit z cache."
            )
            return {
                "utility": "segment_regenerated",
                "segment_ids": ", ".join(s.id for s in selected),
                "project": str(project_path),
            }

        measured = [seg for seg in segments if seg.audio_duration > 0]
        if measured:
            window_total = sum(self._available_seconds(segments, i)
                               for i, seg in enumerate(segments) if seg.audio_duration > 0)
            audio_total = sum(seg.audio_duration for seg in measured)
            occupancy = 100.0 * min(audio_total, window_total) / max(window_total, 0.01)
            underfilled = sum(1 for seg in measured
                              if seg.audio_duration < seg.window * 0.90)
            self.log(
                f"Časování souhrn: {len(measured)} replik | řeč {audio_total:.2f} s / "
                f"okna {window_total:.2f} s | využití {occupancy:.1f} % | "
                f"kratších než 90 % okna: {underfilled}"
            )

        active = [s for s in segments if s.audio_path and Path(s.audio_path).exists()]
        if not active:
            raise TTSProviderError("Nevznikl žádný použitelný dabingový segment.", kind="runtime")
        if failed:
            self.log(f"UPOZORNĚNÍ: {len(failed)} chybějících replik: {', '.join(failed)}.")
            self._save_project(path=out_dir / f"{stem}_dubbing_project.json", video=video,
                               voice_instruction=voice_instruction, segments=segments)

        # Text may have been timing-adapted during local XTTS rendering.
        # Rewrite the exported subtitle file with the actually selected wording.
        write_srt(artifact_dir / f"{stem}_CZ_dubbing.srt", segments)

        # Check overflow before mixing/encoding. Keep every WAV and the
        # project intact so an overlong ending can be repaired from cache.
        ordered_active = sorted(active, key=lambda s: (s.start, s.id))
        original_end = source_video_duration(video)
        # MOSS clips are already retimed (up to the configured cap). Do not
        # silently apply an additional 8% speed-up while arranging overlaps.
        planner_tempo = 1.0 if self.tts_provider == "moss" else 1.08
        positions, tempo, collision_messages = plan_dub_timing(
            [seg.start for seg in ordered_active],
            [wav_duration(seg.audio_path) for seg in ordered_active],
            end_cap=original_end,
            max_tempo=planner_tempo,
        )
        unresolved_collisions = [message for message in collision_messages if message.startswith("POZOR")]
        overflow_segments = [
            seg for seg in ordered_active
            if seg.audio_duration > (seg.end - seg.start) * 1.07
        ]
        if unresolved_collisions or overflow_segments:
            self.log(
                f"VAROVÁNÍ – KVALITA ČASOVÁNÍ: {len(unresolved_collisions)} "
                f"nevyřešených kolizí, {len(overflow_segments)} příliš dlouhých replik. "
                "Render může doběhnout, ale synchronizace vyžaduje kontrolu."
            )
        else:
            self.log("KVALITA ČASOVÁNÍ: bez nevyřešených kolizí a výrazných přesahů.")
        latest_end = max(
            pos + wav_duration(seg.audio_path) / factor
            for pos, seg, factor in zip(positions, ordered_active, tempo)
        )
        # An incomplete MOSS dub is NOT a successful export. Keep the saved
        # project/cache so only failed lines need new synthesis.
        if failed and self.tts_provider == "moss":
            raise MediaError(
                f"Chybí {len(failed)} replika/repliky MOSS: {', '.join(failed)}. "
                f"Nejprve je opravte nebo přegenerujte. "
                f"Projekt a cache byly zachovány; "
                f"kontrola konce videa: {latest_end:.2f}/{original_end:.2f} s."
            )
        if latest_end > original_end + 0.12:
            self._save_project(path=out_dir / f"{stem}_dubbing_project.json",
                               video=video, voice_instruction=voice_instruction,
                               segments=segments)
            raise MediaError(
                f"Český hlas končí v {latest_end:.2f} s, ale video v "
                f"{original_end:.2f} s (přesah {latest_end-original_end:.2f} s). "
                "Projekt a cache zůstávají zachované. Zkraťte poslední "
                "repliky funkcí Opravit časování a spusťte pouze dotčené hlasy."
            )

        self.progress(84)
        self.log("Skládám českou zvukovou stopu…")
        raw_dub_track = work / "dub_unmatched.wav"
        dub_track = artifact_dir / f"{stem}_CZ_dubbing.wav"
        build_dub_track(
            active, raw_dub_track, log=self.log,
            normalize_segments=self.tts_provider == "moss",
            source_end=original_end, planner_max_tempo=planner_tempo,
        )

        loudness_metrics: dict[str, float] = {}
        if self.loudness_match:
            try:
                self.log("Srovnávám hlasitost českého dabingu s originální řečí ve stejných SRT oknech…")
                loudness_metrics = match_dub_loudness_to_original(
                    video,
                    raw_dub_track,
                    active,
                    dub_track,
                    offset_lu=self.loudness_offset_lu,
                    log=self.log,
                )
            except MediaError as exc:
                self.log(f"Varování: automatické srovnání hlasitosti selhalo: {exc}")
                shutil.copy2(raw_dub_track, dub_track)
        else:
            shutil.copy2(raw_dub_track, dub_track)

        self.progress(90)
        self.log("Vytvářím kombinovaný mix: originální pozadí + český hlas…")
        mixed_raw = work / "mixed_unmatched.wav"
        mixed_wav = artifact_dir / f"{stem}_CZ_mix.wav"
        build_mixed_track(video, dub_track, active, mixed_raw, log=self.log)
        shutil.copy2(mixed_raw, mixed_wav)

        self.progress(94)
        self.log("Vytvářím hlavní MP4 se třemi zvukovými stopami…")
        final_video = out_dir / f"{stem}_CZ_dubbed.mp4"
        mux_video_three_audio(video, dub_track, mixed_wav, final_video, log=self.log)

        result: dict[str, str] = {"video": str(final_video)}
        if unresolved_collisions or overflow_segments:
            result["timing_quality"] = (
                f"VAROVÁNÍ: {len(unresolved_collisions)} kolizí, "
                f"{len(overflow_segments)} příliš dlouhých replik"
            )
        if save_support_files:
            result.update({
                "audio": str(dub_track),
                "mixed_audio": str(mixed_wav),
                "project": str(project_path),
                "subtitles": str(artifact_dir / f"{stem}_CZ_dubbing.srt"),
            })
        if loudness_metrics:
            result["loudness"] = (
                f"original {loudness_metrics['original_dialogue_lufs']:.1f} LUFS, "
                f"CZ before {loudness_metrics['dub_dialogue_lufs_before']:.1f} LUFS, "
                f"gain {loudness_metrics['gain_db']:+.1f} dB"
            )

        if failed:
            result["failed_segments"] = ", ".join(failed)
            self.log(
                "VAROVÁNÍ: některé segmenty selhaly a ve výsledné stopě jsou tiché: "
                + ", ".join(failed)
            )

        self.progress(97)
        if generate_cz_only:
            self.log("Vytvářím doplňkovou variantu pouze s českým hlasem…")
            cz_only = artifact_dir / f"{stem}_CZ_only.mp4"
            try:
                mux_video_cz_only(video, dub_track, cz_only, log=self.log)
                result["cz_only_video"] = str(cz_only)
            except MediaError as exc:
                self.log(f"Varování: CZ-only variantu se nepodařilo vytvořit: {exc}")

        safe_rmtree(work)
        if not save_support_files and self.tts_provider != "moss":
            self.log("Uložen pouze finální MP4; pracovní WAV, CZ SRT a projektové soubory odstraněny.")
        elif not save_support_files:
            self.log("MOSS: projekt a WAV stopy ponechány vedle MP4 pro další opravy bez nové syntézy.")
        self.progress(100)
        self.log(
            "Hotovo – hlavní MP4 obsahuje vždy tři audio stopy: "
            "Original + Český dabing + Český mix."
        )
        return result
