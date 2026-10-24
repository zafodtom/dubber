from __future__ import annotations

import json
import shutil
import tempfile
import time
import uuid
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path
from typing import Callable

from .media import (
    MediaError,
    build_dub_track,
    build_mixed_track,
    change_tempo,
    match_dub_loudness_to_original,
    polish_xtts_audio,
    mux_video_cz_only,
    mux_video_dual_audio,
    mux_video_mixed,
    safe_rmtree,
    soften_xtts_tail,
    trim_edge_silence,
    wav_duration,
)
from .models import DubbingSegment
from .openai_service import OpenAIService, SpeechTake
from .subtitles import build_exact_czech_segments, build_groups, parse_srt, read_transcript, write_srt
from .tts_cache import TTSCache
from .tts_provider import GenerationCancelled, TTSTake, TTSProviderError
from .xtts import XttsProfileStore, XttsSession, default_xtts_home

LogFn = Callable[[str], None]
ProgressFn = Callable[[int], None]
CancelFn = Callable[[], bool]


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
        tts_provider: str = "openai",
        fallback_provider: str = "legacy_openai",
        fallback_on_api_error: bool = False,
        xtts_home: str = "",
        xtts_device: str = "auto",
        xtts_default_profile: str = "",
        xtts_speed: float = 1.08,
        xtts_compact_pauses: bool = True,
        match_srt_duration: bool = True,
        loudness_match: bool = True,
        loudness_offset_lu: float = 0.0,
        max_tempo_factor: float = 1.50,
        cache_enabled: bool = True,
        force_segment_ids: set[str] | None = None,
        cancel: CancelFn | None = None,
        log: LogFn | None = None,
        progress: ProgressFn | None = None,
    ) -> None:
        self.ai = OpenAIService(api_key, text_model=text_model, tts_model=tts_model)
        self.voice = voice
        self.timing_mode = timing_mode
        self.verify_tts_text = verify_tts_text
        self.fallback_on_mismatch = fallback_on_mismatch
        self.fallback_tts_model = fallback_tts_model
        self.tts_provider = tts_provider
        self.fallback_provider = fallback_provider
        self.fallback_on_api_error = fallback_on_api_error
        self.xtts_home = str(Path(xtts_home) if xtts_home else default_xtts_home())
        self.xtts_device = xtts_device
        self.xtts_default_profile = xtts_default_profile
        self.xtts_speed = max(0.5, min(2.0, float(xtts_speed)))
        self.xtts_compact_pauses = bool(xtts_compact_pauses)
        self.match_srt_duration = bool(match_srt_duration)
        self.loudness_match = bool(loudness_match)
        self.loudness_offset_lu = max(-12.0, min(12.0, float(loudness_offset_lu)))
        self.max_tempo_factor = max(1.05, min(4.0, float(max_tempo_factor)))
        self.cache_enabled = cache_enabled
        self.force_segment_ids = set(force_segment_ids or set())
        self.cancel = cancel or (lambda: False)
        self.log = log or (lambda _: None)
        self.progress = progress or (lambda _: None)
        self.cache = TTSCache()
        self.xtts_profiles = XttsProfileStore().load()

    def prepare(
        self,
        en_srt: str,
        cz_srt: str | None,
        transcript_en_path: str | None,
        transcript_cz_path: str | None,
    ) -> tuple[list[DubbingSegment], str]:
        self.progress(2)
        en = parse_srt(en_srt) if en_srt else []
        cz = parse_srt(cz_srt) if cz_srt else []

        if cz:
            exact_czech = True
            if en:
                self.log(
                    "České SRT nalezeno – používám přesný český text a jeho časování. "
                    "Anglické SRT slouží jen jako volitelný kontext."
                )
            else:
                self.log(
                    "České SRT nalezeno bez EN SRT – používám české SRT jako jediný "
                    "autoritativní podklad pro text i časování."
                )
            segments = build_exact_czech_segments(cz, en)
        elif en:
            exact_czech = False
            self.log(
                "České SRT není zadáno – používám anglické SRT jako zdroj a vytvářím "
                "časově přizpůsobený český překlad."
            )
            segments = build_groups(en)
        else:
            raise ValueError(
                "Zadejte alespoň jedno SRT: české SRT pro přímý dabing, "
                "nebo anglické SRT pro automatický překlad do češtiny."
            )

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
        # Subtitle timing is treated as the real speech window. Do not borrow
        # time from the following gap; that would shift dubbing away from the
        # source speaker's actual start/end.
        seg = segments[index]
        return max(0.45, seg.end - seg.start)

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

    def _check_cancel(self) -> None:
        if self.cancel():
            raise GenerationCancelled()

    def _xtts_session(self) -> XttsSession:
        return XttsSession(
            home=self.xtts_home,
            device=self.xtts_device,
            profiles=self.xtts_profiles,
            default_profile=self.xtts_default_profile,
            log=self.log,
            cancel=self.cancel,
        )

    def _primary_session(self, voice_instruction: str):
        if self.tts_provider == "xtts":
            return self._xtts_session()
        return self.ai.speech_session(
            voice=self.voice,
            voice_instruction=voice_instruction,
            log=self.log,
        )

    def _cache_payload(
        self,
        *,
        seg: DubbingSegment,
        session,
        available: float,
        voice_instruction: str,
        correction: str,
        speed: float,
    ) -> dict:
        provider_id = getattr(session, "provider_id", self.tts_provider)
        model_id = getattr(session, "model_id", self.ai.tts_model)
        payload = {
            "schema": 2,
            "text": seg.czech_text,
            "provider": provider_id,
            "model": model_id,
            "target_seconds": round(available, 3) if provider_id == "openai" else None,
            "voice_instruction": voice_instruction if provider_id == "openai" else "",
            "local_instruction": seg.delivery if provider_id == "openai" else "",
            "correction": correction if provider_id == "openai" else "",
            "voice": self.voice if provider_id == "openai" else "",
            "speed": round(float(speed), 4),
        }
        if provider_id == "xtts":
            profile_name = seg.voice_profile or self.xtts_default_profile
            payload["profile"] = session.profile_identity(profile_name)
            payload["language"] = "cs"
        return payload

    def _synthesize_cached(
        self,
        *,
        session,
        seg: DubbingSegment,
        raw: Path,
        available: float,
        voice_instruction: str,
        correction: str,
        speed: float,
    ) -> tuple[TTSTake, str]:
        payload = self._cache_payload(
            seg=seg,
            session=session,
            available=available,
            voice_instruction=voice_instruction,
            correction=correction,
            speed=speed,
        )
        cache_key = self.cache.key(payload)
        if self.cache_enabled and seg.id not in self.force_segment_ids:
            meta = self.cache.restore(payload, raw)
            if meta is not None:
                take = SpeechTake(
                    transcript=str(meta.get("transcript") or ""),
                    text_match=meta.get("text_match"),
                    refusal=False,
                    provider_id=str(meta.get("provider_id") or getattr(session, "provider_id", "")),
                    model_id=str(meta.get("model_id") or getattr(session, "model_id", "")),
                    device=str(meta.get("device") or getattr(session, "device", "")),
                    generation_seconds=0.0,
                    cache_hit=True,
                )
                self.log(f"  Cache HIT: {cache_key[:12]} ({take.provider_id}/{take.model_id})")
                return take, cache_key

        started = time.perf_counter()
        take = session.synthesize(
            seg.czech_text,
            raw,
            target_seconds=available,
            local_instruction=seg.delivery,
            correction_instruction=correction,
            verify_text=self.verify_tts_text,
            segment_id=seg.id,
            voice_profile=seg.voice_profile or self.xtts_default_profile,
            speed=speed,
        )
        if not take.generation_seconds:
            take.generation_seconds = time.perf_counter() - started

        if self.cache_enabled and not take.refusal and take.text_match is not False:
            self.cache.store(
                payload,
                raw,
                {
                    "provider_id": take.provider_id,
                    "model_id": take.model_id,
                    "device": take.device,
                    "generation_seconds": take.generation_seconds,
                    "transcript": take.transcript,
                    "text_match": take.text_match,
                },
            )
        return take, cache_key

    def _should_fallback_for_error(self, exc: TTSProviderError) -> bool:
        if not self.fallback_on_mismatch:
            return False
        if exc.kind == "configuration":
            return False
        if exc.kind in {"network", "rate_limit", "credits", "runtime"}:
            return self.fallback_on_api_error
        return False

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
            "voice": self.voice,
            "tts_model": self.ai.tts_model,
            "timing_mode": self.timing_mode,
            "verify_tts_text": self.verify_tts_text,
            "fallback_on_mismatch": self.fallback_on_mismatch,
            "fallback_provider": self.fallback_provider,
            "fallback_tts_model": self.fallback_tts_model,
            "fallback_on_api_error": self.fallback_on_api_error,
            "xtts_home": self.xtts_home,
            "xtts_device": self.xtts_device,
            "xtts_default_profile": self.xtts_default_profile,
            "xtts_speed": self.xtts_speed,
            "xtts_compact_pauses": self.xtts_compact_pauses,
            "match_srt_duration": self.match_srt_duration,
            "loudness_match": self.loudness_match,
            "loudness_offset_lu": self.loudness_offset_lu,
            "max_tempo_factor": self.max_tempo_factor,
            "cache_enabled": self.cache_enabled,
            "voice_instruction": voice_instruction,
            "segments": [asdict(s) for s in segments],
        }
        path.write_text(json.dumps(project_data, ensure_ascii=False, indent=2), encoding="utf-8")

    def render(
        self,
        video: str,
        segments: list[DubbingSegment],
        voice_instruction: str,
        output_dir: str,
        generate_cz_only: bool = True,
        generate_mixed: bool = True,
    ) -> dict[str, str]:
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        stem = Path(video).stem
        project_path = out_dir / f"{stem}_dubbing_project.json"

        work = Path(tempfile.gettempdir()) / f"dubber_{uuid.uuid4().hex[:8]}"
        audio_dir = work / "a"
        audio_dir.mkdir(parents=True, exist_ok=True)

        self.log(f"Pracovní audio: {work}")
        self.log(
            f"TTS provider: {self.tts_provider} | OpenAI model: {self.ai.tts_model} | "
            f"XTTS zařízení: {self.xtts_device} | profil: {self.xtts_default_profile or '-'} | "
            f"cache: {'ano' if self.cache_enabled else 'ne'}"
        )
        if self.fallback_on_mismatch:
            self.log(f"Fallback provider: {self.fallback_provider}")

        write_srt(out_dir / f"{stem}_CZ_dubbing.srt", segments)
        (out_dir / f"{stem}_voice_instruction.txt").write_text(voice_instruction, encoding="utf-8")

        total = max(1, len(segments))
        failed: list[str] = []
        self.progress(26)

        try:
            with ExitStack() as stack:
                fallback_speech = None
                session_fallback_reason = ""

                def enter_configured_fallback(current=None):
                    nonlocal fallback_speech
                    if fallback_speech is not None:
                        return fallback_speech
                    if not self.fallback_on_mismatch:
                        return None
                    if self.fallback_provider == "xtts":
                        if current is not None and getattr(current, "provider_id", "") == "xtts":
                            return None
                        fallback_speech = stack.enter_context(self._xtts_session())
                    elif self.fallback_provider == "legacy_openai":
                        if current is not None and getattr(current, "model_id", "") == self.fallback_tts_model:
                            return None
                        fallback_speech = stack.enter_context(
                            self.ai.legacy_speech_session(
                                model=self.fallback_tts_model,
                                voice=self.voice,
                                voice_instruction=voice_instruction,
                                log=self.log,
                            )
                        )
                    return fallback_speech

                try:
                    speech = stack.enter_context(self._primary_session(voice_instruction))
                except TTSProviderError as exc:
                    if self.tts_provider == "openai" and self._should_fallback_for_error(exc):
                        self.log(
                            f"Primární OpenAI TTS session selhala [{exc.kind}]: {exc}. "
                            f"Přepínám celou dávku na {self.fallback_provider}."
                        )
                        speech = enter_configured_fallback()
                        if speech is None:
                            raise
                        session_fallback_reason = f"primary_session_{exc.kind}"
                    else:
                        raise

                def get_fallback():
                    return enter_configured_fallback(speech)

                for i, seg in enumerate(segments):
                    self._check_cancel()
                    available = self._available_seconds(segments, i)
                    seg.generation_error = ""
                    seg.timing_warning = ""
                    seg.cache_hit = False
                    seg.fallback_used = bool(session_fallback_reason)
                    seg.fallback_reason = session_fallback_reason
                    seg.generation_seconds = 0.0

                    profile_label = seg.voice_profile or self.xtts_default_profile
                    self.log(
                        f"TTS {i + 1}/{total}: {len(seg.czech_text)} znaků | cíl {available:.2f} s | "
                        f"{seg.czech_text[:75]}"
                        + (f" | profil {profile_label}" if profile_label and self.tts_provider == "xtts" else "")
                    )

                    raw = audio_dir / f"{seg.id}r.wav"
                    trimmed = audio_dir / f"{seg.id}t.wav"
                    final_audio = audio_dir / f"{seg.id}.wav"
                    correction = ""
                    native_speed = self.xtts_speed if getattr(speech, "provider_id", "") == "xtts" else 1.0
                    take: TTSTake | None = None
                    cache_key = ""
                    duration = 0.0
                    fallback_reason = ""

                    try:
                        for attempt in range(2):
                            self._check_cancel()
                            try:
                                take, cache_key = self._synthesize_cached(
                                    session=speech,
                                    seg=seg,
                                    raw=raw,
                                    available=available,
                                    voice_instruction=voice_instruction,
                                    correction=correction,
                                    speed=native_speed,
                                )
                            except TTSProviderError as exc:
                                self.log(f"  {getattr(speech, 'provider_id', '?')} chyba [{exc.kind}]: {exc}")
                                if self._should_fallback_for_error(exc):
                                    fallback_reason = f"primary_{exc.kind}"
                                    break
                                raise

                            trim_edge_silence(raw, trimmed)
                            if getattr(speech, "provider_id", "") == "xtts":
                                softened = audio_dir / f"{seg.id}s.wav"
                                soften_xtts_tail(trimmed, softened)
                                softened.replace(trimmed)
                            duration = wav_duration(trimmed)
                            if (
                                getattr(speech, "provider_id", "") == "xtts"
                                and self.xtts_compact_pauses
                                and duration > available * 1.05
                            ):
                                polished = audio_dir / f"{seg.id}p.wav"
                                before_pause = duration
                                polish_xtts_audio(trimmed, polished)
                                polished.replace(trimmed)
                                duration = wav_duration(trimmed)
                                if before_pause - duration >= 0.08:
                                    self.log(
                                        f"  XTTS dlouhé pauzy: {before_pause:.2f} s -> {duration:.2f} s "
                                        f"(zkráceno o {before_pause - duration:.2f} s)"
                                    )
                            ratio = duration / available

                            if take.refusal and take.text_match is not True:
                                self.log(f"  Provider odmítl text. Transkript: {take.transcript[:160]!r}")
                                fallback_reason = "content_refusal"
                                break

                            text_bad = self.verify_tts_text and take.text_match is False
                            if text_bad:
                                self.log(f"  Kontrola textu: neshoda. Transkript: {take.transcript[:160]!r}")
                                if attempt == 0 and getattr(speech, "provider_id", "") == "openai":
                                    correction = (
                                        "The previous take did not match the script exactly. "
                                        "Repeat the user input verbatim, word for word, with no additions or omissions. "
                                        + self._timing_correction(duration, available)
                                    )
                                    self.log("  Opakuji stejný titulek jednou kvůli přesnosti textu…")
                                    continue
                                fallback_reason = "text_mismatch"
                                break

                            if attempt == 0:
                                provider = getattr(speech, "provider_id", "")
                                if ratio > 1.05:
                                    if provider == "openai" and self.timing_mode in {"adaptive", "model_only"}:
                                        correction = self._timing_correction(duration, available)
                                        self.log(
                                            f"  Replika je příliš dlouhá: {duration:.2f} s / {available:.2f} s. "
                                            "Generuji nový take s rychlejším přirozeným tempem…"
                                        )
                                        continue
                                    if provider == "xtts":
                                        desired = duration / available
                                        faster = min(1.25, native_speed * desired * 1.02)
                                        if faster > native_speed * 1.02:
                                            native_speed = faster
                                            self.log(
                                                f"  XTTS replika je dlouhá: {duration:.2f} s / {available:.2f} s. "
                                                f"Opakuji s nativní rychlostí {native_speed:.2f}×…"
                                            )
                                            continue
                                elif self.match_srt_duration and ratio < 0.90:
                                    if provider == "openai" and self.timing_mode in {"adaptive", "model_only"}:
                                        correction = self._timing_correction(duration, available)
                                        self.log(
                                            f"  Replika je kratší než řečové okno: {duration:.2f} s / {available:.2f} s. "
                                            "Generuji nový take s přirozeně delším frázováním…"
                                        )
                                        continue
                                    if provider == "xtts":
                                        desired_speed = native_speed * (duration / available) * 0.99
                                        slower = max(0.75, desired_speed)
                                        if slower < native_speed * 0.98:
                                            if desired_speed < 0.75:
                                                self.log(
                                                    f"  XTTS text je výrazně kratší než SRT okno; "
                                                    f"požadovaná nativní rychlost by byla {desired_speed:.2f}×. "
                                                    "Omezuji nativní XTTS tempo na 0.75×; zbytek případně dorovnám atempo."
                                                )
                                            else:
                                                self.log(
                                                    f"  XTTS replika je krátká: {duration:.2f} s / {available:.2f} s. "
                                                    f"Opakuji s nativní rychlostí {slower:.2f}×…"
                                                )
                                            native_speed = slower
                                            continue
                            break

                        if fallback_reason:
                            fallback = get_fallback()
                            if fallback is None:
                                raise TTSProviderError(
                                    f"Segment {seg.id} vyžaduje fallback ({fallback_reason}), ale žádný vhodný fallback není dostupný.",
                                    kind="runtime",
                                )
                            self.log(
                                f"  Fallback [{fallback_reason}]: {getattr(fallback, 'provider_id', '?')}/"
                                f"{getattr(fallback, 'model_id', '?')}"
                            )
                            fallback_speed = self.xtts_speed if getattr(fallback, "provider_id", "") == "xtts" else 1.0
                            take, cache_key = self._synthesize_cached(
                                session=fallback,
                                seg=seg,
                                raw=raw,
                                available=available,
                                voice_instruction=voice_instruction,
                                correction="",
                                speed=fallback_speed,
                            )
                            if take.refusal or (self.verify_tts_text and take.text_match is False):
                                raise TTSProviderError(
                                    "Fallback také nevygeneroval použitelný přesný text.",
                                    kind="runtime",
                                )
                            trim_edge_silence(raw, trimmed)
                            if getattr(fallback, "provider_id", "") == "xtts":
                                softened = audio_dir / f"{seg.id}fs.wav"
                                soften_xtts_tail(trimmed, softened)
                                softened.replace(trimmed)
                            duration = wav_duration(trimmed)
                            if (
                                getattr(fallback, "provider_id", "") == "xtts"
                                and self.xtts_compact_pauses
                                and duration > available * 1.05
                            ):
                                polished = audio_dir / f"{seg.id}fp.wav"
                                before_pause = duration
                                polish_xtts_audio(trimmed, polished)
                                polished.replace(trimmed)
                                duration = wav_duration(trimmed)
                                if before_pause - duration >= 0.08:
                                    self.log(
                                        f"  XTTS fallback dlouhé pauzy: {before_pause:.2f} s -> {duration:.2f} s "
                                        f"(zkráceno o {before_pause - duration:.2f} s)"
                                    )
                            seg.fallback_used = True
                            seg.fallback_reason = fallback_reason

                        if take is None:
                            raise TTSProviderError("TTS nevrátil žádný výsledek.", kind="runtime")

                        post_factor = 1.0
                        if self.timing_mode == "model_only":
                            final_audio.write_bytes(trimmed.read_bytes())
                            delta = duration - available
                            if abs(delta) > 0.05:
                                self.log(
                                    f"  Pouze model: audio {duration:.2f} s vs SRT {available:.2f} s "
                                    f"(rozdíl {delta:+.2f} s)."
                                )
                        else:
                            tolerance = 0.01 if self.timing_mode == "precise" else 0.05
                            ratio = duration / available
                            needs_faster = ratio > 1.0 + tolerance
                            needs_slower = self.match_srt_duration and ratio < 1.0 - tolerance

                            if needs_faster:
                                post_factor = ratio
                                if post_factor > self.max_tempo_factor:
                                    seg.timing_warning = (
                                        f"Požadované finální zrychlení {post_factor:.3f}× překračuje "
                                        f"nastavený varovný limit {self.max_tempo_factor:.2f}×."
                                    )
                                    self.log("  VAROVÁNÍ: " + seg.timing_warning)
                                self.log(
                                    f"  Finální dorovnání na SRT: {duration:.2f} s -> {available:.2f} s "
                                    f"(atempo {post_factor:.3f}×)"
                                )
                                change_tempo(trimmed, final_audio, post_factor)
                            elif needs_slower:
                                requested = ratio
                                safe_factor = max(0.75, requested)
                                if requested < 0.75:
                                    seg.timing_warning = (
                                        f"Česká replika je příliš krátká pro přirozené vyplnění SRT: "
                                        f"{duration:.2f} s vs {available:.2f} s. "
                                        f"Požadované zpomalení by bylo atempo {requested:.3f}×; "
                                        "omezeno na 0.75×."
                                    )
                                    self.log("  VAROVÁNÍ: " + seg.timing_warning)
                                post_factor = safe_factor
                                target_after = duration / safe_factor
                                self.log(
                                    f"  Finální dorovnání délky řeči: {duration:.2f} s -> "
                                    f"{target_after:.2f} s (SRT {available:.2f} s, atempo {safe_factor:.3f}×)"
                                )
                                change_tempo(trimmed, final_audio, safe_factor)
                            else:
                                final_audio.write_bytes(trimmed.read_bytes())

                        seg.audio_path = str(final_audio)
                        seg.audio_duration = wav_duration(final_audio)
                        seg.speed = post_factor
                        seg.tts_model_used = take.model_id or getattr(speech, "model_id", "")
                        seg.cache_key = cache_key
                        seg.cache_hit = bool(take.cache_hit)
                        seg.generation_seconds = float(take.generation_seconds)

                        self.log(
                            f"  Hotovo: engine={take.provider_id or getattr(speech, 'provider_id', '?')} | "
                            f"model={seg.tts_model_used} | device={take.device or getattr(speech, 'device', '?')} | "
                            f"audio={seg.audio_duration:.2f} s | generování={seg.generation_seconds:.2f} s | "
                            f"cache={'HIT' if seg.cache_hit else 'MISS'}"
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

        write_srt(out_dir / f"{stem}_CZ_dubbing.srt", segments)
        self._save_project(
            path=project_path,
            video=video,
            voice_instruction=voice_instruction,
            segments=segments,
        )

        active = [s for s in segments if s.audio_path and Path(s.audio_path).exists()]
        if not active:
            raise TTSProviderError("Nevznikl žádný použitelný dabingový segment.", kind="runtime")

        self.progress(84)
        self.log("Skládám českou zvukovou stopu…")
        raw_dub_track = work / "dub_unmatched.wav"
        dub_track = out_dir / f"{stem}_CZ_dubbing.wav"
        build_dub_track(active, raw_dub_track)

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
        self.log("Vytvářím hlavní MP4 se dvěma zvukovými stopami…")
        final_dual = out_dir / f"{stem}_CZ_dubbed.mp4"
        mux_video_dual_audio(video, dub_track, final_dual, log=self.log)
        result: dict[str, str] = {
            "dual_audio_video": str(final_dual),
            "audio": str(dub_track),
            "project": str(project_path),
        }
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
        self.progress(94)

        if generate_mixed:
            self.log("Vytvářím kombinovaný mix: originální pozadí + český hlas…")
            mixed_raw = work / "mixed_unmatched.wav"
            mixed_wav = out_dir / f"{stem}_CZ_mix.wav"
            mixed_video = out_dir / f"{stem}_CZ_mixed.mp4"
            try:
                build_mixed_track(video, dub_track, mixed_raw, log=self.log)
                if self.loudness_match:
                    try:
                        self.log("Srovnávám hlasitost kombinovaného CZ mixu s originálem…")
                        match_dub_loudness_to_original(
                            video,
                            mixed_raw,
                            active,
                            mixed_wav,
                            offset_lu=self.loudness_offset_lu,
                            log=self.log,
                        )
                    except MediaError as exc:
                        self.log(f"Varování: srovnání hlasitosti CZ mixu selhalo: {exc}")
                        shutil.copy2(mixed_raw, mixed_wav)
                else:
                    shutil.copy2(mixed_raw, mixed_wav)
                mux_video_mixed(video, mixed_wav, mixed_video, log=self.log)
                result["mixed_audio"] = str(mixed_wav)
                result["mixed_video"] = str(mixed_video)
            except MediaError as exc:
                self.log(f"Varování: kombinovaný CZ mix se nepodařilo vytvořit: {exc}")

        self.progress(97)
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
        self.log(
            "Hotovo – hlavní MP4 má Original + čistý český dabing; "
            "volitelně vznikl i kombinovaný mix s originálním pozadím."
        )
        return result
