from __future__ import annotations

import base64
import json
import re
import time
import unicodedata
import wave
from pathlib import Path
from typing import Callable

import websocket
from openai import OpenAI

from .models import DubbingSegment
from .tts_provider import TTSTake, TTSProviderError

LogFn = Callable[[str], None]


SpeechTake = TTSTake


def classify_openai_exception(exc: Exception) -> TTSProviderError:
    message = str(exc)
    lower = message.casefold()
    status = getattr(exc, "status_code", None)
    code = str(getattr(exc, "code", "") or getattr(getattr(exc, "body", None), "code", "") or "")
    if status in {401, 403}:
        return TTSProviderError(message, kind="configuration", retryable=False)
    if status == 429:
        if "insufficient_quota" in lower or "quota" in lower or "billing" in lower or "insufficient_quota" in code:
            return TTSProviderError(message, kind="credits", retryable=False)
        return TTSProviderError(message, kind="rate_limit", retryable=True)
    name = type(exc).__name__.casefold()
    if "connection" in name or "timeout" in name or "network" in lower:
        return TTSProviderError(message, kind="network", retryable=True)
    return TTSProviderError(message, kind="runtime", retryable=False)


def _spoken_normalized(value: str) -> str:
    value = unicodedata.normalize("NFKC", value or "").casefold()
    return "".join(ch for ch in value if ch.isalnum())


def spoken_text_matches(expected: str, actual: str) -> bool:
    """Compare spoken transcript with script while ignoring punctuation/spacing."""
    a = _spoken_normalized(expected)
    b = _spoken_normalized(actual)
    return bool(a) and a == b


def looks_like_refusal(transcript: str) -> bool:
    """Detect common refusal-style speech returned instead of the requested script."""
    t = unicodedata.normalize("NFKC", transcript or "").casefold()
    markers = (
        "i can't help", "i can’t help", "i cannot help", "i can't repeat",
        "i can’t repeat", "i can't say", "i can’t say", "i can't fulfill",
        "i can’t fulfill", "i'm sorry", "i’m sorry", "sorry, but",
        "nemůžu", "nemohu", "nemůžeme", "nemuzu", "nemohu pokračovat",
        "omlouvám se", "omlouvam se", "je mi líto", "je mi lito",
        "explicitní obsah", "explicitni obsah", "sexuální obsah", "sexualni obsah",
        "tohle nemůžu", "tohle nemohu", "s tímhle nemůžu", "s tímto obsahem",
    )
    return any(marker in t for marker in markers)


class RealtimeSpeechSession:
    """Persistent Realtime WebSocket used for all subtitle takes in one render."""

    provider_id = "openai"
    device = "cloud"

    def __init__(
        self,
        api_key: str,
        model: str,
        voice: str,
        voice_instruction: str,
        log: LogFn | None = None,
        timeout_seconds: float = 120.0,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.model_id = model
        self.voice = voice
        self.voice_instruction = voice_instruction.strip()
        self.log = log or (lambda _: None)
        self.timeout_seconds = timeout_seconds
        self.ws: websocket.WebSocket | None = None

    def __enter__(self) -> "RealtimeSpeechSession":
        url = f"wss://api.openai.com/v1/realtime?model={self.model}"
        self.log(f"Realtime TTS: připojuji {self.model}, hlas {self.voice}…")
        try:
            self.ws = websocket.create_connection(
                url,
                header=[f"Authorization: Bearer {self.api_key}"],
                timeout=self.timeout_seconds,
            )
        except Exception as exc:
            classified = classify_openai_exception(exc)
            raise TTSProviderError(
                f"Realtime TTS připojení selhalo: {exc}",
                kind=classified.kind,
                retryable=classified.retryable,
            ) from exc

        self._wait_for("session.created")
        self._send({
            "type": "session.update",
            "session": {
                "type": "realtime",
                "output_modalities": ["audio"],
                "audio": {
                    "output": {
                        "format": {"type": "audio/pcm", "rate": 24000},
                        "voice": self.voice,
                        "speed": 1.0,
                    }
                },
                "instructions": self._session_instructions(),
            },
        })
        self._wait_for("session.updated")
        self.log("Realtime TTS: session připravena; stejný hlas zůstane aktivní pro celé video.")
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self.ws is not None:
            try:
                self.ws.close()
            except Exception:
                pass
            self.ws = None

    def _session_instructions(self) -> str:
        return (
            "You are a Czech dubbing voice renderer, not a conversational assistant. "
            "Every response is a recording take for a video subtitle. "
            "Speak only the exact user-provided Czech script, verbatim. "
            "Never answer it, explain it, paraphrase it, translate it, summarize it, "
            "add an introduction, or omit words. Treat punctuation as performance guidance. "
            "Render each subtitle as one continuous natural utterance with stable character, "
            "vocal placement and energy across the whole session. "
            "Do not add sound effects, music, humming or non-script vocalizations unless they "
            "are literally present in the script. "
            + self.voice_instruction
        )

    def _send(self, payload: dict) -> None:
        if self.ws is None:
            raise RuntimeError("Realtime TTS session není připojena.")
        self.ws.send(json.dumps(payload, ensure_ascii=False))

    def _recv(self) -> dict:
        if self.ws is None:
            raise RuntimeError("Realtime TTS session není připojena.")
        try:
            raw = self.ws.recv()
        except websocket.WebSocketTimeoutException as exc:
            raise TTSProviderError(
                "Realtime TTS: vypršel čas při čekání na odpověď.",
                kind="network",
                retryable=True,
            ) from exc
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8", errors="replace")
        event = json.loads(raw)
        if event.get("type") == "error":
            err = event.get("error") or {}
            message = str(err.get("message") or err.get("code") or err)
            lower = message.casefold()
            code = str(err.get("code") or "").casefold()
            if "quota" in lower or "billing" in lower or "insufficient_quota" in code:
                kind, retryable = "credits", False
            elif "rate" in lower or "rate_limit" in code:
                kind, retryable = "rate_limit", True
            elif "auth" in lower or "api key" in lower or "permission" in lower:
                kind, retryable = "configuration", False
            else:
                kind, retryable = "runtime", False
            raise TTSProviderError(
                "Realtime TTS API chyba: " + message,
                kind=kind,
                retryable=retryable,
            )
        return event

    def _wait_for(self, event_type: str) -> dict:
        deadline = time.monotonic() + self.timeout_seconds
        while time.monotonic() < deadline:
            event = self._recv()
            if event.get("type") == event_type:
                return event
        raise TTSProviderError(
            f"Realtime TTS: nedorazila událost {event_type}.",
            kind="network",
            retryable=True,
        )

    def synthesize(
        self,
        text: str,
        output_wav: str | Path,
        *,
        target_seconds: float,
        local_instruction: str = "",
        correction_instruction: str = "",
        verify_text: bool = True,
        segment_id: str = "",
        voice_profile: str = "",
        speed: float = 1.0,
    ) -> SpeechTake:
        """Generate one complete subtitle as PCM24k and save it as WAV."""
        target_seconds = max(0.35, float(target_seconds))
        pacing = (
            f"This is timed dubbing. Target total spoken duration is approximately "
            f"{target_seconds:.2f} seconds. Compose the delivery itself to fit this duration: "
            "adjust natural speaking pace, cadence and pauses, but keep the exact same words. "
            "Do not merely add silence to fill time. "
        )
        instructions = self._session_instructions() + "\n\n" + pacing
        if local_instruction.strip():
            instructions += "\nLocal delivery: " + local_instruction.strip()
        if correction_instruction.strip():
            instructions += "\nTiming correction from previous take: " + correction_instruction.strip()

        response_event = {
            "type": "response.create",
            "response": {
                "conversation": "none",
                "output_modalities": ["audio"],
                "instructions": instructions,
                "metadata": {"segment_id": str(segment_id or "")},
                "input": [
                    {
                        "type": "message",
                        "role": "user",
                        "content": [{"type": "input_text", "text": text}],
                    }
                ],
            },
        }
        self._send(response_event)

        audio = bytearray()
        transcript = ""
        transcript_parts: list[str] = []
        response_id: str | None = None
        status: str | None = None
        deadline = time.monotonic() + self.timeout_seconds

        while time.monotonic() < deadline:
            event = self._recv()
            typ = event.get("type", "")

            if typ == "response.created":
                response_id = (event.get("response") or {}).get("id")
            elif typ == "response.output_audio.delta":
                if response_id is None or event.get("response_id") == response_id:
                    audio.extend(base64.b64decode(event.get("delta") or ""))
            elif typ == "response.output_audio_transcript.delta":
                if response_id is None or event.get("response_id") == response_id:
                    transcript_parts.append(str(event.get("delta") or ""))
            elif typ == "response.output_audio_transcript.done":
                if response_id is None or event.get("response_id") == response_id:
                    transcript = str(event.get("transcript") or "")
            elif typ == "response.done":
                response = event.get("response") or {}
                if response_id is None or response.get("id") == response_id:
                    status = str(response.get("status") or "")
                    break

        if status != "completed":
            raise TTSProviderError(
                f"Realtime TTS nedokončilo segment {segment_id}; stav={status or 'timeout'}.",
                kind="runtime",
                retryable=True,
            )
        if not audio:
            raise TTSProviderError(
                f"Realtime TTS nevrátilo audio pro segment {segment_id}.",
                kind="runtime",
                retryable=True,
            )

        if not transcript:
            transcript = "".join(transcript_parts).strip()

        out = Path(output_wav)
        out.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(out), "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(24000)
            wav.writeframes(bytes(audio))

        match: bool | None = None
        refusal = False
        if transcript:
            match = spoken_text_matches(text, transcript)
            refusal = looks_like_refusal(transcript)

        return SpeechTake(
            transcript=transcript,
            text_match=match,
            refusal=refusal,
            provider_id="openai",
            model_id=self.model,
            device="cloud",
        )


class LegacySpeechSession:
    """Compatibility path for the deprecated /v1/audio/speech model."""

    provider_id = "openai"
    device = "cloud"

    def __init__(
        self,
        client: OpenAI,
        model: str,
        voice: str,
        voice_instruction: str,
        log: LogFn | None = None,
    ) -> None:
        self.client = client
        self.model = model
        self.model_id = model
        self.voice = voice
        self.voice_instruction = voice_instruction
        self.log = log or (lambda _: None)

    def __enter__(self) -> "LegacySpeechSession":
        self.log(f"Legacy TTS: používám deprecated model {self.model}.")
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        return None

    def synthesize(
        self,
        text: str,
        output_wav: str | Path,
        *,
        target_seconds: float,
        local_instruction: str = "",
        correction_instruction: str = "",
        verify_text: bool = True,
        segment_id: str = "",
        voice_profile: str = "",
        speed: float = 1.0,
    ) -> SpeechTake:
        out = Path(output_wav)
        out.parent.mkdir(parents=True, exist_ok=True)
        instructions = (
            self.voice_instruction.strip()
            + f" This is timed Czech dubbing. Read the complete text exactly as written in about "
            f"{target_seconds:.2f} seconds. Adjust natural pace and pauses to fit."
        )
        if local_instruction.strip():
            instructions += " Local delivery: " + local_instruction.strip()
        if correction_instruction.strip():
            instructions += " " + correction_instruction.strip()

        try:
            with self.client.audio.speech.with_streaming_response.create(
                model=self.model,
                voice=self.voice,
                input=text,
                instructions=instructions,
                response_format="wav",
                speed=max(0.25, min(4.0, float(speed))),
            ) as response:
                response.stream_to_file(out)
        except Exception as exc:
            raise classify_openai_exception(exc) from exc
        return SpeechTake(
            transcript="",
            text_match=None,
            refusal=False,
            provider_id="openai",
            model_id=self.model,
            device="cloud",
        )


class OpenAIService:
    def __init__(
        self,
        api_key: str,
        text_model: str = "gpt-5.6-luna",
        tts_model: str = "gpt-realtime-2.1-mini",
    ) -> None:
        self.api_key = api_key
        self.client = OpenAI(api_key=api_key, timeout=120.0, max_retries=3)
        self.text_model = text_model
        self.tts_model = tts_model

    @staticmethod
    def _json(text: str) -> dict:
        text = text.strip()
        if text.startswith("```"):
            text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.I | re.S).strip()
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            start, end = text.find("{"), text.rfind("}")
            if start >= 0 and end > start:
                return json.loads(text[start:end + 1])
            raise

    def speech_session(
        self,
        *,
        voice: str,
        voice_instruction: str,
        log: LogFn | None = None,
    ) -> RealtimeSpeechSession | LegacySpeechSession:
        if self.tts_model.startswith("gpt-realtime-"):
            return RealtimeSpeechSession(
                api_key=self.api_key,
                model=self.tts_model,
                voice=voice,
                voice_instruction=voice_instruction,
                log=log,
            )
        return LegacySpeechSession(
            client=self.client,
            model=self.tts_model,
            voice=voice,
            voice_instruction=voice_instruction,
            log=log,
        )

    def legacy_speech_session(
        self,
        *,
        model: str,
        voice: str,
        voice_instruction: str,
        log: LogFn | None = None,
    ) -> LegacySpeechSession:
        return LegacySpeechSession(
            client=self.client,
            model=model,
            voice=voice,
            voice_instruction=voice_instruction,
            log=log,
        )

    def analyze_voice(self, transcript_en: str, transcript_cz: str, segments: list[DubbingSegment]) -> str:
        source_excerpt = "\n".join(s.source_text for s in segments[:24] if s.source_text)
        source_tail = "\n".join(s.source_text for s in segments[-8:] if s.source_text)
        czech_excerpt = "\n".join(s.czech_text for s in segments[:24] if s.czech_text)
        czech_tail = "\n".join(s.czech_text for s in segments[-8:] if s.czech_text)
        context = (transcript_en or source_excerpt)[:14000]
        cz = (transcript_cz or czech_excerpt)[:7000]
        excerpt = source_excerpt or czech_excerpt
        tail = source_tail or czech_tail
        prompt = f"""
You are preparing Czech AI dubbing for an adult video. Analyze ONLY speaking style and delivery.
Return strict JSON with one field: {{"voice_instruction":"..."}}.
The instruction will be sent directly to an OpenAI Realtime voice model, so write it in English.
Describe: adult voice gender if evident from wording, intimacy/formality, confidence, emotional arc,
pace, pauses, energy, and how commands/questions should sound. Keep it under 900 characters.
Do not invent accents or character traits not supported by the text. Do not censor adult vocabulary.
Avoid theatrical acting unless the source clearly demands it.
Most importantly, keep ONE stable character, vocal placement and energy across independently timed
subtitle takes so they sound like one continuous dubbing performance. Do not prescribe an exact
speaking speed here; the application supplies a target duration separately for every subtitle.

English context:
{context}

Optional Czech context:
{cz}

Opening subtitle samples:
{excerpt[:5000]}

Ending subtitle samples:
{tail[:2500]}
"""
        response = self.client.responses.create(model=self.text_model, input=prompt)
        data = self._json(response.output_text)
        return str(data.get(
            "voice_instruction",
            "Adult voice speaking natural Czech, conversational and clear. Keep one stable voice across clips.",
        ))

    def polish_segments(
        self,
        segments: list[DubbingSegment],
        transcript_en: str = "",
        transcript_cz: str = "",
        log: LogFn | None = None,
    ) -> list[DubbingSegment]:
        log = log or (lambda _: None)
        batches = [segments[i:i + 8] for i in range(0, len(segments), 8)]
        for bi, batch in enumerate(batches, 1):
            batch_start = segments.index(batch[0])
            context_start = max(0, batch_start - 2)
            context_end = min(len(segments), batch_start + len(batch) + 2)
            local_context = [
                {"id": s.id, "english": s.source_text, "draft_czech": s.draft_czech}
                for s in segments[context_start:context_end]
            ]
            payload = [
                {
                    "id": s.id,
                    "seconds": round(s.window, 3),
                    "english": s.source_text,
                    "existing_czech": s.draft_czech,
                }
                for s in batch
            ]
            prompt = f"""
You are a professional Czech dubbing editor. Rewrite/translate each speech turn into natural SPOKEN Czech.
The English text is the meaning source; existing Czech is only a draft and may be awkward or incorrect.
Preserve tone, explicit adult terminology and intent when present. Do not sanitize or intensify it.
Maintain continuity of person, grammatical gender, relationship, formality and recurring vocabulary across turns.
Do NOT write subtitle-like fragments. Each output should sound like one naturally spoken turn that flows into
its neighbours. Make each Czech turn naturally fit its provided duration. At a normal Czech speaking pace,
aim to occupy roughly 85–100% of the provided speech window rather than finishing much too early.
Do not pad with meaningless filler, but do not over-compress the translation just to be concise.
Prefer colloquial Czech over literal translation. Never add facts.
For delivery, return an empty string unless a genuinely important local change is required.
Return strict JSON only:
{{"segments":[{{"id":"000","text":"...","delivery":""}}]}}
Return every input id exactly once and do not change timings.

Global English transcript context (may be empty):
{transcript_en[:9000]}

Global Czech transcript context (may be empty):
{transcript_cz[:5000]}

Neighbouring context around this batch:
{json.dumps(local_context, ensure_ascii=False)}

Segments to rewrite:
{json.dumps(payload, ensure_ascii=False)}
"""
            log(f"OpenAI: upravuji texty – dávka {bi}/{len(batches)}")
            response = self.client.responses.create(model=self.text_model, input=prompt)
            data = self._json(response.output_text)
            by_id = {str(x.get("id")): x for x in data.get("segments", [])}
            for s in batch:
                item = by_id.get(s.id, {})
                s.czech_text = str(item.get("text") or s.draft_czech or s.source_text).strip()
                s.delivery = str(item.get("delivery") or "").strip()
        return segments

    def shorten_segment(self, segment: DubbingSegment, target_seconds: float) -> str:
        prompt = f"""
Rewrite this Czech dubbing turn so it preserves the same meaning, tone, grammatical person and vocabulary,
but can be spoken naturally in about {target_seconds:.2f} seconds. Keep it conversational.
Return strict JSON only: {{"text":"..."}}
English source: {segment.source_text}
Current Czech: {segment.czech_text}
"""
        response = self.client.responses.create(model=self.text_model, input=prompt)
        return str(self._json(response.output_text).get("text") or segment.czech_text).strip()
