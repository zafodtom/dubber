from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Callable

from openai import OpenAI

from .models import DubbingSegment

LogFn = Callable[[str], None]


class OpenAIService:
    def __init__(self, api_key: str, text_model: str = "gpt-5.6-luna", tts_model: str = "gpt-4o-mini-tts") -> None:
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

    def analyze_voice(self, transcript_en: str, transcript_cz: str, segments: list[DubbingSegment]) -> str:
        excerpt = "\n".join(s.source_text for s in segments[:24])
        tail = "\n".join(s.source_text for s in segments[-8:])
        context = (transcript_en or excerpt)[:14000]
        cz = (transcript_cz or "")[:7000]
        prompt = f"""
You are preparing Czech AI dubbing for an adult video. Analyze ONLY speaking style and delivery.
Return strict JSON with one field: {{"voice_instruction":"..."}}.
The instruction will be sent directly to an OpenAI TTS model, so write it in English.
Describe: adult voice gender if evident from wording, intimacy/formality, confidence, emotional arc,
pace, pauses, energy, and how commands/questions should sound. Keep it under 900 characters.
Do not invent accents or character traits not supported by the text. Do not censor adult vocabulary.
Avoid theatrical acting unless the source clearly demands it.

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
        return str(data.get("voice_instruction", "Adult voice speaking natural Czech, conversational and clear."))

    def polish_segments(self, segments: list[DubbingSegment], transcript_en: str = "", transcript_cz: str = "", log: LogFn | None = None) -> list[DubbingSegment]:
        log = log or (lambda _: None)
        batches = [segments[i:i + 12] for i in range(0, len(segments), 12)]
        for bi, batch in enumerate(batches, 1):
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
You are a professional Czech dubbing editor. Rewrite/translate each subtitle group into natural SPOKEN Czech.
The English text is the meaning source; existing Czech is only a draft and may be awkward or incorrect.
Preserve tone, explicit adult terminology and intent when present. Do not sanitize or intensify it.
Make each Czech line comfortably speakable inside its provided duration at a natural pace.
Prefer concise colloquial Czech over literal translation. Never add facts.
Return strict JSON only:
{{"segments":[{{"id":"000","text":"...","delivery":"short English TTS delivery cue"}}]}}
Return every input id exactly once and do not change timings.

Global English transcript context (may be empty):
{transcript_en[:6500]}

Global Czech transcript context (may be empty):
{transcript_cz[:3500]}

Segments:
{json.dumps(payload, ensure_ascii=False)}
"""
            log(f"OpenAI: upravuji texty – dávka {bi}/{len(batches)}")
            response = self.client.responses.create(model=self.text_model, input=prompt)
            data = self._json(response.output_text)
            by_id = {str(x.get("id")): x for x in data.get("segments", [])}
            for s in batch:
                item = by_id.get(s.id, {})
                s.czech_text = str(item.get("text") or s.draft_czech or s.source_text).strip()
                s.delivery = str(item.get("delivery") or "Natural, conversational delivery.").strip()
        return segments

    def shorten_segment(self, segment: DubbingSegment, target_seconds: float) -> str:
        prompt = f"""
Rewrite this Czech dubbing line so it preserves the same meaning and tone but can be spoken naturally in about
{target_seconds:.2f} seconds. Keep explicit adult wording if present; do not sanitize or intensify it.
Return strict JSON only: {{"text":"..."}}
English source: {segment.source_text}
Current Czech: {segment.czech_text}
"""
        response = self.client.responses.create(model=self.text_model, input=prompt)
        return str(self._json(response.output_text).get("text") or segment.czech_text).strip()

    def synthesize(self, text: str, output_wav: str | Path, voice: str, instructions: str, speed: float = 1.0) -> None:
        out = Path(output_wav)
        out.parent.mkdir(parents=True, exist_ok=True)
        with self.client.audio.speech.with_streaming_response.create(
            model=self.tts_model,
            voice=voice,
            input=text,
            instructions=instructions,
            response_format="wav",
            speed=speed,
        ) as response:
            response.stream_to_file(out)
