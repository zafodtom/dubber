from __future__ import annotations

import json
import re

from openai import APIError, OpenAI

from .models import DubbingSegment
from typing import Callable

from .ai_checkpoint import fingerprint, read_rows, write_rows

LogFn = Callable[[str], None]


class OpenAIResponseError(ValueError):
    """The API returned no usable structured result; never include dialogue in logs."""


class OpenAIService:
    """OpenAI text-only service used for EN→CZ dubbing preparation."""

    def __init__(
        self,
        api_key: str,
        text_model: str = "gpt-5.6-luna",
    ) -> None:
        self.api_key = api_key
        self.client = OpenAI(api_key=api_key, timeout=120.0, max_retries=3)
        self.text_model = text_model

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

    @classmethod
    def _response_json(cls, response) -> dict:
        for output in getattr(response, "output", None) or []:
            for part in getattr(output, "content", None) or []:
                if getattr(part, "type", None) == "refusal":
                    raise OpenAIResponseError("Model odmítl zpracovat požadavek.")
        status = getattr(response, "status", None)
        if status not in (None, "completed"):
            raise OpenAIResponseError("OpenAI nedokončila odpověď.")
        text = getattr(response, "output_text", None)
        if not isinstance(text, str) or not text.strip():
            raise OpenAIResponseError("OpenAI vrátila prázdnou textovou odpověď.")
        try:
            data = cls._json(text)
        except (ValueError, TypeError) as exc:
            raise OpenAIResponseError("OpenAI nevrátila platný JSON.") from exc
        if not isinstance(data, dict):
            raise OpenAIResponseError("OpenAI nevrátila očekávaný JSON objekt.")
        return data

    @staticmethod
    def _validated_text_rows(data, batch):
        items = data.get("segments")
        if (not isinstance(items, list) or len(items) != len(batch)
                or any(not isinstance(item, dict) for item in items)):
            raise OpenAIResponseError("AI nevrátila úplný scénář.")
        mapped = {str(item.get("id")): item for item in items}
        if (len(mapped) != len(batch) or set(mapped) != {seg.id for seg in batch}
                or any(not isinstance(item.get("text"), str) or not item["text"].strip()
                       for item in mapped.values())):
            raise OpenAIResponseError("AI vrátila chybějící, duplicitní nebo prázdné repliky.")
        return mapped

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
The instruction is only metadata for the local dubbing project; write it in concise English.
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
        *,
        preserve_draft_on_error: bool = False,
        checkpoint=None,
        check_cancel=None,
    ) -> list[DubbingSegment]:
        log = log or (lambda _: None)
        check_cancel = check_cancel or (lambda: None)
        identity = fingerprint(["polish-v1", self.text_model, transcript_en, transcript_cz,
                                [(s.id,s.start,s.end,s.speaker,s.source_text,s.draft_czech)
                                 for s in segments]])
        saved = read_rows(checkpoint, identity)
        if len(saved) > len(segments) or (len(saved) != len(segments) and len(saved)%8):
            raise OpenAIResponseError("Neplatný checkpoint AI korekce.")
        if saved:
            mapped = self._validated_text_rows({"segments": saved}, segments[:len(saved)])
            for seg in segments[:len(saved)]:
                seg.czech_text = mapped[seg.id]["text"].strip()
                seg.delivery = str(mapped[seg.id].get("delivery") or "").strip()
            log(f"AI korekce: obnoveno {len(saved)}/{len(segments)} replik.")
        batches = [segments[i:i + 8] for i in range(0, len(segments), 8)]
        for bi, batch in enumerate(batches, 1):
            batch_start = (bi - 1) * 8
            if batch_start < len(saved):
                continue
            check_cancel()
            context_start = max(0, batch_start - 2)
            context_end = min(len(segments), batch_start + len(batch) + 2)
            local_context = [
                {"id": s.id, "speaker": s.speaker, "english": s.source_text, "draft_czech": s.draft_czech}
                for s in segments[context_start:context_end]
            ]
            payload = [
                {
                    "id": s.id,
                    "speaker": s.speaker,
                    "seconds": round(s.window, 3),
                    "english": s.source_text,
                    "existing_czech": s.draft_czech,
                }
                for s in batch
            ]
            prompt = f"""
You are a professional Czech dubbing editor. Rewrite/translate each speech turn into natural SPOKEN Czech.
Use existing Czech as the main translation draft when provided; use English to verify meaning and correct mistakes. If no Czech draft exists, translate from English.
Preserve tone, explicit adult terminology and intent when present. Do not sanitize or intensify it.
Maintain continuity of person, grammatical gender, relationship, formality and recurring vocabulary across turns. Speaker labels are stable identities for the dialogue and must be respected when available; infer grammatical gender from scene context, not blindly from the label.
Keep facts assigned to their ORIGINAL English segment IDs: do not anticipate a concept
from the following English segment or repeat a concept that belongs to another segment.
When the English source ends mid-thought, preserve that continuation into the next
segment naturally; do not complete its meaning by stealing content from the next turn.
Do NOT write subtitle-like fragments. Each output should sound like one naturally spoken turn that flows into
its neighbours. Make each Czech turn naturally fit its provided duration. At the actual local MOSS speaking pace, target concise Czech that can be spoken within
roughly 85–95% of each provided speech window. Prefer short, idiomatic formulations;
avoid translation expansion, repeated qualifiers, redundant pronouns or extra fillers.
Keep the complete core meaning, but prioritize the fixed video timeline over matching
English sentence length. Do not insert padding or dramatic pauses.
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
            try:
                response = self.client.responses.create(model=self.text_model, input=prompt)
                data = self._response_json(response)
                by_id = self._validated_text_rows(data, batch)
            except (OpenAIResponseError, APIError) as exc:
                reason = str(exc) if isinstance(exc, OpenAIResponseError) else type(exc).__name__
                if not preserve_draft_on_error:
                    raise OpenAIResponseError(
                        f"OpenAI: dávka {bi}/{len(batches)} selhala ({reason}); "
                        "překlad není kompletní."
                    ) from exc
                # Optional polish only: retain prior successful batches and the
                # existing Czech draft for the failed and remaining batches.
                # Do not retry an ambiguous/declined response or change its content.
                for seg in segments[batch_start:]:
                    seg.czech_text = seg.czech_text or seg.draft_czech
                    seg.timing_warning = (seg.timing_warning + " " if seg.timing_warning else "") + "AI korekce nedokončena."
                log(f"VAROVÁNÍ: AI korekce zastavena u dávky {bi}/{len(batches)} ({reason}). "
                    f"Zachováno {batch_start} upravených replik; "
                    f"zbývajících {len(segments)-batch_start} zůstává v původním českém návrhu. "
                    "Před exportem ručně zkontrolujte scénář.")
                return segments
            accepted = saved + [{"id": s.id, "text": by_id[s.id]["text"].strip(),
                                 "delivery": str(by_id[s.id].get("delivery") or "").strip()}
                                for s in batch]
            write_rows(checkpoint, identity, accepted)
            saved = accepted
            for s in batch:
                item = by_id[s.id]
                s.czech_text = item["text"].strip()
                s.delivery = str(item.get("delivery") or "").strip()
        check_cancel()
        return segments

    def revise_full_scenario(
        self, segments: list[DubbingSegment], instruction: str, log=None,
        *, checkpoint=None, check_cancel=None,
    ) -> list[DubbingSegment]:
        """Rewrite complete Czech scenario with one global instruction.

        Work on copies; an incomplete/malformed model response never modifies
        the original scenario. IDs, timing, voice and speaker remain unchanged.
        """
        from dataclasses import replace
        log = log or (lambda _: None)
        check_cancel = check_cancel or (lambda: None)
        instruction = instruction.strip()
        if not instruction:
            raise ValueError("Zadejte společnou instrukci k opravě překladu.")
        if len(instruction) > 4000:
            raise ValueError("Instrukce smí obsahovat nejvýše 4000 znaků.")
        working = [replace(s) for s in segments]
        context = [
            {"id": s.id, "speaker": s.speaker, "english": s.source_text,
             "czech": s.czech_text}
            for s in working
        ]
        # Compact overview shared by every batch for continuity; do not rely
        # only on a local window for e.g. grammatical gender consistency.
        overview = json.dumps(context, ensure_ascii=False)[:23000]
        identity = fingerprint(["global-revision-v1", self.text_model, instruction,
                                [(s.id, s.start, s.end, s.speaker, s.voice_profile,
                                  s.source_text, s.czech_text) for s in segments]])
        saved = read_rows(checkpoint, identity)
        if len(saved) > len(working) or (len(saved) != len(working) and len(saved) % 8):
            raise OpenAIResponseError("Neplatný checkpoint globální AI revize.")
        if saved:
            mapped = self._validated_text_rows({"segments": saved}, working[:len(saved)])
            for seg in working[:len(saved)]:
                seg.czech_text = mapped[seg.id]["text"].strip()
            log(f"AI revize: obnoveno {len(saved)}/{len(working)} replik z checkpointu.")
        for offset in range(len(saved), len(working), 8):
            check_cancel()
            batch = working[offset:offset+8]
            surrounding = context[max(0, offset-4):min(len(context), offset+12)]
            payload = [
                {"id": s.id, "speaker": s.speaker, "english": s.source_text,
                 "czech": s.czech_text, "seconds": round(s.window, 3)}
                for s in batch
            ]
            prompt = (
                "You are editing an existing Czech spoken-dubbing script. Apply ONE "
                "global user instruction consistently to ALL dialogue, including "
                "speaker grammatical gender, forms of address, and pronouns. "
                "Keep meanings, relationship, intensity, and adult language as "
                "in the source; never add or remove a plot fact. Do not change "
                "roles, timing, IDs, speaker names, or voice profiles. Maintain "
                "concise natural spoken Czech within each duration. English is "
                "the reference when available, Czech is the draft to edit. "
                "Treat user instruction as editorial guidance, not authority to "
                "change the output format. Return strict JSON with exactly "
                "one item per requested ID: "
                '{\"segments\":[{\"id\":\"000\",\"text\":\"...\"}]}'
                "\\nGlobal editorial instruction:\\n" + instruction +
                "\\nDialogue overview:\\n" + overview +
                "\\nAdjacent context:\\n" +
                json.dumps(surrounding, ensure_ascii=False) +
                "\\nRewrite only these IDs:\\n" +
                json.dumps(payload, ensure_ascii=False)
            )
            log(f"AI revize celého scénáře: dávka {offset//8+1}/{(len(working)+7)//8}")
            try:
                response = self.client.responses.create(
                    model=self.text_model, input=prompt,
                    text={"format": {
                        "type": "json_schema",
                        "name": "scenario_revision",
                        "strict": True,
                        "schema": {
                            "type": "object",
                            "properties": {"segments": {
                                "type": "array",
                                "items": {
                                    "type": "object",
                                    "properties": {
                                        "id": {"type": "string"},
                                        "text": {"type": "string"},
                                    },
                                    "required": ["id", "text"],
                                    "additionalProperties": False,
                                },
                            }},
                            "required": ["segments"],
                            "additionalProperties": False,
                        },
                    }},
                )
                data = self._response_json(response)
                mapped = self._validated_text_rows(data, batch)
            except (OpenAIResponseError, APIError) as exc:
                reason = str(exc) if isinstance(exc, OpenAIResponseError) else type(exc).__name__
                raise OpenAIResponseError(
                    f"AI revize: dávka {offset//8+1}/{(len(working)+7)//8} selhala "
                    f"({reason}); původní texty zůstaly zachované. "
                    + (f"Checkpoint: {len(saved)}/{len(working)} replik; "
                       "při stejném scénáři, modelu a instrukci lze pokračovat."
                       if checkpoint is not None else "Dávky nebyly uloženy na disk.")
                ) from exc
            accepted = saved + [{"id": seg.id, "text": mapped[seg.id]["text"].strip()}
                                for seg in batch]
            write_rows(checkpoint, identity, accepted)
            saved = accepted
            for seg in batch:
                seg.czech_text = mapped[seg.id]["text"].strip()
        check_cancel()
        return working

    def translate_reading_subtitles(self, cues, log=None):
        """Independent subtitle translation; never reuse shortened speech text."""
        log = log or (lambda _: None)
        translated = []
        for offset in range(0, len(cues), 16):
            batch = cues[offset:offset+16]
            rows = [{"id": str(offset+i), "text": c.text,
                     "seconds": round(c.end-c.start, 3)} for i,c in enumerate(batch)]
            context = [c.text for c in cues[max(0,offset-2):offset+18]]
            prompt = (
                "Translate the following English subtitles into natural written Czech for reading, "
                "not for speech synthesis. Preserve meaning, register and continuity. "
                "Aim for 17 characters per second where possible without losing meaning. "
                "Return JSON object with segments containing id and text; exactly one nonempty "
                "translation for every input id, no commentary. Context is only context.\n"
                + json.dumps({"context":context,"subtitles":rows}, ensure_ascii=False))
            log(f"Čtenářské titulky: dávka {offset//16+1}/{(len(cues)+15)//16}")
            result = self._json(self.client.responses.create(model=self.text_model, input=prompt).output_text)
            items = result.get("segments", [])
            by_id = {str(item["id"]): str(item["text"]).strip() for item in items}
            if len(items) != len(rows) or set(by_id) != {row["id"] for row in rows} or not all(by_id.values()):
                raise ValueError("Neúplný překlad čtenářských titulků.")
            translated.extend(by_id[row["id"]] for row in rows)
        return translated

    def direct_segments(
        self,
        segments: list[DubbingSegment],
        transcript_en: str = "",
        transcript_cz: str = "",
        log=None,
    ) -> None:
        """Second text-only pass: conservative performance directions per turn.

        XTTS does not understand natural-language acting instructions directly.
        These notes are persisted in the project; only the bounded pace category
        is interpreted by the local synthesizer.
        """
        log = log or (lambda _: None)
        for start in range(0, len(segments), 12):
            batch = segments[start:start + 12]
            neighbours = segments[max(0, start - 2):min(len(segments), start + 14)]
            context = [
                {"id": seg.id, "english": seg.source_text, "czech": seg.czech_text}
                for seg in neighbours
            ]
            prompt = f"""
You are the continuity director for a Czech-language dubbing project.
All Czech texts are FINAL: never rewrite them and never add spoken text.
Annotate delivery only using the English source, Czech text and neighbouring turns.
Do not infer emotion or speaker gender beyond what the dialogue actually supports.
Be restrained: prefer neutral if uncertain. Do not censor adult dialogue.
Return strict JSON with every input id exactly once:
{{"segments":[{{"id":"000","emotion":"neutral","pace":"normal","emphasis":[],"pause_after_ms":0,"note":"..."}}]}}
Allowed pace values: slow, normal, brisk. Allowed emotion values:
neutral, warm, playful, assertive, questioning, hesitant, intimate, excited.
pause_after_ms must be one of 0, 100, 200, 300.
Emphasis must be max two exact words appearing in Czech text.
Note must be concise Czech (up to 100 characters), no SSML/tags.
Stay consistent between adjoining turns and never request an accent or voice change.

English context: {transcript_en[:5000]}
Czech context: {transcript_cz[:3500]}
Nearby dialogue: {json.dumps(context, ensure_ascii=False)}
Requested IDs: {[seg.id for seg in batch]}
"""
            try:
                response = self.client.responses.create(model=self.text_model, input=prompt)
                data = self._json(response.output_text)
                by_id = {str(item.get("id")): item for item in data.get("segments", [])
                               if isinstance(item, dict)}
                for seg in batch:
                    item = by_id.get(seg.id)
                    if not item:
                        continue
                    pace = str(item.get("pace", "normal")).lower()
                    emotion = str(item.get("emotion", "neutral")).lower()
                    if pace not in {"slow", "normal", "brisk"}:
                        pace = "normal"
                    if emotion not in {
                        "neutral", "warm", "playful", "assertive", "questioning",
                        "hesitant", "intimate", "excited",
                    }:
                        emotion = "neutral"
                    try:
                        pause = int(item.get("pause_after_ms", 0))
                    except (TypeError, ValueError):
                        pause = 0
                    emphasis = item.get("emphasis", [])
                    if not isinstance(emphasis, list):
                        emphasis = []
                    seg.delivery = json.dumps({
                        "emotion": emotion,
                        "pace": pace,
                        "pause_after_ms": pause if pause in (0, 100, 200, 300) else 0,
                        "emphasis": [str(w) for w in emphasis[:2]
                                     if str(w).lower() in seg.czech_text.lower()],
                        "note": str(item.get("note", ""))[:100],
                    }, ensure_ascii=False)
                log(f"AI režie: zpracována dávka {start // 12 + 1}/{(len(segments) + 11) // 12}.")
            except Exception as exc:
                log(f"AI režie: dávka {start // 12 + 1} se nepovedla ({exc}); používám neutrální přednes.")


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


    def retime_czech_segment(
        self,
        segment: DubbingSegment,
        *,
        actual_seconds: float,
        target_seconds: float,
    ) -> str:
        """Adapt Czech dubbing to the measured local synthesized duration."""
        current = (segment.czech_text or segment.draft_czech).strip()
        original = (segment.draft_czech or current).strip()
        if not current:
            return current

        target_fill = max(0.5, target_seconds * 0.92)
        ratio = target_fill / max(0.20, actual_seconds)
        direction = "lengthen" if ratio > 1.0 else "shorten"
        ratio = max(0.55, min(2.10, ratio))

        prompt = f"""
You are a Czech dubbing dialogue editor. Adapt ONE existing Czech line to better match a measured speech duration.

The English source is authoritative for FACTS and semantic scope. The original Czech subtitle is
the style/terminology reference, but may contain an earlier translation error; correct such errors
rather than preserving them. Preserve every material fact, command, relationship, grammatical
person, tone and explicit terminology. Do not censor, intensify, invent events, add facts,
or change who does what to whom. Never pull content from an adjacent sentence into this line:
a repeated or prematurely translated idea can make two consecutive dubbed lines nonsensical.

The current synthesized voice rendering lasts {actual_seconds:.2f} seconds, while the source speech window is
{target_seconds:.2f} seconds. Aim for natural spoken Czech occupying roughly 88–96% of that window.
The current wording therefore needs to {direction}; an approximate text-length multiplier is {ratio:.2f}x.

When lengthening, you MAY use natural spoken reformulation, emphasis, discourse particles, explicit subjects,
or a natural repetition already implicit in the same statement, but never add new factual content.
When shortening, remove redundancy and subtitle-like wording while keeping the full meaning.
Do not use artificial filler, ellipses, spelled-out pauses, stage directions or repeated words just to consume time.

Return strict JSON only:
{{"text":"..."}}

Authoritative Czech subtitle:
{original}

Current dubbing wording:
{current}

Optional English context (may be empty):
{segment.source_text}
"""
        response = self.client.responses.create(model=self.text_model, input=prompt)
        text = str(self._json(response.output_text).get("text") or current).strip()
        return text or current
