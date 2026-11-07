"""Persistent MOSS-TTS CPU session, reusing XTTS WAV voice profiles."""
from __future__ import annotations

import json
import os
import subprocess
import threading
import uuid
from pathlib import Path

from .tts_provider import TTSTake, TTSProviderError
from .xtts import XttsSession, XttsVoiceProfile

MODEL = "OpenMOSS-Team/MOSS-TTS-Local-Transformer-v1.5"


def moss_max_duration(target_seconds: float) -> float:
    """Generous safety limit for a natural MOSS take (not a trimming target)."""
    return max(3.5, float(target_seconds) * 1.8 + 1.0)


def moss_max_tokens(target_seconds: float) -> int:
    """MOSS emits approximately 12.5 audio tokens/second; avoid 512-token runaways."""
    return max(64, min(2048, int(moss_max_duration(target_seconds) * 12.5) + 12))


def moss_python() -> Path:
    return Path(__file__).resolve().parent.parent / ".venv-moss" / "Scripts" / "python.exe"


class MossSession(XttsSession):
    provider_id = "moss"
    model_id = MODEL + "+dubber-r1"

    def __init__(self, *, profiles: dict[str, XttsVoiceProfile],
                 default_profile: str, log=None, cancel=None):
        super().__init__(home="", device="cpu", profiles=profiles,
                         default_profile=default_profile, log=log, cancel=cancel)

    def __enter__(self):
        python = moss_python()
        worker = Path(__file__).with_name("moss_worker.py")
        if not python.is_file():
            raise TTSProviderError(
                "Chybí .venv-moss. Nejprve spusť setup_moss_experiment.bat.",
                kind="configuration")
        env = os.environ.copy()
        env.update(PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
        self.log("MOSS: načítám model do RAM (CPU)…")
        self.proc = subprocess.Popen(
            [str(python), "-u", str(worker)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, encoding="utf-8", errors="replace", bufsize=1, env=env)
        threading.Thread(target=self._read_stdout, daemon=True).start()
        threading.Thread(target=self._read_stderr, daemon=True).start()
        try:
            ready = self._wait_message(
                lambda x: x.get("type") in {"ready", "error"}, timeout=900)
            if ready["type"] == "error":
                raise TTSProviderError(str(ready.get("message")), kind="configuration")
        except Exception:
            self.__exit__(None, None, None)
            raise
        self.device = "cpu"
        self.log("MOSS: model načten.")
        return self

    def profile_identity(self, requested: str) -> dict:
        p = self._profile(requested)
        return {"name": p.name, "reference_sha256": p.reference_hash(),
                "default_voice": bool(p.builtin_speaker or not p.reference_wav)}

    def synthesize(self, text, output_wav, *, target_seconds, local_instruction="",
                   correction_instruction="", verify_text=True, segment_id="",
                   voice_profile="", speed=1.0, seed_variant=0):
        if self.proc is None or self.proc.stdin is None:
            raise TTSProviderError("MOSS worker neběží.", kind="configuration")
        p = self._profile(voice_profile)
        reference = p.reference_wav if not p.builtin_speaker else ""
        if reference and not Path(reference).is_file():
            raise TTSProviderError("MOSS referenční WAV neexistuje.", kind="configuration")
        if p.builtin_speaker:
            self.log("MOSS: vestavěné hlasy Coqui nemají WAV; používám výchozí MOSS hlas.")
        req = uuid.uuid4().hex
        payload = {"op": "synthesize", "request_id": req, "text": text,
                   "output": str(Path(output_wav).resolve()),
                   "reference": reference, "seed": 42 + int(seed_variant),
                   "max_new_tokens": moss_max_tokens(target_seconds)}
        self.proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
        self.proc.stdin.flush()
        result = self._wait_message(
            lambda x: x.get("request_id") == req
            and x.get("type") in {"result", "error"}, timeout=7200)
        if result["type"] == "error":
            raise TTSProviderError(str(result.get("message")), kind="runtime")
        return TTSTake(text_match=True, refusal=False, provider_id="moss",
                       model_id=self.model_id, device="cpu",
                       generation_seconds=float(result.get("seconds", 0.0)))
