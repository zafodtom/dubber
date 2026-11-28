from __future__ import annotations

import json
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

from .media import ffmpeg_exe, wav_duration
from .tts_cache import app_data_dir, sha256_file
from .tts_provider import GenerationCancelled, TTSTake, TTSProviderError

XTTS_MODEL_NAME = "tts_models/multilingual/multi-dataset/xtts_v2"
XTTS_MODEL_VERSION = "2.0.3"
COQUI_TTS_VERSION = "0.28.0"
XTTS_INFERENCE_REV = 5

BUILTIN_XTTS_SPEAKERS = (
    "Ana Florence", "Claribel Dervla", "Daisy Studious",
    "Barbora MacLean", "Maja Ruoho",
)
BUILTIN_PROFILE_PREFIX = "Coqui · "


def builtin_voice_profiles() -> dict[str, "XttsVoiceProfile"]:
    return {
        f"{BUILTIN_PROFILE_PREFIX}{speaker}": XttsVoiceProfile(
            name=f"{BUILTIN_PROFILE_PREFIX}{speaker}",
            reference_wav="", builtin_speaker=speaker,
        )
        for speaker in BUILTIN_XTTS_SPEAKERS
    }

MODEL_DOWNLOAD_GB = 2.1

LogFn = Callable[[str], None]
CancelFn = Callable[[], bool]


def default_xtts_home() -> Path:
    return app_data_dir() / "xtts"


def default_xtts_env() -> Path:
    return default_xtts_home() / ".venv"


def xtts_python(home: str | Path | None = None) -> Path:
    root = Path(home) if home else default_xtts_home()
    return root / ".venv" / "Scripts" / "python.exe"


def prepare_reference_wav(source: str | Path, destination: str | Path) -> float:
    """Normalize a voice reference to mono PCM 24 kHz and return its duration."""
    src = Path(source)
    dst = Path(destination)
    if not src.exists():
        raise TTSProviderError(f"Referenční WAV nebyl nalezen: {src}", kind="configuration")
    dst.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        [
            ffmpeg_exe(), "-hide_banner", "-nostdin", "-y",
            "-i", str(src),
            "-vn", "-ac", "1", "-ar", "24000",
            "-c:a", "pcm_s16le",
            str(dst),
        ],
        capture_output=True,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=120,
    )
    if proc.returncode != 0:
        raise TTSProviderError(
            "Referenční WAV se nepodařilo převést do PCM 24 kHz:\n" + (proc.stderr or "")[-2500:],
            kind="configuration",
        )
    duration = wav_duration(dst)
    if duration < 3.0:
        dst.unlink(missing_ok=True)
        raise TTSProviderError(
            f"Referenční hlas má pouze {duration:.1f} s. XTTS potřebuje alespoň přibližně 3 s; "
            "pro stabilnější klon doporučuji 6–10 s čisté řeči.",
            kind="configuration",
        )
    return duration


def worker_script_path() -> Path:
    if getattr(sys, "frozen", False):
        base = Path(getattr(sys, "_MEIPASS", Path(sys.executable).parent))
        candidate = base / "dubber" / "xtts_worker.py"
        if candidate.exists():
            return candidate
    return Path(__file__).with_name("xtts_worker.py")


@dataclass(slots=True)
class XttsVoiceProfile:
    name: str
    reference_wav: str
    builtin_speaker: str = ""
    speed: float = 1.0
    temperature: float = 0.65
    length_penalty: float = 1.0
    repetition_penalty: float = 4.0
    top_p: float = 0.80
    top_k: int = 40

    def reference_hash(self) -> str:
        if not self.reference_wav or self.builtin_speaker:
            return ""
        p = Path(self.reference_wav)
        return sha256_file(p) if p.is_file() else ""

    def cache_identity(self) -> dict:
        return {
            "name": self.name,
            "reference_sha256": self.reference_hash(),
            **({"builtin_speaker": self.builtin_speaker} if self.builtin_speaker else {}),
            "speed": round(float(self.speed), 4),
            "temperature": round(float(self.temperature), 4),
            "length_penalty": round(float(self.length_penalty), 4),
            "repetition_penalty": round(float(self.repetition_penalty), 4),
            "top_p": round(float(self.top_p), 4),
            "top_k": int(self.top_k),
        }


class XttsProfileStore:
    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path) if path else app_data_dir() / "xtts_profiles.json"
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def load(self) -> dict[str, XttsVoiceProfile]:
        if not self.path.exists():
            return {}
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except Exception:
            return {}
        result: dict[str, XttsVoiceProfile] = {}
        migrated = False
        for item in raw.get("profiles", []):
            try:
                data = dict(item)
                # Profiles created before inference revision 3 used exploratory
                # sampling defaults that were less stable for Czech dubbing.
                if "repetition_penalty" not in data:
                    data["temperature"] = 0.65
                    data["length_penalty"] = 1.0
                    data["repetition_penalty"] = 4.0
                    data["top_p"] = 0.80
                    data["top_k"] = 40
                    migrated = True
                profile = XttsVoiceProfile(**data)
                if profile.name not in builtin_voice_profiles():
                    result[profile.name] = profile
            except Exception:
                continue
        if migrated:
            self.save(result)
        return result

    def available(self) -> dict[str, XttsVoiceProfile]:
        """All selectable voices, without changing load() persistence semantics."""
        return {**builtin_voice_profiles(), **self.load()}

    def save(self, profiles: dict[str, XttsVoiceProfile]) -> None:
        payload = {"profiles": [asdict(p) for p in profiles.values() if not p.builtin_speaker]}
        self.path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    def upsert(self, profile: XttsVoiceProfile) -> None:
        if profile.name in builtin_voice_profiles() or profile.builtin_speaker:
            raise ValueError("Vestavěný hlas Coqui nelze přepsat.")
        profiles = self.load()
        profiles[profile.name] = profile
        self.save(profiles)

    def remove(self, name: str) -> None:
        if name in builtin_voice_profiles():
            raise ValueError("Vestavěný hlas Coqui nelze odstranit.")
        profiles = self.load()
        profiles.pop(name, None)
        self.save(profiles)


@dataclass(slots=True)
class XttsStatus:
    state: str
    message: str
    environment_ready: bool = False
    model_ready: bool = False
    home: str = ""
    python: str = ""


class XttsManager:
    def __init__(self, home: str | Path | None = None, log: LogFn | None = None) -> None:
        self.home = Path(home) if home else default_xtts_home()
        self.log = log or (lambda _: None)

    @property
    def python(self) -> Path:
        return xtts_python(self.home)

    @property
    def marker(self) -> Path:
        return self.home / "model_ready.json"

    def status(self) -> XttsStatus:
        env_ready = self.python.exists()
        model_ready = self.marker.exists()
        if not env_ready:
            return XttsStatus(
                "not_installed",
                "XTTS prostředí není nainstalováno.",
                False,
                False,
                str(self.home),
                str(self.python),
            )
        if not model_ready:
            return XttsStatus(
                "environment_ready",
                "Python prostředí je připravené, model XTTS-v2 ještě není stažen.",
                True,
                False,
                str(self.home),
                str(self.python),
            )
        return XttsStatus(
            "ready",
            "XTTS-v2 je připraven.",
            True,
            True,
            str(self.home),
            str(self.python),
        )

    @staticmethod
    def _probe_compatible_python(command: list[str]) -> tuple[int, int, int] | None:
        """Return (major, minor, bits) for a supported CPython, otherwise None."""
        try:
            probe = subprocess.run(
                [
                    *command,
                    "-c",
                    (
                        "import struct,sys;"
                        "print(f'{sys.version_info.major}.{sys.version_info.minor} "
                        "{struct.calcsize(\"P\") * 8}')"
                    ),
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=15,
            )
            if probe.returncode != 0:
                return None
            version, bits_text = probe.stdout.strip().split()
            major_text, minor_text = version.split(".", 1)
            major, minor, bits = int(major_text), int(minor_text), int(bits_text)
            if major == 3 and 10 <= minor < 15 and bits == 64:
                return major, minor, bits
        except Exception:
            return None
        return None

    def _bootstrap_python(self) -> list[str]:
        candidates: list[list[str]] = []

        # When running from source, prefer the base interpreter behind Dubber's
        # existing venv. This avoids requiring a second Python installation.
        if not getattr(sys, "frozen", False):
            base = getattr(sys, "_base_executable", None)
            if base and Path(base).exists():
                candidates.append([str(base)])
            if Path(sys.executable).name.lower().startswith("python"):
                candidates.append([sys.executable])

        # For the packaged EXE, or when the current interpreter is unsuitable,
        # discover any supported 64-bit Python from the Windows launcher.
        launcher = shutil.which("py")
        if launcher:
            for version in ("3.14", "3.13", "3.12", "3.11", "3.10"):
                candidates.append([launcher, f"-{version}"])
            candidates.append([launcher, "-3"])

        python = shutil.which("python")
        if python:
            candidates.append([python])

        seen: set[tuple[str, ...]] = set()
        for command in candidates:
            key = tuple(command)
            if key in seen:
                continue
            seen.add(key)
            info = self._probe_compatible_python(command)
            if info is not None:
                major, minor, bits = info
                self.log(
                    f"XTTS: používám Python {major}.{minor} {bits}-bit: "
                    + " ".join(command)
                )
                return command

        raise TTSProviderError(
            "Pro lokální XTTS nebyl nalezen kompatibilní 64bit Python. "
            "coqui-tts 0.28.0 podporuje Python 3.10 až 3.14. "
            "Nainstalujte některou z těchto verzí x64; Dubber pak XTTS prostředí vytvoří automaticky.",
            kind="configuration",
        )

    @staticmethod
    def _detect_nvidia_vram_gb() -> float:
        nvidia_smi = shutil.which("nvidia-smi")
        if not nvidia_smi:
            return 0.0
        try:
            probe = subprocess.run(
                [
                    nvidia_smi,
                    "--query-gpu=memory.total",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=15,
            )
            if probe.returncode != 0:
                return 0.0
            values = []
            for line in probe.stdout.splitlines():
                try:
                    values.append(float(line.strip()) / 1024.0)
                except ValueError:
                    continue
            return max(values, default=0.0)
        except Exception:
            return 0.0

    def _select_install_backend(self, requested: str) -> str:
        requested = (requested or "auto").lower()
        if requested == "cpu":
            return "cpu"

        vram = self._detect_nvidia_vram_gb()
        if requested == "cuda":
            if vram <= 0:
                raise TTSProviderError(
                    "CUDA bylo vyžádáno, ale Dubber přes nvidia-smi nenašel použitelné NVIDIA GPU.",
                    kind="configuration",
                )
            if vram < 6.0:
                raise TTSProviderError(
                    f"CUDA GPU má pouze {vram:.1f} GB VRAM. Pro stabilní XTTS-v2 vyžaduje "
                    "Dubber alespoň 6 GB; zvolte CPU nebo Auto.",
                    kind="configuration",
                )
            return "cuda"

        if vram >= 6.0:
            self.log(f"XTTS Auto: detekováno NVIDIA GPU s {vram:.1f} GB VRAM; zkusím CUDA 12.6.")
            return "cuda"

        if vram > 0:
            self.log(f"XTTS Auto: NVIDIA GPU má jen {vram:.1f} GB VRAM; volím CPU.")
        else:
            self.log("XTTS Auto: vhodné NVIDIA GPU nebylo ověřeno; volím CPU.")
        return "cpu"

    def _run_stream(self, cmd: list[str], *, env: dict[str, str] | None = None) -> None:
        self.log("$ " + " ".join(f'"{x}"' if " " in x else x for x in cmd))
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            line = line.rstrip()
            if line:
                self.log(line)
        rc = proc.wait()
        if rc:
            raise TTSProviderError(
                f"Příkaz XTTS skončil chybou {rc}.",
                kind="configuration",
            )

    def install(
        self,
        *,
        accept_cpml: bool,
        device: str = "cpu",
    ) -> XttsStatus:
        if not accept_cpml:
            raise TTSProviderError(
                "Model XTTS-v2 lze stáhnout až po odsouhlasení Coqui Public Model License.",
                kind="configuration",
            )

        self.home.mkdir(parents=True, exist_ok=True)
        if not self.python.exists():
            self.log("XTTS: vytvářím oddělené kompatibilní Python prostředí…")
            self._run_stream([*self._bootstrap_python(), "-m", "venv", str(self.home / ".venv")])

        self.log("XTTS: aktualizuji pip…")
        self._run_stream([str(self.python), "-m", "pip", "install", "--upgrade", "pip"])

        backend = self._select_install_backend(device)
        if backend == "cuda":
            self.log("XTTS: instaluji PyTorch 2.8 / CUDA 12.6…")
            torch_index = "https://download.pytorch.org/whl/cu126"
        else:
            self.log("XTTS: instaluji CPU PyTorch 2.8 (doporučený stabilní režim)…")
            torch_index = "https://download.pytorch.org/whl/cpu"
        self._run_stream([
            str(self.python), "-m", "pip", "install",
            "--index-url", torch_index,
            "torch==2.8.0", "torchaudio==2.8.0",
        ])

        self.log(f"XTTS: instaluji coqui-tts {COQUI_TTS_VERSION}…")
        self._run_stream([
            str(self.python), "-m", "pip", "install",
            f"coqui-tts=={COQUI_TTS_VERSION}",
        ])

        self.log(f"XTTS: stahuji model XTTS-v2 (přibližně {MODEL_DOWNLOAD_GB:.1f} GB)…")
        env = os.environ.copy()
        env["TTS_HOME"] = str(self.home / "tts")
        env["HF_HOME"] = str(self.home / "huggingface")
        env["COQUI_TOS_AGREED"] = "1"
        self._run_stream([
            str(self.python),
            str(worker_script_path()),
            "--mode", "download",
            "--home", str(self.home),
            "--device", backend,
        ], env=env)

        status = self.status()
        if not status.model_ready:
            raise TTSProviderError("XTTS instalace doběhla, ale model není označen jako připraven.", kind="configuration")
        self.log("XTTS-v2: instalace a stažení modelu dokončeny.")
        return status


class XttsSession:
    provider_id = "xtts"
    model_id = (
        f"xtts-v2-{XTTS_MODEL_VERSION}+coqui-tts-{COQUI_TTS_VERSION}"
        f"+dubber-inference-r{XTTS_INFERENCE_REV}"
    )

    def __init__(
        self,
        *,
        home: str | Path,
        device: str,
        profiles: dict[str, XttsVoiceProfile],
        default_profile: str,
        log: LogFn | None = None,
        cancel: CancelFn | None = None,
    ) -> None:
        self.home = Path(home)
        self.requested_device = device
        self.profiles = profiles
        self.default_profile = default_profile
        self.log = log or (lambda _: None)
        self.cancel = cancel or (lambda: False)
        self.device = ""
        self.proc: subprocess.Popen[str] | None = None
        self._queue: queue.Queue[dict] = queue.Queue()
        self._stderr_queue: queue.Queue[str] = queue.Queue()

    def __enter__(self) -> "XttsSession":
        manager = XttsManager(self.home)
        status = manager.status()
        if not status.model_ready:
            raise TTSProviderError(
                "Lokální XTTS-v2 není připraven. Použijte v nastavení tlačítko Instalovat / stáhnout model.",
                kind="configuration",
            )

        python = xtts_python(self.home)
        worker = worker_script_path()
        env = os.environ.copy()
        env["TTS_HOME"] = str(self.home / "tts")
        env["HF_HOME"] = str(self.home / "huggingface")
        env["COQUI_TOS_AGREED"] = "1"
        env["PYTHONUTF8"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        env["HF_HUB_OFFLINE"] = "1"
        env["TRANSFORMERS_OFFLINE"] = "1"

        self.log(f"XTTS: spouštím lokální worker ({self.requested_device})…")
        self.proc = subprocess.Popen(
            [
                str(python), str(worker),
                "--mode", "serve",
                "--home", str(self.home),
                "--device", self.requested_device,
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            env=env,
        )
        threading.Thread(target=self._read_stdout, daemon=True).start()
        threading.Thread(target=self._read_stderr, daemon=True).start()
        ready = self._wait_message(lambda x: x.get("type") in {"ready", "error"}, timeout=300)
        if ready.get("type") == "error":
            raise TTSProviderError(str(ready.get("message") or "XTTS worker se nespustil."), kind="configuration")
        self.device = str(ready.get("device") or self.requested_device)
        self.log(
            f"XTTS: model načten jednou pro celou dávku | zařízení: {self.device} | "
            f"coqui-tts: {ready.get('coqui_tts', '?')}"
        )
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self.proc is None:
            return
        try:
            if self.proc.poll() is None and self.proc.stdin:
                self.proc.stdin.write(json.dumps({"op": "shutdown", "request_id": "shutdown"}) + "\n")
                self.proc.stdin.flush()
                self.proc.wait(timeout=3)
        except Exception:
            try:
                self.proc.terminate()
            except Exception:
                pass
        self.proc = None

    def _read_stdout(self) -> None:
        assert self.proc is not None and self.proc.stdout is not None
        for line in self.proc.stdout:
            line = line.strip()
            if not line:
                continue
            try:
                self._queue.put(json.loads(line))
            except json.JSONDecodeError:
                self._stderr_queue.put("XTTS worker stdout: " + line)

    def _read_stderr(self) -> None:
        assert self.proc is not None and self.proc.stderr is not None
        for line in self.proc.stderr:
            line = line.rstrip()
            if line:
                self._stderr_queue.put(line)

    def _flush_worker_log(self) -> None:
        while True:
            try:
                line = self._stderr_queue.get_nowait()
            except queue.Empty:
                break
            if "warning" in line.lower() or "error" in line.lower():
                self.log("XTTS: " + line)

    def _wait_message(self, predicate, *, timeout: float) -> dict:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            self._flush_worker_log()
            if self.cancel():
                self._terminate_cancelled()
            if self.proc is not None and self.proc.poll() is not None and self._queue.empty():
                raise TTSProviderError(
                    f"XTTS worker neočekávaně skončil (code {self.proc.returncode}).",
                    kind="runtime",
                )
            try:
                item = self._queue.get(timeout=0.2)
            except queue.Empty:
                continue
            if item.get("type") == "status":
                self.log("XTTS: " + str(item.get("message") or item.get("stage") or "pracuje…"))
                continue
            if predicate(item):
                return item
        raise TTSProviderError("XTTS worker překročil časový limit.", kind="runtime", retryable=True)

    def _terminate_cancelled(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            try:
                self.proc.terminate()
            except Exception:
                pass
        raise GenerationCancelled()

    def _profile(self, requested: str) -> XttsVoiceProfile:
        name = requested or self.default_profile
        profile = self.profiles.get(name)
        if profile is None:
            raise TTSProviderError(
                f"XTTS hlasový profil '{name}' nebyl nalezen.",
                kind="configuration",
            )
        if profile.builtin_speaker:
            if profile.builtin_speaker not in BUILTIN_XTTS_SPEAKERS:
                raise TTSProviderError("Neznámý vestavěný hlas XTTS.", kind="configuration")
            return profile
        if not Path(profile.reference_wav).exists():
            raise TTSProviderError(
                f"Referenční WAV profilu '{name}' neexistuje: {profile.reference_wav}",
                kind="configuration",
            )
        return profile

    def profile_identity(self, requested: str) -> dict:
        return self._profile(requested).cache_identity()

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
        seed_variant: int = 0,
    ) -> TTSTake:
        if self.proc is None or self.proc.stdin is None:
            raise TTSProviderError("XTTS session není spuštěna.", kind="configuration")
        if self.cancel():
            self._terminate_cancelled()

        profile = self._profile(voice_profile)
        profile_hash = profile.reference_hash()
        request_id = uuid.uuid4().hex
        combined_speed = max(0.5, min(2.0, float(profile.speed) * float(speed)))
        seed_material = (f"{profile.name}|{profile_hash}|{text}" + (f"|variant:{int(seed_variant)}" if seed_variant else "")).encode("utf-8")
        seed = int.from_bytes(__import__("hashlib").sha256(seed_material).digest()[:4], "big") & 0x7FFFFFFF
        payload = {
            "op": "synthesize",
            "request_id": request_id,
            "text": text,
            "output": str(output_wav),
            "reference_wav": profile.reference_wav,
            "builtin_speaker": profile.builtin_speaker,
            "profile_key": f"{profile.name}:{profile_hash}",
            "seed": seed,
            "speed": combined_speed,
            "temperature": profile.temperature,
            "length_penalty": profile.length_penalty,
            "repetition_penalty": profile.repetition_penalty,
            "top_p": profile.top_p,
            "top_k": profile.top_k,
        }
        self.proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
        self.proc.stdin.flush()

        result = self._wait_message(
            lambda x: x.get("request_id") == request_id and x.get("type") in {"result", "error"},
            timeout=600,
        )
        if result.get("type") == "error":
            trace = str(result.get("traceback") or "").strip()
            if trace:
                self.log("XTTS traceback:\n" + trace)
            raise TTSProviderError(
                str(result.get("message") or "XTTS generování selhalo."),
                kind="runtime",
                retryable=True,
            )

        return TTSTake(
            transcript="",
            text_match=True,
            refusal=False,
            provider_id=self.provider_id,
            model_id=self.model_id,
            device=str(result.get("device") or self.device),
            generation_seconds=float(result.get("generation_seconds") or 0.0),
            cache_hit=False,
        )
