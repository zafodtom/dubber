from __future__ import annotations

import wave
from pathlib import Path

import pytest

from dubber.models import DubbingSegment
from dubber.pipeline import DubberPipeline
from dubber.tts_cache import TTSCache
from dubber.tts_provider import GenerationCancelled, TTSTake, TTSProviderError
from dubber.xtts import XttsManager, XttsProfileStore, XttsVoiceProfile, prepare_reference_wav


def _write_wav(path: Path, seconds: float = 0.8) -> None:
    rate = 24000
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"\x00\x00" * int(rate * seconds))


def _patch_media(monkeypatch) -> None:
    import dubber.pipeline as pipeline_module

    monkeypatch.setattr(
        pipeline_module,
        "trim_edge_silence",
        lambda src, dst: Path(dst).write_bytes(Path(src).read_bytes()),
    )
    monkeypatch.setattr(
        pipeline_module,
        "soften_xtts_tail",
        lambda src, dst: Path(dst).write_bytes(Path(src).read_bytes()),
    )
    monkeypatch.setattr(
        pipeline_module,
        "polish_xtts_audio",
        lambda src, dst: Path(dst).write_bytes(Path(src).read_bytes()),
    )
    monkeypatch.setattr(
        pipeline_module,
        "transfer_source_pause_rhythm",
        lambda source, start, end, dub, output, log=None: (
            Path(output).write_bytes(Path(dub).read_bytes()),
            {
                "before": 1.4,
                "after": 1.4,
                "source_pause": 0.0,
                "added_pause": 0.0,
            },
        )[1],
    )
    monkeypatch.setattr(
        pipeline_module,
        "build_dub_track",
        lambda segments, output, log=None, **kwargs: _write_wav(Path(output), 1.0),
    )
    monkeypatch.setattr(
        pipeline_module,
        "match_dub_loudness_to_original",
        lambda video, dub, segments, output, offset_lu=0.0, log=None: (
            Path(output).write_bytes(Path(dub).read_bytes()),
            {
                "original_dialogue_lufs": -24.0,
                "dub_dialogue_lufs_before": -18.0,
                "target_lufs": -24.0,
                "gain_db": -6.0,
            },
        )[1],
    )
    monkeypatch.setattr(
        pipeline_module,
        "build_mixed_track",
        lambda video, dub, segments, output, log=None: _write_wav(Path(output), 1.0),
    )
    monkeypatch.setattr(
        pipeline_module,
        "mux_video_mixed",
        lambda video, mixed, output, log=None: Path(output).write_bytes(b"mp4"),
    )
    monkeypatch.setattr(
        pipeline_module,
        "mux_video_three_audio",
        lambda video, dub, mixed, output, log=None: Path(output).write_bytes(b"mp4"),
    )
    monkeypatch.setattr(
        pipeline_module,
        "mux_video_dual_audio",
        lambda video, dub, output, log=None: Path(output).write_bytes(b"mp4"),
    )
    # Pipeline timing tests use a placeholder source.mp4; provide a stable duration
    # instead of invoking FFmpeg against a file that intentionally does not exist.
    monkeypatch.setattr(pipeline_module, "source_video_duration", lambda video: 10.0)


class _FakeXtts:
    provider_id = "xtts"
    model_id = "xtts-v2-2.0.3+coqui-tts-0.28.0+dubber-inference-r4"
    device = "cpu"

    def __init__(self, counter: dict[str, int] | None = None):
        self.counter = counter if counter is not None else {"calls": 0}

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return None

    def profile_identity(self, requested: str):
        return {
            "name": requested or "Female 1",
            "reference_sha256": "reference-hash",
            "speed": 1.0,
            "temperature": 0.65,
            "length_penalty": 1.0,
            "repetition_penalty": 4.0,
            "top_p": 0.80,
            "top_k": 40,
        }

    def synthesize(self, text, output_wav, **kwargs):
        self.counter["calls"] += 1
        _write_wav(Path(output_wav), 1.90)
        return TTSTake(
            text_match=True,
            refusal=False,
            provider_id="xtts",
            model_id=self.model_id,
            device="cpu",
            generation_seconds=1.25,
        )


def _segment(text: str = "Přesný český text.") -> DubbingSegment:
    return DubbingSegment(
        id="000",
        start=0.0,
        end=2.0,
        source_text="source",
        czech_text=text,
        locked_text=True,
        voice_profile="Female 1",
    )


def test_xtts_cache_reuses_same_dialog_and_invalidates_changed_text(tmp_path, monkeypatch) -> None:
    _patch_media(monkeypatch)
    counter = {"calls": 0}
    fake_xtts = _FakeXtts(counter)

    pipe = DubberPipeline(
        api_key="sk-test",
        text_model="gpt-5.6-luna",
        xtts_default_profile="Female 1",
        cache_enabled=True,
    )
    pipe.cache = TTSCache(tmp_path / "cache")
    monkeypatch.setattr(pipe, "_xtts_session", lambda: fake_xtts)

    first = _segment("Stejný text.")
    pipe.render(
        video=str(tmp_path / "source.mp4"),
        segments=[first],
        voice_instruction="Natural.",
        output_dir=str(tmp_path / "out1"),
        generate_cz_only=False,
    )
    assert counter["calls"] == 1
    assert first.cache_hit is False

    second = _segment("Stejný text.")
    pipe.render(
        video=str(tmp_path / "source.mp4"),
        segments=[second],
        voice_instruction="Natural.",
        output_dir=str(tmp_path / "out2"),
        generate_cz_only=False,
    )
    assert counter["calls"] == 1
    assert second.cache_hit is True

    changed = _segment("Změněný text.")
    pipe.render(
        video=str(tmp_path / "source.mp4"),
        segments=[changed],
        voice_instruction="Natural.",
        output_dir=str(tmp_path / "out3"),
        generate_cz_only=False,
    )
    assert counter["calls"] == 2
    assert changed.cache_hit is False


def test_force_regeneration_bypasses_cache(tmp_path, monkeypatch) -> None:
    _patch_media(monkeypatch)
    counter = {"calls": 0}
    fake_xtts = _FakeXtts(counter)

    pipe = DubberPipeline(
        api_key="sk-test",
        text_model="gpt-5.6-luna",
        xtts_default_profile="Female 1",
        cache_enabled=True,
    )
    pipe.cache = TTSCache(tmp_path / "cache")
    monkeypatch.setattr(pipe, "_xtts_session", lambda: fake_xtts)

    pipe.render(
        video=str(tmp_path / "source.mp4"),
        segments=[_segment()],
        voice_instruction="Natural.",
        output_dir=str(tmp_path / "first"),
        generate_cz_only=False,
    )
    assert counter["calls"] == 1

    pipe.force_segment_ids = {"000"}
    pipe.render(
        video=str(tmp_path / "source.mp4"),
        segments=[_segment()],
        voice_instruction="Natural.",
        output_dir=str(tmp_path / "second"),
        generate_cz_only=False,
    )
    assert counter["calls"] == 2


def test_local_model_failure_marks_segment(tmp_path, monkeypatch) -> None:
    _patch_media(monkeypatch)

    class BrokenXtts(_FakeXtts):
        def synthesize(self, text, output_wav, **kwargs):
            raise TTSProviderError("Model se nepodařilo načíst.", kind="configuration")

    pipe = DubberPipeline(
        api_key="sk-test",
        text_model="gpt-5.6-luna",
        xtts_default_profile="Female 1",
        cache_enabled=False,
    )
    monkeypatch.setattr(pipe, "_xtts_session", lambda: BrokenXtts())
    seg = _segment()

    with pytest.raises(TTSProviderError):
        pipe.render(
            video=str(tmp_path / "source.mp4"),
            segments=[seg],
            voice_instruction="Natural.",
            output_dir=str(tmp_path),
            generate_cz_only=False,
        )

    assert "Model se nepodařilo načíst" in seg.generation_error


def test_batch_cancel_preserves_completed_cache(tmp_path, monkeypatch) -> None:
    _patch_media(monkeypatch)
    counter = {"calls": 0}
    cancel_state = {"cancel": False}

    class CancelAfterFirst(_FakeXtts):
        def synthesize(self, text, output_wav, **kwargs):
            result = super().synthesize(text, output_wav, **kwargs)
            cancel_state["cancel"] = True
            return result

    fake = CancelAfterFirst(counter)
    pipe = DubberPipeline(
        api_key="sk-test",
        text_model="gpt-5.6-luna",
        xtts_default_profile="Female 1",
        cache_enabled=True,
        cancel=lambda: cancel_state["cancel"],
    )
    pipe.cache = TTSCache(tmp_path / "cache")
    monkeypatch.setattr(pipe, "_xtts_session", lambda: fake)

    segments = [
        _segment("První replika."),
        DubbingSegment(
            id="001",
            start=2.1,
            end=4.0,
            source_text="source",
            czech_text="Druhá replika.",
            locked_text=True,
            voice_profile="Female 1",
        ),
    ]

    with pytest.raises(GenerationCancelled):
        pipe.render(
            video=str(tmp_path / "source.mp4"),
            segments=segments,
            voice_instruction="Natural.",
            output_dir=str(tmp_path),
            generate_cz_only=False,
        )

    assert counter["calls"] == 1
    assert segments[0].cache_key
    assert segments[1].cache_key == ""


def test_voice_profiles_keep_separate_reference_hashes(tmp_path) -> None:
    a = tmp_path / "female.wav"
    b = tmp_path / "male.wav"
    _write_wav(a, 0.2)
    _write_wav(b, 0.3)

    store = XttsProfileStore(tmp_path / "profiles.json")
    store.upsert(XttsVoiceProfile(name="Female 1", reference_wav=str(a)))
    store.upsert(XttsVoiceProfile(name="Male 1", reference_wav=str(b)))

    profiles = store.load()
    assert set(profiles) == {"Female 1", "Male 1"}
    assert profiles["Female 1"].reference_hash() != profiles["Male 1"].reference_hash()



def test_reference_wav_is_normalized_and_too_short_reference_is_rejected(tmp_path: Path) -> None:
    short = tmp_path / "short.wav"
    good = tmp_path / "good.wav"
    normalized = tmp_path / "normalized.wav"
    _write_wav(short, 1.0)
    _write_wav(good, 3.2)

    with pytest.raises(TTSProviderError):
        prepare_reference_wav(short, tmp_path / "short_normalized.wav")

    duration = prepare_reference_wav(good, normalized)
    assert 3.0 < duration < 3.4
    with wave.open(str(normalized), "rb") as w:
        assert w.getnchannels() == 1
        assert w.getframerate() == 24000
        assert w.getsampwidth() == 2


def test_python_bootstrap_accepts_supported_python_313(monkeypatch, tmp_path: Path) -> None:
    manager = XttsManager(tmp_path / "xtts")
    monkeypatch.setattr("dubber.xtts.sys.frozen", True, raising=False)
    monkeypatch.setattr("dubber.xtts.shutil.which", lambda name: "py.exe" if name == "py" else None)
    monkeypatch.setattr(
        manager,
        "_probe_compatible_python",
        lambda cmd: (3, 13, 64) if "-3.13" in cmd else None,
    )
    command = manager._bootstrap_python()
    assert command == ["py.exe", "-3.13"]


def test_python_probe_rejects_unsupported_or_32bit(monkeypatch, tmp_path: Path) -> None:
    manager = XttsManager(tmp_path / "xtts")

    class Result:
        returncode = 0
        stdout = "3.15 64"

    monkeypatch.setattr("dubber.xtts.subprocess.run", lambda *args, **kwargs: Result())
    assert manager._probe_compatible_python(["python.exe"]) is None

    Result.stdout = "3.13 32"
    assert manager._probe_compatible_python(["python.exe"]) is None

    Result.stdout = "3.13 64"
    assert manager._probe_compatible_python(["python.exe"]) == (3, 13, 64)


def test_xtts_auto_prefers_cpu_for_4gb_gpu(monkeypatch, tmp_path: Path) -> None:
    manager = XttsManager(tmp_path / "xtts")
    monkeypatch.setattr(manager, "_detect_nvidia_vram_gb", lambda: 4.0)
    assert manager._select_install_backend("auto") == "cpu"


def test_xtts_auto_can_select_cuda_for_supported_vram(monkeypatch, tmp_path: Path) -> None:
    manager = XttsManager(tmp_path / "xtts")
    monkeypatch.setattr(manager, "_detect_nvidia_vram_gb", lambda: 8.0)
    assert manager._select_install_backend("auto") == "cuda"


def test_explicit_cuda_rejects_4gb_gpu(monkeypatch, tmp_path: Path) -> None:
    manager = XttsManager(tmp_path / "xtts")
    monkeypatch.setattr(manager, "_detect_nvidia_vram_gb", lambda: 4.0)
    with pytest.raises(TTSProviderError):
        manager._select_install_backend("cuda")



def test_legacy_voice_profile_is_migrated_to_stable_czech_defaults(tmp_path: Path) -> None:
    import json

    profile_path = tmp_path / "profiles.json"
    profile_path.write_text(
        json.dumps(
            {
                "profiles": [
                    {
                        "name": "Sophia",
                        "reference_wav": "Sophia.wav",
                        "speed": 1.0,
                        "temperature": 0.85,
                        "top_p": 0.85,
                        "top_k": 50,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    profile = XttsProfileStore(profile_path).load()["Sophia"]
    assert profile.temperature == 0.65
    assert profile.repetition_penalty == 4.0
    assert profile.length_penalty == 1.0
    assert profile.top_p == 0.80
    assert profile.top_k == 40



def test_locked_subtitle_window_is_exact_target_without_borrowing_gap() -> None:
    segments = [
        DubbingSegment(
            id="000",
            start=1.0,
            end=3.0,
            source_text="",
            czech_text="První.",
            locked_text=True,
        ),
        DubbingSegment(
            id="001",
            start=5.0,
            end=7.0,
            source_text="",
            czech_text="Druhá.",
            locked_text=True,
        ),
    ]
    assert DubberPipeline._available_seconds(segments, 0) == pytest.approx(2.0)
    assert DubberPipeline._available_seconds(segments, 1) == pytest.approx(2.0)


def test_short_xtts_take_gets_only_gentle_slowdown(tmp_path, monkeypatch) -> None:
    _patch_media(monkeypatch)
    calls = {"count": 0}

    class ShortXtts(_FakeXtts):
        def synthesize(self, text, output_wav, **kwargs):
            calls["count"] += 1
            _write_wav(Path(output_wav), 1.40)
            return TTSTake(
                text_match=True,
                refusal=False,
                provider_id="xtts",
                model_id=self.model_id,
                device="cpu",
                generation_seconds=0.2,
            )

    pipe = DubberPipeline(
        api_key="sk-test",
        text_model="gpt-5.6-luna",
        xtts_default_profile="Female 1",
        match_srt_duration=True,
        cache_enabled=False,
    )
    monkeypatch.setattr(pipe, "_xtts_session", lambda: ShortXtts())

    seg = _segment("Krátká replika.")
    pipe.render(
        video=str(tmp_path / "source.mp4"),
        segments=[seg],
        voice_instruction="Natural.",
        output_dir=str(tmp_path),
        generate_cz_only=False,
    )

    assert calls["count"] == 1
    # Mild slowdown is allowed, but not stretching to the full 2 s window.
    assert 1.40 < seg.audio_duration < 1.80
    assert seg.speed < 1.08
    assert seg.timing_warning
    assert "lexikálně kratší" in seg.timing_warning



def test_timing_adaptation_regenerates_only_badly_short_segment(tmp_path, monkeypatch) -> None:
    _patch_media(monkeypatch)
    calls: list[str] = []

    class AdaptiveXtts(_FakeXtts):
        def synthesize(self, text, output_wav, **kwargs):
            calls.append(text)
            seconds = 1.0 if text == "Krátká replika." else 1.82
            _write_wav(Path(output_wav), seconds)
            return TTSTake(
                text_match=True,
                refusal=False,
                provider_id="xtts",
                model_id=self.model_id,
                device="cpu",
                generation_seconds=0.1,
            )

    pipe = DubberPipeline(
        api_key="sk-test",
        text_model="gpt-5.6-luna",
        xtts_default_profile="Female 1",
        adapt_czech_timing=True,
        cache_enabled=False,
    )
    monkeypatch.setattr(pipe, "_xtts_session", lambda: AdaptiveXtts())
    monkeypatch.setattr(
        pipe.ai,
        "retime_czech_segment",
        lambda seg, actual_seconds, target_seconds: (
            "Krátká replika, která je přirozeně rozvedená pro delší řečové okno."
        ),
    )

    seg = _segment("Krátká replika.")
    seg.draft_czech = "Krátká replika."
    pipe.render(
        video=str(tmp_path / "source.mp4"),
        segments=[seg],
        voice_instruction="",
        output_dir=str(tmp_path),
        generate_cz_only=False,
        generate_mixed=False,
    )

    assert len(calls) == 2
    assert calls[0] == "Krátká replika."
    assert calls[1] != calls[0]
    assert seg.czech_text == calls[1]
    assert 1.75 <= seg.audio_duration <= 1.90
    exported_srt = (tmp_path / "source_CZ_Female_1_CZ_dubbing.srt").read_text(encoding="utf-8-sig")
    assert seg.czech_text in exported_srt


def test_timing_adaptation_does_not_touch_take_already_near_target(tmp_path, monkeypatch) -> None:
    _patch_media(monkeypatch)
    fake = _FakeXtts()

    pipe = DubberPipeline(
        api_key="sk-test",
        text_model="gpt-5.6-luna",
        xtts_default_profile="Female 1",
        adapt_czech_timing=True,
        cache_enabled=False,
    )
    monkeypatch.setattr(pipe, "_xtts_session", lambda: fake)
    monkeypatch.setattr(
        pipe.ai,
        "retime_czech_segment",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("adaptace se neměla volat")),
    )

    seg = _segment("Už dobře dlouhá replika.")
    pipe.render(
        video=str(tmp_path / "source.mp4"),
        segments=[seg],
        voice_instruction="",
        output_dir=str(tmp_path),
        generate_cz_only=False,
        generate_mixed=False,
    )

    assert seg.czech_text == "Už dobře dlouhá replika."



def test_timing_adaptation_keeps_original_candidate_when_rewrites_are_worse(tmp_path, monkeypatch) -> None:
    _patch_media(monkeypatch)
    calls: list[str] = []
    adapted_texts = iter([
        "První horší rozvedení krátké repliky.",
        "Druhé horší rozvedení krátké repliky.",
    ])

    class WorseAdaptiveXtts(_FakeXtts):
        def synthesize(self, text, output_wav, **kwargs):
            calls.append(text)
            durations = {
                "Krátká replika.": 1.00,
                "První horší rozvedení krátké repliky.": 0.70,
                "Druhé horší rozvedení krátké repliky.": 0.80,
            }
            _write_wav(Path(output_wav), durations[text])
            return TTSTake(
                text_match=True,
                refusal=False,
                provider_id="xtts",
                model_id=self.model_id,
                device="cpu",
                generation_seconds=0.1,
            )

    pipe = DubberPipeline(
        api_key="sk-test",
        text_model="gpt-5.6-luna",
        xtts_default_profile="Female 1",
        adapt_czech_timing=True,
        cache_enabled=False,
    )
    monkeypatch.setattr(pipe, "_xtts_session", lambda: WorseAdaptiveXtts())
    monkeypatch.setattr(
        pipe.ai,
        "retime_czech_segment",
        lambda *args, **kwargs: next(adapted_texts),
    )

    seg = _segment("Krátká replika.")
    seg.draft_czech = "Krátká replika."
    pipe.render(
        video=str(tmp_path / "source.mp4"),
        segments=[seg],
        voice_instruction="",
        output_dir=str(tmp_path),
        generate_cz_only=False,
        generate_mixed=False,
    )

    assert len(calls) == 3
    assert seg.czech_text == "Krátká replika."
    # Original wording still wins; its audio may be slowed gently.
    assert 1.05 < seg.audio_duration < 1.30
    assert seg.speed < 1.08


def test_timing_adaptation_does_not_rewrite_overlong_take(tmp_path, monkeypatch) -> None:
    _patch_media(monkeypatch)
    calls = {"count": 0}

    class LongXtts(_FakeXtts):
        def synthesize(self, text, output_wav, **kwargs):
            calls["count"] += 1
            _write_wav(Path(output_wav), 2.80)
            return TTSTake(
                text_match=True,
                refusal=False,
                provider_id="xtts",
                model_id=self.model_id,
                device="cpu",
                generation_seconds=0.1,
            )

    pipe = DubberPipeline(
        api_key="sk-test",
        text_model="gpt-5.6-luna",
        xtts_default_profile="Female 1",
        adapt_czech_timing=True,
        max_tempo_factor=1.25,
        cache_enabled=False,
    )
    monkeypatch.setattr(pipe, "_xtts_session", lambda: LongXtts())
    monkeypatch.setattr(
        pipe.ai,
        "retime_czech_segment",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("dlouhá replika se nemá textově adaptovat")),
    )

    seg = _segment("Dlouhá replika.")
    pipe.render(
        video=str(tmp_path / "source.mp4"),
        segments=[seg],
        voice_instruction="",
        output_dir=str(tmp_path),
        generate_cz_only=False,
        generate_mixed=False,
    )

    assert calls["count"] >= 1
    assert seg.czech_text == "Dlouhá replika."
    # The final atempo is capped at 1.25x: 2.80 / 1.25 ≈ 2.24 s.\n    # Preserving intelligibility deliberately permits an overrun here.\n    assert 2.20 <= seg.audio_duration <= 2.26\n    assert "omezeno na 1.250×" in seg.timing_warning





def test_natural_voice_mode_preserves_take_without_pause_or_tempo_edits(tmp_path, monkeypatch) -> None:
    _patch_media(monkeypatch)
    import dubber.pipeline as pipeline_module

    def forbidden(*args, **kwargs):
        raise AssertionError("Referenční XTTS režim nesmí měnit tempo ani pauzy.")

    monkeypatch.setattr(pipeline_module, "change_tempo", forbidden)
    monkeypatch.setattr(pipeline_module, "transfer_source_pause_rhythm", forbidden)
    monkeypatch.setattr(pipeline_module, "polish_xtts_audio", forbidden)

    class LongXtts(_FakeXtts):
        def synthesize(self, text, output_wav, **kwargs):
            self.counter["calls"] += 1
            assert kwargs["speed"] == 1.0
            _write_wav(Path(output_wav), 2.80)
            return TTSTake(
                text_match=True,
                refusal=False,
                provider_id="xtts",
                model_id=self.model_id,
                device="cpu",
                generation_seconds=0.1,
            )

    calls = {"calls": 0}
    pipe = DubberPipeline(
        api_key="",
        text_model="gpt-5.6-luna",
        xtts_default_profile="Female 1",
        natural_voice_mode=True,
        match_srt_duration=True,
        xtts_compact_pauses=True,
        cache_enabled=False,
    )
    monkeypatch.setattr(pipe, "_xtts_session", lambda: LongXtts(calls))
    seg = _segment("Dlouhá přirozená replika.")
    pipe.render(
        video=str(tmp_path / "source.mp4"),
        segments=[seg],
        voice_instruction="",
        output_dir=str(tmp_path),
        generate_cz_only=False,
        generate_mixed=False,
    )
    # 2.80/2.00 > 1.30: retry with a different seed, but no tempo changes.\n    assert calls["calls"] == 2\n    assert 2.78 <= seg.audio_duration <= 2.82
    assert "Přirozený hlas přesahuje" in seg.timing_warning




def test_natural_voice_retries_overlong_take_at_unchanged_speed(tmp_path, monkeypatch) -> None:
    _patch_media(monkeypatch)

    class VariableXtts(_FakeXtts):
        def __init__(self):
            super().__init__()
            self.speeds = []

        def synthesize(self, text, output_wav, **kwargs):
            self.counter["calls"] += 1
            self.speeds.append(kwargs["speed"])
            _write_wav(Path(output_wav), 5.0 if self.counter["calls"] == 1 else 2.0)
            return TTSTake(
                text_match=True,
                refusal=False,
                provider_id="xtts",
                model_id=self.model_id,
                device="cpu",
                generation_seconds=0.1,
            )

    fake = VariableXtts()
    pipe = DubberPipeline(
        api_key="",
        text_model="gpt-5.6-luna",
        xtts_default_profile="Female 1",
        natural_voice_mode=True,
        cache_enabled=False,
    )
    monkeypatch.setattr(pipe, "_xtts_session", lambda: fake)
    seg = _segment("Mmm. Ano.")
    pipe.render(
        video=str(tmp_path / "source.mp4"),
        segments=[seg],
        voice_instruction="",
        output_dir=str(tmp_path),
        generate_cz_only=False,
        generate_mixed=False,
    )
    assert fake.counter["calls"] == 2
    assert fake.speeds == [1.0, 1.0]
    assert 1.98 <= seg.audio_duration <= 2.02


def test_video_only_mode_leaves_no_sidecar_files(tmp_path, monkeypatch) -> None:
    _patch_media(monkeypatch)
    pipe = DubberPipeline(
        api_key="",
        text_model="gpt-5.6-luna",
        xtts_default_profile="Female 1",
        cache_enabled=False,
    )
    monkeypatch.setattr(pipe, "_xtts_session", lambda: _FakeXtts())

    result = pipe.render(
        video=str(tmp_path / "source.mp4"),
        segments=[_segment("Český dabing.")],
        voice_instruction="",
        output_dir=str(tmp_path),
        generate_cz_only=False,
        save_support_files=False,
    )

    assert set(result) == {"video", "loudness"}
    assert Path(result["video"]).is_file()
    assert list(tmp_path.iterdir()) == [Path(result["video"])]


def test_support_files_include_only_czech_srt(tmp_path, monkeypatch) -> None:
    _patch_media(monkeypatch)
    pipe = DubberPipeline(
        api_key="",
        text_model="gpt-5.6-luna",
        xtts_default_profile="Female 1",
        cache_enabled=False,
    )
    monkeypatch.setattr(pipe, "_xtts_session", lambda: _FakeXtts())
    result = pipe.render(
        video=str(tmp_path / "source.mp4"),
        segments=[_segment("České titulky.")],
        voice_instruction="",
        output_dir=str(tmp_path),
        generate_cz_only=False,
        save_support_files=True,
    )

    subtitles = Path(result["subtitles"])
    assert subtitles.is_file()
    assert "České titulky." in subtitles.read_text(encoding="utf-8-sig")
    assert not any(path.name.endswith("_EN_dubbing.srt") for path in tmp_path.iterdir())



def test_render_logs_read_only_timing_diagnostics(tmp_path, monkeypatch) -> None:
    _patch_media(monkeypatch)
    messages: list[str] = []
    pipe = DubberPipeline(
        api_key="",
        text_model="gpt-5.6-luna",
        xtts_default_profile="Female 1",
        cache_enabled=False,
        log=messages.append,
    )
    monkeypatch.setattr(pipe, "_xtts_session", lambda: _FakeXtts())
    pipe.render(
        video=str(tmp_path / "source.mp4"),
        segments=[_segment()],
        voice_instruction="",
        output_dir=str(tmp_path),
        generate_cz_only=False,
        save_support_files=False,
    )
    diag = [line for line in messages if "DIAG 1/1" in line]
    assert len(diag) == 1
    assert "SRT=" in diag[0]
    assert "XTTS raw=" in diag[0]
    assert "vybraný take=" in diag[0]
    assert "pauzy odebráno=" in diag[0]
    assert "přidáno=" in diag[0]
    assert "atempo=" in diag[0]
    assert "nástup řeči=" in diag[0]


def test_render_uses_source_video_duration_as_timing_end_cap(tmp_path, monkeypatch) -> None:
    _patch_media(monkeypatch)
    import dubber.pipeline as pipeline_module

    captured = {}
    original_plan = pipeline_module.plan_dub_timing

    def capture_plan(starts, durations, *, end_cap=None, max_tempo=1.08):
        captured["end_cap"] = end_cap
        captured["max_tempo"] = max_tempo
        return original_plan(starts, durations, end_cap=end_cap, max_tempo=max_tempo)

    monkeypatch.setattr(pipeline_module, "source_video_duration", lambda video: 12.5)
    monkeypatch.setattr(pipeline_module, "plan_dub_timing", capture_plan)

    pipe = DubberPipeline(
        api_key="",
        text_model="gpt-5.6-luna",
        xtts_default_profile="Female 1",
        cache_enabled=False,
    )
    monkeypatch.setattr(pipe, "_xtts_session", lambda: _FakeXtts())
    pipe.render(
        video=str(tmp_path / "source.mp4"),
        segments=[_segment("Český dabing.")],
        voice_instruction="",
        output_dir=str(tmp_path),
        generate_cz_only=False,
        save_support_files=False,
    )

    assert captured["end_cap"] == pytest.approx(12.5)
    assert captured["max_tempo"] == pytest.approx(1.08)
