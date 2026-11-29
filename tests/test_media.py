import math
import struct
import subprocess
import wave
from pathlib import Path

from dubber.media import (
    build_mixed_track,
    change_tempo,
    ffmpeg_exe,
    match_dub_loudness_to_original,
    natural_slowdown_factor,
    measure_integrated_lufs,
    relative_dialogue_gains,
    mux_video_dual_audio,
    mux_video_mixed,
    mux_video_three_audio,
    polish_xtts_audio,
    soften_xtts_tail,
    transfer_source_pause_rhythm,
    trim_edge_silence,
    wav_duration,
)
from dubber.models import DubbingSegment


def _write_tone(path: Path, seconds: float = 1.0, rate: int = 24000) -> None:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        frames = bytearray()
        for n in range(int(seconds * rate)):
            # 0.2 s silence on both sides, tone in the middle.
            t = n / rate
            amp = 0 if t < 0.2 or t > seconds - 0.2 else int(8000 * math.sin(2 * math.pi * 440 * t))
            frames.extend(struct.pack("<h", amp))
        w.writeframes(bytes(frames))


def _write_two_phrases_with_internal_pause(path: Path, rate: int = 24000) -> None:
    # 0.20 s edge silence + 0.65 s speech + 0.55 s internal silence +
    # 0.65 s speech + 0.20 s edge silence = 2.25 s total.
    spans = [
        (0.20, False),
        (0.65, True),
        (0.55, False),
        (0.65, True),
        (0.20, False),
    ]
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        frames = bytearray()
        sample_i = 0
        for seconds, tone in spans:
            for _ in range(int(seconds * rate)):
                if tone:
                    t = sample_i / rate
                    amp = int(8000 * math.sin(2 * math.pi * 440 * t))
                else:
                    amp = 0
                frames.extend(struct.pack("<h", amp))
                sample_i += 1
        w.writeframes(bytes(frames))


def test_trim_and_tempo(tmp_path: Path) -> None:
    src = tmp_path / "src.wav"
    trimmed = tmp_path / "trimmed.wav"
    fast = tmp_path / "fast.wav"
    _write_tone(src, 1.2)

    trim_edge_silence(src, trimmed)
    d1 = wav_duration(trimmed)
    assert 0.65 < d1 < 1.05

    change_tempo(trimmed, fast, 1.25)
    d2 = wav_duration(fast)
    assert d2 < d1
    assert abs(d2 - d1 / 1.25) < 0.12


def test_trim_preserves_internal_pause_and_second_phrase(tmp_path: Path) -> None:
    src = tmp_path / "two_phrases.wav"
    trimmed = tmp_path / "two_phrases_trimmed.wav"
    _write_two_phrases_with_internal_pause(src)

    trim_edge_silence(src, trimmed)
    duration = wav_duration(trimmed)

    # Only ~0.4 s of edge silence may disappear. The 0.55 s pause in the middle
    # and the complete second phrase must still exist, so the result stays ~1.85 s.
    assert 1.70 < duration < 2.05



def test_dual_audio_mux_has_original_and_czech_tracks(tmp_path: Path) -> None:
    video = tmp_path / "source.mp4"
    dub = tmp_path / "dub.wav"
    output = tmp_path / "dual.mp4"

    # Tiny source video with one original AAC audio stream.
    subprocess.run([
        ffmpeg_exe(), "-hide_banner", "-nostdin", "-y",
        "-f", "lavfi", "-i", "color=c=black:s=160x90:d=1.5",
        "-f", "lavfi", "-i", "sine=frequency=220:duration=1.5",
        "-shortest",
        "-c:v", "mpeg4",
        "-c:a", "aac",
        str(video),
    ], check=True, capture_output=True, timeout=30)

    _write_tone(dub, 1.0)
    mux_video_dual_audio(video, dub, output, timeout_seconds=30)

    probe = subprocess.run(
        [ffmpeg_exe(), "-hide_banner", "-nostdin", "-i", str(output)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=30,
    )
    info = (probe.stderr or "") + "\n" + (probe.stdout or "")
    assert info.count("Audio:") >= 2
    assert "Český dabing" in info



def test_xtts_pause_polish_shortens_long_gap_but_keeps_second_phrase(tmp_path: Path) -> None:
    src = tmp_path / "xtts_pause.wav"
    polished = tmp_path / "xtts_pause_polished.wav"
    _write_two_phrases_with_internal_pause(src)

    trim_edge_silence(src, src.with_name("edge.wav"))
    edge = src.with_name("edge.wav")
    before = wav_duration(edge)
    polish_xtts_audio(edge, polished)
    after = wav_duration(polished)

    # The 0.55 s artificial internal pause should be tightened, not removed
    # together with the speech after it.
    assert after < before - 0.08
    assert after > 1.20



def _source_video_with_audio(path: Path, seconds: float = 2.0) -> None:
    subprocess.run([
        ffmpeg_exe(), "-hide_banner", "-nostdin", "-y",
        "-f", "lavfi", "-i", f"color=c=black:s=160x90:d={seconds}",
        "-f", "lavfi", "-i", f"sine=frequency=220:duration={seconds}",
        "-shortest",
        "-c:v", "mpeg4",
        "-c:a", "aac",
        str(path),
    ], check=True, capture_output=True, timeout=30)


def test_dialogue_loudness_matching_reduces_overloud_czech_voice(tmp_path: Path) -> None:
    video = tmp_path / "source.mp4"
    raw_dub = tmp_path / "raw_dub.wav"
    matched = tmp_path / "matched.wav"
    _source_video_with_audio(video, 2.0)
    _write_tone(raw_dub, 2.0)

    segments = [
        DubbingSegment(
            id="000",
            start=0.20,
            end=1.80,
            source_text="source",
            czech_text="Český text",
            locked_text=True,
        )
    ]

    metrics = match_dub_loudness_to_original(
        video,
        raw_dub,
        segments,
        matched,
    )

    assert matched.exists()
    assert -6.01 <= metrics["gain_db"] <= 6.01
    assert metrics["dub_dialogue_lufs_before"] > metrics["original_dialogue_lufs"]
    assert measure_integrated_lufs(matched) < measure_integrated_lufs(raw_dub)


def test_combined_mix_and_video_are_created(tmp_path: Path) -> None:
    video = tmp_path / "source.mp4"
    dub = tmp_path / "dub.wav"
    mixed_wav = tmp_path / "mixed.wav"
    mixed_video = tmp_path / "mixed.mp4"
    _source_video_with_audio(video, 2.0)
    _write_tone(dub, 2.0)

    segments = [
        DubbingSegment(
            id="000",
            start=0.20,
            end=1.80,
            source_text="source",
            czech_text="Český text",
            locked_text=True,
        )
    ]
    build_mixed_track(video, dub, segments, mixed_wav)
    assert mixed_wav.exists()
    assert wav_duration(mixed_wav) > 1.8

    mux_video_mixed(video, mixed_wav, mixed_video, timeout_seconds=30)
    assert mixed_video.exists()

    probe = subprocess.run(
        [ffmpeg_exe(), "-hide_banner", "-nostdin", "-i", str(mixed_video)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=30,
    )
    info = (probe.stderr or "") + "\n" + (probe.stdout or "")
    assert "Český mix" in info



def test_xtts_tail_cleanup_preserves_duration(tmp_path: Path) -> None:
    src = tmp_path / "tail_src.wav"
    dst = tmp_path / "tail_soft.wav"
    _write_tone(src, 1.2)
    trim_edge_silence(src, src.with_name("tail_trimmed.wav"))
    trimmed = src.with_name("tail_trimmed.wav")

    before = wav_duration(trimmed)
    soften_xtts_tail(trimmed, dst)
    after = wav_duration(dst)

    assert abs(after - before) < 0.03
    assert dst.exists()



def _write_phrase_pair(path: Path, pause_seconds: float, rate: int = 24000) -> None:
    spans = [(0.50, True), (pause_seconds, False), (0.50, True)]
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        frames = bytearray()
        sample_i = 0
        for seconds, tone in spans:
            for _ in range(int(seconds * rate)):
                if tone:
                    t = sample_i / rate
                    amp = int(9000 * math.sin(2 * math.pi * 330 * t))
                else:
                    amp = 0
                frames.extend(struct.pack("<h", amp))
                sample_i += 1
        w.writeframes(bytes(frames))


def test_source_pause_rhythm_expands_only_phrase_level_czech_gaps(tmp_path: Path) -> None:
    source_wav = tmp_path / "source_dialogue.wav"
    dub = tmp_path / "dub.wav"
    video = tmp_path / "source.mp4"
    fitted = tmp_path / "fitted.wav"

    _write_phrase_pair(source_wav, 0.75)
    _write_phrase_pair(dub, 0.18)
    subprocess.run([
        ffmpeg_exe(), "-hide_banner", "-nostdin", "-y",
        "-f", "lavfi", "-i", "color=c=black:s=160x90:d=1.75",
        "-i", str(source_wav),
        "-shortest", "-c:v", "mpeg4", "-c:a", "aac",
        str(video),
    ], check=True, capture_output=True, timeout=30)

    before = wav_duration(dub)
    metrics = transfer_source_pause_rhythm(
        video, 0.0, 1.75, dub, fitted
    )
    after = wav_duration(fitted)

    assert 0.10 < metrics["added_pause"] <= 0.31
    assert 0.10 < after - before <= 0.31
    assert after <= 1.55



def test_source_pause_rhythm_does_not_expand_micro_gaps(tmp_path: Path) -> None:
    source_wav = tmp_path / "source_dialogue_micro.wav"
    dub = tmp_path / "dub_micro.wav"
    video = tmp_path / "source_micro.mp4"
    fitted = tmp_path / "fitted_micro.wav"

    _write_phrase_pair(source_wav, 0.75)
    _write_phrase_pair(dub, 0.08)
    subprocess.run([
        ffmpeg_exe(), "-hide_banner", "-nostdin", "-y",
        "-f", "lavfi", "-i", "color=c=black:s=160x90:d=1.75",
        "-i", str(source_wav),
        "-shortest", "-c:v", "mpeg4", "-c:a", "aac",
        str(video),
    ], check=True, capture_output=True, timeout=30)

    before = wav_duration(dub)
    metrics = transfer_source_pause_rhythm(
        video, 0.0, 1.75, dub, fitted
    )
    after = wav_duration(fitted)

    assert metrics["added_pause"] == 0.0
    assert abs(after - before) < 0.03



def test_pause_rhythm_preserves_original_pause_waveform_edges(tmp_path: Path) -> None:
    source_wav = tmp_path / "source_edges.wav"
    dub = tmp_path / "dub_edges.wav"
    video = tmp_path / "source_edges.mp4"
    fitted = tmp_path / "fitted_edges.wav"

    _write_phrase_pair(source_wav, 0.70)
    _write_phrase_pair(dub, 0.20)
    subprocess.run([
        ffmpeg_exe(), "-hide_banner", "-nostdin", "-y",
        "-f", "lavfi", "-i", "color=c=black:s=160x90:d=1.70",
        "-i", str(source_wav),
        "-shortest", "-c:v", "mpeg4", "-c:a", "aac",
        str(video),
    ], check=True, capture_output=True, timeout=30)

    before = wav_duration(dub)
    metrics = transfer_source_pause_rhythm(video, 0.0, 1.70, dub, fitted)
    after = wav_duration(fitted)

    assert metrics["added_pause"] > 0.0
    assert after > before
    # Only inserted silence may increase duration; existing spoken/pause audio
    # must not be removed or shortened.
    assert after - before <= 0.31



def test_three_audio_mux_has_original_czech_and_mix_tracks(tmp_path: Path) -> None:
    video = tmp_path / "source_three.mp4"
    dub = tmp_path / "dub_three.wav"
    mixed = tmp_path / "mix_three.wav"
    output = tmp_path / "three_tracks.mp4"

    _source_video_with_audio(video, 2.0)
    _write_tone(dub, 1.8)
    _write_tone(mixed, 2.0)

    mux_video_three_audio(video, dub, mixed, output, timeout_seconds=30)
    assert output.exists()

    probe = subprocess.run(
        [ffmpeg_exe(), "-hide_banner", "-nostdin", "-i", str(output)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=30,
    )
    info = (probe.stderr or "") + "\n" + (probe.stdout or "")
    assert info.count("Audio:") >= 3
    assert "Original" in info
    assert "Český dabing" in info
    assert "Český mix" in info
    # FFmpeg reports streams in mux order; the mixed Czech track is default.
    assert info.index("Český mix") < info.index("Original") < info.index("Český dabing")
    assert "Stream #0:1" in info and "Stream #0:2" in info and "Stream #0:3" in info


def test_natural_slowdown_is_bounded_and_never_speeds_up() -> None:
    assert natural_slowdown_factor(3.53, 7.60) == 0.84
    assert 0.84 < natural_slowdown_factor(3.5, 4.0) <= 1.0
    assert natural_slowdown_factor(3.8, 4.0) == 1.0
    assert natural_slowdown_factor(5.0, 4.0) == 1.0
    assert natural_slowdown_factor(0.0, 4.0) == 1.0


def test_relative_dialogue_gains_uses_median_and_clamps_outliers():
    assert relative_dialogue_gains([-24.0, -30.0, -36.0, None]) == [-4.0, 0.0, 4.0, 0.0]
    assert relative_dialogue_gains([None, None]) == [0.0, 0.0]



def test_mix_many_disjoint_windows(tmp_path):
    """Regression: a single 169-term enable expression failed on Windows FFmpeg."""
    source = tmp_path / "source.wav"
    dub = tmp_path / "silence.wav"
    result = tmp_path / "mix.wav"
    rate = 24000
    seconds = 70
    with wave.open(str(source), "wb") as w:
        w.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        w.writeframes(struct.pack("<h", 5000) * rate * seconds)
    with wave.open(str(dub), "wb") as w:
        w.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        w.writeframes(b"\0\0" * rate * seconds)
    segments = [DubbingSegment(id=str(i), start=i*.4, end=i*.4+.2,
                               source_text="test", czech_text="test")
                for i in range(169)]
    build_mixed_track(source, dub, segments, result)
    assert abs(wav_duration(result)-seconds) < .1
    with wave.open(str(result), "rb") as w:
        def mean_abs(time):
            w.setpos(int(time*w.getframerate()))
            data = w.readframes(int(.035*w.getframerate()))
            samples = struct.unpack("<" + "h"*(len(data)//2), data)
            return sum(abs(x) for x in samples)/len(samples)
        # Compare inside/outside windows far into later filter groups.
        for i in (4, 50, 120, 168):
            quiet = mean_abs(i*.4+.08)
            normal = mean_abs(i*.4+.28)
            assert normal > 1000
            assert .07 < quiet/normal < .14


def test_dub_track_631_inputs_with_long_paths(tmp_path):
    from dubber.media import build_dub_track
    directory = tmp_path / ("long_project_" + "x"*80)
    directory.mkdir()
    clip = directory / "reference_voice.wav"
    rate = 24000
    with wave.open(str(clip), "wb") as w:
        w.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        w.writeframes(struct.pack("<h", 2000) * (rate//10))
    segments = [DubbingSegment(id=str(i), start=i*.15, end=i*.15+.1,
                 source_text="test", czech_text="test", audio_path=str(clip))
                for i in range(631)]
    target = tmp_path / "long_dub.wav"
    build_dub_track(segments, target)
    assert abs(wav_duration(target) - (630*.15+.1)) < .05
    with wave.open(str(target), "rb") as w:
        for i in (0, 31, 32, 63, 64, 300, 630):
            w.setpos(round((i*.15+.04)*w.getframerate()))
            data = w.readframes(20)
            samples = struct.unpack("<"+"h"*(len(data)//2), data)
            assert all(1900 <= value <= 2100 for value in samples)
            w.setpos(round((i*.15+.12)*w.getframerate())) if i < 630 else None
            if i < 630:
                assert not any(w.readframes(20))
