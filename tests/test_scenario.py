from pathlib import Path

import pytest

from dubber.scenario import make_scenario, read_scenario, write_scenario


SEGMENTS = [
    {
        "id": "001", "start": 0.2, "end": 1.8,
        "source_text": "Hello!", "draft_czech": "Ahoj!",
        "czech_text": "Ahoj!", "delivery": "",
        "locked_text": False, "voice_profile": "Beauty Ray",
        "audio_path": "/stale/generated.wav", "cache_key": "old-cache",
    }
]


def test_scenario_round_trip_preserves_czech_and_timing_without_audio(tmp_path: Path) -> None:
    path = tmp_path / "scenario.json"
    write_scenario(path, "video.mp4", SEGMENTS)
    loaded = read_scenario(path)
    assert loaded["video"] == "video.mp4"
    assert loaded["segments"][0]["czech_text"] == "Ahoj!"
    assert loaded["segments"][0]["start"] == 0.2
    assert loaded["segments"][0]["voice_profile"] == "Beauty Ray"
    assert loaded["segments"][0]["audio_path"] == ""
    assert loaded["segments"][0]["cache_key"] == ""
    assert "old-cache" not in path.read_text(encoding="utf-8")


def test_scenario_rejects_invalid_or_duplicate_segments(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        make_scenario("video.mp4", [{**SEGMENTS[0], "czech_text": ""}])
    with pytest.raises(ValueError):
        make_scenario("video.mp4", [SEGMENTS[0], SEGMENTS[0]])
    with pytest.raises(ValueError):
        make_scenario("video.mp4", [{**SEGMENTS[0], "end": 0.1}])
    path = tmp_path / "wrong.json"
    path.write_text('{"format":"other","version":1,"segments":[]}', encoding="utf-8")
    with pytest.raises(ValueError):
        read_scenario(path)


def test_saved_moss_project_can_be_imported_for_cached_rebuild(tmp_path: Path) -> None:
    import json

    path = tmp_path / "project.json"
    project = {
        "video": "video.mp4",
        "tts_provider": "moss",
        "xtts_default_profile": "Beauty Ray",
        "segments": [{**SEGMENTS[0], "audio_duration": 1.4,
                      "generation_error": "previous error", "seed_variant": 2}],
    }
    path.write_text(json.dumps(project), encoding="utf-8")
    loaded = read_scenario(path)
    assert loaded["tts_provider"] == "moss"
    assert loaded["xtts_default_profile"] == "Beauty Ray"
    assert loaded["segments"][0]["czech_text"] == "Ahoj!"
    assert loaded["segments"][0]["seed_variant"] == 2
    assert loaded["segments"][0]["audio_duration"] == 1.4
