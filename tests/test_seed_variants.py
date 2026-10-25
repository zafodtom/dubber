"""Regression tests for deterministic, per-segment XTTS seed variants."""

from dubber.models import DubbingSegment
from dubber.scenario import make_scenario, read_scenario, write_scenario


def _segment(seed_variant=0):
    return DubbingSegment(
        id="001",
        start=0.0,
        end=2.0,
        source_text="Hello",
        draft_czech="Ahoj",
        czech_text="Ahoj",
        voice_profile="Beauty Ray",
        seed_variant=seed_variant,
    )


def test_old_segment_json_defaults_to_first_seed():
    original = _segment().to_dict()
    original.pop("seed_variant")
    loaded = DubbingSegment(**original)
    assert loaded.seed_variant == 0
    assert loaded.czech_text == "Ahoj"


def test_scenario_roundtrip_keeps_variant_without_regenerating_text(tmp_path):
    source = _segment(seed_variant=7)
    path = tmp_path / "voice.json"
    write_scenario(path, "sample.mp4", [source.to_dict()])
    loaded = read_scenario(path)["segments"][0]
    assert loaded["seed_variant"] == 7
    assert loaded["czech_text"] == source.czech_text
    assert loaded["voice_profile"] == source.voice_profile
    assert loaded["audio_path"] == ""


def test_old_scenario_defaults_seed_to_zero():
    old = _segment().to_dict()
    old.pop("seed_variant")
    result = make_scenario("sample.mp4", [old])
    assert result["segments"][0]["seed_variant"] == 0


def test_seed_variants_change_cache_identity_only_for_selected_segment():
    from dubber.pipeline import DubberPipeline

    class Session:
        model_id = "xtts-test"

        @staticmethod
        def profile_identity(name):
            return {"name": name, "reference_sha256": "abc"}

    pipe = object.__new__(DubberPipeline)
    pipe.xtts_default_profile = "Beauty Ray"
    seg = _segment()
    first = pipe._cache_payload(seg=seg, session=Session(), speed=1.0, seed_variant=0)
    second = pipe._cache_payload(seg=seg, session=Session(), speed=1.0, seed_variant=1)
    assert first != second
    assert first["text"] == second["text"]
    assert first["profile"] == second["profile"]
