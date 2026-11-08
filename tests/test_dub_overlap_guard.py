"""Collision planner regression tests; do not require XTTS or generated speech."""
import pytest

from dubber.media import plan_dub_timing


def _assert_no_overlap(positions, factors, durations):
    for i in range(1, len(positions)):
        assert positions[i - 1] + durations[i - 1] / factors[i - 1] <= positions[i] + 1e-6


def test_no_collision_keeps_original_starts_and_speed():
    pos, speeds, warnings = plan_dub_timing([1.0, 4.0], [1.0, 1.0])
    assert pos == [1.0, 4.0]
    assert speeds == [1.0, 1.0]
    assert warnings == []


def test_short_overlap_shared_between_adjacent_speech():
    durations = [3.2, 2.0]
    pos, speeds, warnings = plan_dub_timing([10.0, 13.0], durations)
    _assert_no_overlap(pos, speeds, durations)
    assert 9.75 <= pos[0] <= 10.0
    assert 13.0 <= pos[1] <= 13.25
    assert speeds == [1.0, 1.0]
    assert warnings


def test_medium_overlap_adds_bounded_tempo_without_trimming():
    durations = [4.0, 2.0]
    pos, speeds, warnings = plan_dub_timing([10.0, 13.3], durations)
    _assert_no_overlap(pos, speeds, durations)
    assert 1.0 < speeds[0] <= 1.08
    assert warnings


def test_severe_overlap_is_reported_without_shifting_next_voice_far():
    durations = [8.0, 5.0]
    pos, speeds, warnings = plan_dub_timing([10.0, 13.0], durations)
    assert speeds[0] <= 1.08
    assert 13.0 <= pos[1] <= 13.25
    assert any("nevyřešený překryv" in message for message in warnings)


def test_three_collisions_do_not_reintroduce_previous_overlap():
    durations = [3.0, 3.0, 3.0]
    pos, speeds, warnings = plan_dub_timing([10.0, 12.5, 15.0], durations)
    assert len(warnings) == 2
    assert all(abs(p - start) <= 0.25 for p, start in zip(pos, [10.0, 12.5, 15.0]))
    assert all(speed <= 1.08 for speed in speeds)


def test_bad_lengths_rejected():
    with pytest.raises(ValueError):
        plan_dub_timing([1.0], [0.0])
    with pytest.raises(ValueError):
        plan_dub_timing([1.0], [])


def test_runaway_clip_never_cascades_into_minutes_of_drift():
    original = [1.0, 5.0, 9.0, 13.0]
    pos, speeds, warnings = plan_dub_timing(original, [40.96, 4.0, 4.0, 4.0])
    assert all(abs(p - start) <= 0.25 for p, start in zip(pos, original))
    assert all(1.0 <= speed <= 1.08 for speed in speeds)
    assert any("nevyřešený překryv" in warning for warning in warnings)


def test_final_voice_is_not_shifted_beyond_original_video_end():
    starts = [10.0, 12.0]
    durations = [3.0, 1.0]
    unrestricted, _, _ = plan_dub_timing(starts, durations)
    capped, _, warnings = plan_dub_timing(starts, durations, end_cap=13.0)
    assert unrestricted[-1] > 12.0
    assert capped[-1] == 12.0
    assert capped[-1] + durations[-1] <= 13.0
    assert any("nevyřešený překryv" in warning for warning in warnings)
