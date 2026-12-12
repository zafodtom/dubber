from __future__ import annotations

import json

import pytest

from dubber.review import ISSUE_TYPES, load_review, review_path, save_review


def test_review_notes_roundtrip_and_atomic_replacement(tmp_path):
    video = tmp_path / "output_dubbed.mp4"
    video.write_bytes(b"mp4")
    assert load_review(video) == {}
    original = {
        "043": {"type": "pronunciation", "note": "Výslovnost: zřetelné koncové slovo.", "position_ms": 153041},
        "012": {"type": "timing", "note": "Začíná příliš brzy.", "position_ms": 42122},
    }
    path = save_review(video, original)
    assert path == review_path(video)
    assert path.name == "output_dubbed_review.json"
    assert video.read_bytes() == b"mp4"
    notes = load_review(video)
    assert set(notes) == {"012", "043"}
    assert notes["043"]["note"] == original["043"]["note"]
    assert notes["043"]["position_ms"] == 153041
    assert notes["043"]["updated_at"]

    save_review(video, {"043": notes["043"]})
    assert list(load_review(video)) == ["043"]
    assert not list(tmp_path.glob(".dubber-review-*.tmp"))


def test_review_rejects_bad_category_and_does_not_replace_existing_notes(tmp_path):
    video = tmp_path / "video.mp4"
    save_review(video, {"001": {"type": "text", "note": "Chyba", "position_ms": 1500}})
    previous = review_path(video).read_bytes()
    with pytest.raises(ValueError):
        save_review(video, {"001": {"type": "not-a-category", "note": "", "position_ms": 0}})
    assert review_path(video).read_bytes() == previous


def test_review_rejects_stale_video_or_duplicate_segment(tmp_path):
    video = tmp_path / "clip.mp4"
    path = review_path(video)
    path.write_text(json.dumps({
        "format": "dubber-video-review", "version": 1, "video": "different.mp4",
        "issues": []
    }), encoding="utf-8")
    with pytest.raises(ValueError, match="jinému"):
        load_review(video)
    path.write_text(json.dumps({
        "format": "dubber-video-review", "version": 1, "video": video.name,
        "issues": [
            {"segment_id": "001", "type": "volume", "position_ms": 20},
            {"segment_id": "001", "type": "volume", "position_ms": 21},
        ],
    }), encoding="utf-8")
    with pytest.raises(ValueError, match="duplicitní"):
        load_review(video)


def test_review_types_cover_requested_feedback():
    assert {"pronunciation", "text", "timing", "voice", "volume", "artifact"} <= set(ISSUE_TYPES)


def test_project_review_notes_live_in_output_and_legacy_sidecar_remains_readable(tmp_path):
    root = tmp_path / "Project"
    root.mkdir()
    out = root / "Output"
    out.mkdir()
    video = root / "Finished_CZE_DUB.mp4"
    video.write_bytes(b"finished")
    target = review_path(video)
    assert target.parent == out
    saved = save_review(video, {"003": {"type": "text", "note": "Opravit překlad", "position_ms": 1500}})
    assert saved == out / "Finished_CZE_DUB_review.json"
    assert load_review(video)["003"]["note"] == "Opravit překlad"

    saved.unlink()
    legacy = root / "Finished_CZE_DUB_review.json"
    legacy.write_text(json.dumps({
        "format": "dubber-video-review", "version": 1, "video": video.name,
        "issues": [{"segment_id": "003", "type": "pronunciation",
                    "note": "Starší poznámka", "position_ms": 1200}],
    }), encoding="utf-8")
    assert load_review(video)["003"]["note"] == "Starší poznámka"
    save_review(video, load_review(video))
    assert saved.is_file()
    assert load_review(video)["003"]["note"] == "Starší poznámka"
