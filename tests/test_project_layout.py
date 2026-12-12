from pathlib import Path

import pytest

from dubber.project_layout import discover_project, find_rendered_video, find_rendered_project


def test_project_inputs(tmp_path):
    source = tmp_path / "input"
    source.mkdir()
    names = {
        "video": "Example.MP4",
        "en_srt": "Example.en.srt",
        "en_vtt": "Example.en.vtt",
        "cz_srt": "Example.cs.srt",
        "tr_en": "Example[TRANSCRIPT].txt",
        "tr_cz": "Example[TRANSCRIPT_CZE].txt",
    }
    for name in names.values():
        (source / name).touch()
    (tmp_path / "finished.mp4").touch()
    (source / "Example.cs.vtt").touch()
    result = discover_project(source)
    assert result.root == tmp_path.resolve()
    assert result.files == {key: source / name for key, name in names.items()}
    assert not result.ambiguous
    assert result.output_dir == tmp_path / "Output"
    assert not result.output_dir.exists()


def test_ambiguous_never_guesses(tmp_path):
    source = tmp_path / "Input"
    source.mkdir()
    for name in ("a.mp4", "b.mkv", "a.cz.srt", "b.cze.srt"):
        (source / name).touch()
    result = discover_project(tmp_path)
    assert not result.files
    assert set(result.ambiguous) == {"video", "cz_srt"}


def test_missing_input(tmp_path):
    with pytest.raises(ValueError, match="Input"):
        discover_project(tmp_path)


def test_find_rendered_video_matches_project_and_prefers_published(tmp_path):
    root = tmp_path
    out = root / "Output"
    out.mkdir()
    original = root / "Input" / "Example.mp4"
    native = out / "Example_CZ_MOSS_test_CZ_dubbed.mp4"
    native.write_bytes(b"native")
    other = out / "Other_CZ_MOSS_test_CZ_dubbed.mp4"
    other.write_bytes(b"other")
    assert find_rendered_video(root, original) == native
    published = root / "Example_CZE_DUB.mp4"
    published.write_bytes(b"published")
    assert find_rendered_video(root, original) == published
    published.unlink()
    native.unlink()
    assert find_rendered_video(root, original) is None
    project = out / "Example_CZ_MOSS_test_dubbing_project.json"
    project.write_text("{}", encoding="utf-8")
    assert find_rendered_project(out, original) == project
    assert find_rendered_project(out, root / "Input" / "Other.mp4") is None
