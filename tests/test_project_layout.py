from pathlib import Path

import pytest

from dubber.project_layout import discover_project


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
