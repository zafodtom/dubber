from pathlib import Path

from dubber.pipeline import DubberPipeline


def test_output_stem_separates_voice_and_preview(tmp_path: Path) -> None:
    full = DubberPipeline._output_stem(tmp_path, "movie.mp4", "Brea Rose", 0)
    preview = DubberPipeline._output_stem(tmp_path, "movie.mp4", "Brea Rose", 5)
    other = DubberPipeline._output_stem(tmp_path, "movie.mp4", "Savannah", 0)

    assert full == "movie_CZ_Brea_Rose"
    assert preview == "movie_CZ_Brea_Rose_test5"
    assert other == "movie_CZ_Savannah"


def test_output_stem_never_overwrites_existing_artifacts(tmp_path: Path) -> None:
    first = DubberPipeline._output_stem(tmp_path, "movie.mp4", "Brea Rose", 5)
    (tmp_path / f"{first}_CZ_dubbing.wav").write_bytes(b"existing")
    second = DubberPipeline._output_stem(tmp_path, "movie.mp4", "Brea Rose", 5)
    assert second == first + "_2"
    (tmp_path / f"{second}_CZ_dubbed.mp4").write_bytes(b"existing")
    assert DubberPipeline._output_stem(tmp_path, "movie.mp4", "Brea Rose", 5) == first + "_3"
