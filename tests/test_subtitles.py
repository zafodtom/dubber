from pathlib import Path

from dubber.subtitles import build_groups, parse_srt


def test_parse_and_group_fragments(tmp_path: Path) -> None:
    en = tmp_path / "x.en.srt"
    en.write_text(
        "1\n00:00:01,000 --> 00:00:03,000\nThis is one\n\n"
        "2\n00:00:03,050 --> 00:00:05,000\ncomplete sentence.\n\n"
        "3\n00:00:07,000 --> 00:00:09,000\nSecond sentence.\n",
        encoding="utf-8",
    )
    cz = tmp_path / "x.cs.srt"
    cz.write_text(
        "1\n00:00:01,000 --> 00:00:05,000\nTohle je jedna celá věta.\n\n"
        "2\n00:00:07,000 --> 00:00:09,000\nDruhá věta.\n",
        encoding="utf-8",
    )

    en_cues = parse_srt(en)
    cz_cues = parse_srt(cz)
    assert len(en_cues) == 3
    groups = build_groups(en_cues, cz_cues)
    assert len(groups) == 2
    assert groups[0].start == 1.0
    assert groups[0].end == 5.0
    assert "complete sentence" in groups[0].source_text
    assert "celá věta" in groups[0].draft_czech
    assert groups[1].id == "001"
