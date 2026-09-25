from pathlib import Path

from dubber.subtitles import build_exact_czech_segments, build_groups, parse_srt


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


def test_short_adjacent_sentences_stay_in_one_speech_turn(tmp_path: Path) -> None:
    en = tmp_path / "natural.en.srt"
    en.write_text(
        "1\n00:00:00,000 --> 00:00:02,000\nCome on.\n\n"
        "2\n00:00:02,300 --> 00:00:04,400\nIt's just us here.\n\n"
        "3\n00:00:04,700 --> 00:00:07,200\nNobody is coming over.\n\n"
        "4\n00:00:09,000 --> 00:00:11,000\nNow try this.\n",
        encoding="utf-8",
    )
    groups = build_groups(parse_srt(en))
    assert len(groups) == 2
    assert groups[0].start == 0.0
    assert groups[0].end == 7.2
    assert "Come on." in groups[0].source_text
    assert "Nobody is coming over." in groups[0].source_text
    assert groups[1].start == 9.0


def test_exact_czech_srt_keeps_text_and_timing(tmp_path: Path) -> None:
    en = tmp_path / "exact.en.srt"
    en.write_text(
        "1\n00:00:01,000 --> 00:00:03,000\nHello there.\n\n"
        "2\n00:00:03,500 --> 00:00:05,800\nKeep going.\n",
        encoding="utf-8",
    )
    cz = tmp_path / "exact.cs.srt"
    cz.write_text(
        "1\n00:00:01,100 --> 00:00:03,200\nAhoj, přesně takhle.\n\n"
        "2\n00:00:03,650 --> 00:00:05,950\nPokračuj — nic neměň!\n",
        encoding="utf-8",
    )

    segments = build_exact_czech_segments(parse_srt(cz), parse_srt(en))

    assert len(segments) == 2
    assert segments[0].start == 1.1
    assert segments[0].end == 3.2
    assert segments[0].czech_text == "Ahoj, přesně takhle."
    assert segments[1].czech_text == "Pokračuj — nic neměň!"
    assert segments[0].locked_text is True
    assert segments[1].locked_text is True
