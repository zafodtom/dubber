from dubber.models import SubtitleCue, DubbingSegment
from dubber.subtitles import parse_descript_vtt, build_descript_vtt_segments
from dubber.subtitle_alignment import apply_czech_translation


def test_vtt_joins_display_fragments_without_crossing_speakers_or_pauses(tmp_path):
    vtt = tmp_path / "source.vtt"
    vtt.write_text(
        "WEBVTT\n\n"
        "00:00:01.000 --> 00:00:03.000\nA: I wanted to tell you\n\n"
        "00:00:03.050 --> 00:00:05.000\nsomething important\n\n"
        "00:00:05.050 --> 00:00:07.000\nbefore you leave.\n\n"
        "00:00:07.100 --> 00:00:09.000\nB: I will explain\n\n"
        "00:00:09.100 --> 00:00:10.000\nA: Please do.\n\n"
        "00:00:10.100 --> 00:00:11.000\nAnother thing\n\n"
        "00:00:13.000 --> 00:00:14.000\nwill happen later.\n",
        encoding="utf-8",
    )
    cues, chunks = parse_descript_vtt(vtt)
    result = build_descript_vtt_segments(cues, chunks)
    assert [(s.start, s.end, s.speaker) for s in result] == [
        (1, 7, "A"), (7.1, 9, "B"), (9.1, 10, "A"),
        (10.1, 11, "A"), (13, 14, "A")
    ]
    assert result[0].source_text == "I wanted to tell you something important before you leave."
    assert [s.id for s in result] == [f"{i:03d}" for i in range(5)]


def test_czech_fragment_count_does_not_define_dubbing_boundaries():
    rows = [
        DubbingSegment("000", 1, 7, "I wanted to tell you something important before you leave.", speaker="A"),
        DubbingSegment("001", 8, 10, "Please wait.", speaker="B"),
    ]
    cues = [
        SubtitleCue(1, 30, 32, "Chtěl jsem ti říct"),
        SubtitleCue(2, 33, 35, "něco důležitého, než odejdeš."),
        SubtitleCue(3, 36, 38, "Počkej prosím."),
    ]
    result = apply_czech_translation(cues, rows)
    assert [s.czech_text for s in result] == [
        "Chtěl jsem ti říct něco důležitého, než odejdeš.", "Počkej prosím."
    ]
    assert [(s.id,s.start,s.end,s.speaker) for s in result] == [
        (s.id,s.start,s.end,s.speaker) for s in rows
    ]


def test_equal_cue_count_is_not_proof_of_matching_text_boundaries():
    rows = [DubbingSegment("000", 0, 3, "This is a full sentence."),
            DubbingSegment("001", 3, 6, "And here is another.")]
    cues = [SubtitleCue(1, 30, 32, "Tohle je celá"),
            SubtitleCue(2, 32, 34, "věta. A tady je další.")]
    result = apply_czech_translation(cues, rows)
    assert [s.czech_text for s in result] == ["Tohle je celá věta.", "A tady je další."]


def test_alignment_preserves_all_words_when_sentence_counts_differ():
    rows = [DubbingSegment(str(i), i, i+1, text) for i,text in enumerate(
        ["This is short", "and this is more.", "Last."])]
    cues = [SubtitleCue(1, 10, 20, "Jedna dlouhá věta obsahuje všechna potřebná slova.")]
    result = apply_czech_translation(cues, rows)
    assert " ".join(s.czech_text for s in result) == cues[0].text
    assert all(s.czech_text for s in result)
