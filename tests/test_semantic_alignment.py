from types import SimpleNamespace
import json
import pytest

from dubber.models import SubtitleCue, DubbingSegment
from dubber.openai_service import OpenAIService, OpenAIResponseError
from dubber.semantic_alignment import align_czech_semantically
from dubber.ai_checkpoint import fingerprint, read_rows, write_rows


def service(responses):
    queue = list(responses)
    calls = []
    def create(**kwargs):
        calls.append(kwargs)
        return queue.pop(0)
    ai = OpenAIService.__new__(OpenAIService)
    ai.text_model = "test"
    ai.client = SimpleNamespace(responses=SimpleNamespace(create=create))
    return ai, calls


def reply(rows):
    return SimpleNamespace(status="completed", output_text=json.dumps({"segments": rows}))


def inputs(n=2):
    return ([SubtitleCue(1, 200, 201, " ".join(f"slovo{i}" for i in range(n*2)))],
            [DubbingSegment(str(i), i, i+0.9, f"Source {i}", speaker="A")
             for i in range(n)])


def rows(a,b):
    return [{"id":str(i),"end":2*(i+1),"review":i==1} for i in range(a,b)]


def test_ai_returns_boundaries_not_text(tmp_path):
    cues, segs = inputs()
    response = rows(0,2)
    response[0]["text"] = "not accepted"
    ai, calls = service([reply(response)])
    path = tmp_path/"alignment.json"
    result = align_czech_semantically(cues,segs,ai,checkpoint=path)
    assert [s.czech_text for s in result] == ["slovo0 slovo1","slovo2 slovo3"]
    assert [(s.id,s.start,s.end,s.speaker) for s in result] == [
        (s.id,s.start,s.end,s.speaker) for s in segs]
    assert "nejistá" in result[1].timing_warning
    assert not segs[0].czech_text
    assert len(calls)==1
    ai2,calls2=service([])
    assert align_czech_semantically(cues,segs,ai2,checkpoint=path)==result
    assert not calls2


def test_resume_after_failed_second_batch(tmp_path):
    cues,segs=inputs(25)
    path=tmp_path/"alignment.json"
    ai,calls=service([reply(rows(0,24)),SimpleNamespace(output_text="")])
    with pytest.raises(OpenAIResponseError,match="Dokončeno 24/25"):
        align_czech_semantically(cues,segs,ai,checkpoint=path)
    assert len(json.loads(path.read_text())["rows"])==24
    ai2,calls2=service([reply([{"id":"24","end":2,"review":False}])])
    result=align_czech_semantically(cues,segs,ai2,checkpoint=path)
    assert len(calls2)==1
    assert " ".join(s.czech_text for s in result)==cues[0].text


@pytest.mark.parametrize("bad", [
    [{"id":"0","end":2,"review":False},{"id":"0","end":4,"review":False}],
    [{"id":"0","end":3,"review":False},{"id":"1","end":2,"review":False}],
    [{"id":"0","end":1,"review":False},{"id":"1","end":3,"review":False}],
    [{"id":"0","end":True,"review":False},{"id":"1","end":4,"review":False}],
])
def test_bad_boundaries_rejected(tmp_path,bad):
    cues,segs=inputs()
    ai,_=service([reply(bad),reply(bad)])
    path=tmp_path/"alignment.json"
    with pytest.raises(OpenAIResponseError):
        align_czech_semantically(cues,segs,ai,checkpoint=path)
    assert not path.exists()


def test_refusal_stops_without_retry(tmp_path):
    cues,segs=inputs()
    ai,calls=service([SimpleNamespace(output_text="",output=[
        SimpleNamespace(content=[SimpleNamespace(type="refusal")])])])
    with pytest.raises(OpenAIResponseError,match="odmítl"):
        align_czech_semantically(cues,segs,ai,checkpoint=tmp_path/"a.json")
    assert len(calls)==1


def test_changed_input_invalidates_checkpoint(tmp_path):
    cues,segs=inputs()
    path=tmp_path/"a.json"
    ai,_=service([reply(rows(0,2))])
    align_czech_semantically(cues,segs,ai,checkpoint=path)
    cues[0].text="nové znění pro text"
    ai2,calls=service([reply(rows(0,2))])
    result=align_czech_semantically(cues,segs,ai2,checkpoint=path)
    assert len(calls)==1
    assert result[0].czech_text=="nové znění"


def test_polish_resume_keeps_verified_batches(tmp_path):
    _,segs=inputs(9)
    for s in segs:
        s.draft_czech=s.czech_text="Původní"
    path=tmp_path/"polish.json"
    ai,_=service([reply([{"id":str(i),"text":f"Nový {i}"} for i in range(8)]),
                  SimpleNamespace(output_text="")])
    ai.polish_segments(segs,checkpoint=path,preserve_draft_on_error=True)
    assert segs[8].czech_text=="Původní"
    ai2,calls=service([reply([{"id":"8","text":"Nový 8"}])])
    _,fresh=inputs(9)
    for s in fresh:
        s.draft_czech=s.czech_text="Původní"
    result=ai2.polish_segments(fresh,checkpoint=path,preserve_draft_on_error=True)
    assert len(calls)==1
    assert [s.czech_text for s in result]==[f"Nový {i}" for i in range(9)]

def test_invalid_numeric_boundary_retries_once_and_accepts_corrected_batch(tmp_path):
    cues,segs=inputs()
    bad=[{"id":"0","end":0,"review":False},{"id":"1","end":4,"review":False}]
    ai,calls=service([reply(bad),reply(rows(0,2))])
    result=align_czech_semantically(cues,segs,ai,checkpoint=tmp_path/"a.json")
    assert len(calls)==2
    assert "FORMAT CORRECTION" in calls[1]["input"]
    assert " ".join(s.czech_text for s in result)==cues[0].text


def test_second_invalid_numeric_boundary_preserves_absolute_checkpoint(tmp_path):
    cues,segs=inputs(25)
    path=tmp_path/"a.json"
    bad=reply([{"id":"24","end":50,"review":False}])
    ai,calls=service([reply(rows(0,24)),bad,bad])
    with pytest.raises(OpenAIResponseError,match="Dokončeno 24/25"):
        align_czech_semantically(cues,segs,ai,checkpoint=path)
    assert len(calls)==3
    assert json.loads(path.read_text())["rows"][-1]["end"]==48


def test_refusal_after_numeric_correction_is_not_retried(tmp_path):
    cues,segs=inputs()
    bad=reply([{"id":"0","end":0,"review":False},{"id":"1","end":4,"review":False}])
    refusal=SimpleNamespace(output_text="",output=[
        SimpleNamespace(content=[SimpleNamespace(type="refusal")])])
    ai,calls=service([bad,refusal])
    with pytest.raises(OpenAIResponseError,match="odmítl"):
        align_czech_semantically(cues,segs,ai,checkpoint=tmp_path/"a.json")
    assert len(calls)==2


def test_vtt_diagnostics_do_not_modify_boundaries():
    from dubber.subtitles import vtt_boundary_diagnostics
    cues = [SubtitleCue(1,0,1,"First.",speaker="A"),
            SubtitleCue(2,1.1,2,"next",speaker="A"),
            SubtitleCue(3,2.1,3,"continues",speaker="A"),
            SubtitleCue(4,4,5,"gap",speaker="A"),
            SubtitleCue(5,5,6,"different",speaker="B")]
    log=vtt_boundary_diagnostics(cues)
    assert "změna mluvčího 1" in log
    assert "mezera > 0,65 s 1" in log
    assert "konec věty 1" in log
    assert "kandidáti ke spojení 1" in log


def test_incomplete_mapping_reports_expected_and_received_counts(tmp_path):
    cues,segs=inputs()
    ai,calls=service([reply(rows(0,1)),reply(rows(0,1))])
    with pytest.raises(OpenAIResponseError,match="očekáváno 2, vráceno 1"):
        align_czech_semantically(cues,segs,ai,checkpoint=tmp_path/"a.json")
    assert len(calls)==2
    assert not (tmp_path/"a.json").exists()


def test_grouping_preserves_words_metadata_and_original_intervals():
    from dubber.subtitles import group_short_speech_units
    original=[
        DubbingSegment("000",0,1,"Hello.",draft_czech="Ahoj.",czech_text="Ahoj.",speaker="A"),
        DubbingSegment("001",1.3,3,"How are you?",draft_czech="Jak se máš?",czech_text="Jak se máš?",
                       speaker="A",timing_warning="Zkontrolovat."),
        DubbingSegment("002",3.1,4,"Fine.",draft_czech="Dobře.",czech_text="Dobře.",speaker="B"),
        DubbingSegment("003",5,6,"Thanks.",draft_czech="Díky.",czech_text="Díky.",speaker="B"),
    ]
    grouped=group_short_speech_units(original)
    assert [(s.id,s.start,s.end,s.speaker) for s in grouped]==[
        ("000",0,3,"A"),("001",3.1,4,"B"),("002",5,6,"B")]
    assert " ".join(s.czech_text for s in grouped)==" ".join(s.czech_text for s in original)
    assert " ".join(s.source_text for s in grouped)==" ".join(s.source_text for s in original)
    assert grouped[0].timing_warning=="Zkontrolovat."
    assert original[0].end==1


def test_grouping_respects_gap_and_duration():
    from dubber.subtitles import group_short_speech_units
    original=[DubbingSegment(str(i),a,b,"Text",speaker="A")
              for i,(a,b) in enumerate([(0,5),(5.2,9),(9.1,10),(10.8,11)])]
    grouped=group_short_speech_units(original)
    assert [(s.start,s.end) for s in grouped]==[(0,9),(9.1,10),(10.8,11)]


def test_exact_lookahead_suffix_is_ignored_and_not_consumed(tmp_path):
    cues,segs=inputs(27)
    path=tmp_path/"a.json"
    first=rows(0,27)  # 24 requested + 3 known following IDs
    last=[{"id":str(i),"end":2*(i-23),"review":False} for i in range(24,27)]
    ai,calls=service([reply(first),reply(last)])
    log=[]
    result=align_czech_semantically(cues,segs,ai,checkpoint=path,log=log.append)
    assert len(calls)==2
    assert " ".join(s.czech_text for s in result)==cues[0].text
    saved=json.loads(path.read_text())["rows"]
    assert saved[23]["end"]==48
    assert saved[24]["end"]==50
    assert any("3 nadbytečných" in item for item in log)


def test_unknown_extra_id_is_not_silently_discarded(tmp_path):
    cues,segs=inputs(27)
    path=tmp_path/"a.json"
    bad=rows(0,24)+[{"id":"unknown","end":50,"review":False}]
    ai,calls=service([reply(bad),reply(bad)])
    with pytest.raises(OpenAIResponseError,match="očekáváno 24, vráceno 25"):
        align_czech_semantically(cues,segs,ai,checkpoint=path)
    assert len(calls)==2
    assert not path.exists()


def test_nonempty_incomplete_rows_can_be_corrected(tmp_path):
    cues,segs=inputs()
    ai,calls=service([reply(rows(0,1)),reply(rows(0,2))])
    result=align_czech_semantically(cues,segs,ai,checkpoint=tmp_path/"a.json")
    assert len(calls)==2
    assert "FORMAT CORRECTION" in calls[1]["input"]
    assert " ".join(s.czech_text for s in result)==cues[0].text


def test_context_suffix_does_not_allow_invalid_target_boundaries(tmp_path):
    cues,segs=inputs(27)
    path=tmp_path/"a.json"
    bad=rows(0,27)
    bad[1]["end"]=bad[0]["end"]
    ai,calls=service([reply(bad),reply(bad)])
    with pytest.raises(OpenAIResponseError,match="neplatnou hranici"):
        align_czech_semantically(cues,segs,ai,checkpoint=path)
    assert len(calls)==2
    assert not path.exists()
