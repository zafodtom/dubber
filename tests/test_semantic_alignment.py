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
    ai2,calls2=service([reply(rows(24,25))])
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
    ai,_=service([reply(bad)])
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
