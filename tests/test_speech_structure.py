from types import SimpleNamespace
import json
import pytest

from dubber.models import DubbingSegment
from dubber.openai_service import OpenAIService, OpenAIResponseError
from dubber.speech_structure import analyze_speech_structure


def service(responses):
    ai = OpenAIService.__new__(OpenAIService)
    ai.text_model = "test"
    queue = list(responses)
    calls = []
    def create(**kwargs):
        calls.append(kwargs)
        return queue.pop(0)
    ai.client = SimpleNamespace(responses=SimpleNamespace(create=create))
    return ai,calls


def reply(ids,joins=(),review=()):
    return SimpleNamespace(status="completed",output_text=json.dumps({"segments":[
        {"id":str(i),"join_next":i in joins,"review":i in review} for i in ids]}))


def units(n):
    return [DubbingSegment(str(i), i, i+0.8, f"Source {i}", speaker="A") for i in range(n)]


def test_ai_groups_only_selected_boundaries_and_preserves_input(tmp_path):
    source = units(5)
    source[2].speaker = source[3].speaker = source[4].speaker = "B"
    ai,calls = service([reply(range(5),joins=(0,1,3),review=(3,))])
    report = tmp_path/"report.json"
    result = analyze_speech_structure(source,ai,report=report)
    assert [(s.start,s.end,s.speaker) for s in result] == [(0,1.8,"A"),(2,2.8,"B"),(3,4.8,"B")]
    assert " ".join(s.source_text for s in result) == " ".join(s.source_text for s in source)
    assert "zamítnuto" in result[0].timing_warning
    assert "nejistá" in result[-1].timing_warning
    assert source[0].end == 0.8
    assert [u["id"] for g in json.loads(report.read_text(encoding="utf-8"))["rows"] for u in g["original"]] == [s.id for s in source]
    assert calls[0]["text"]["format"]["strict"]


def test_standalone_short_turns_do_not_merge():
    ai,_ = service([reply(range(3))])
    source = units(3)
    result = analyze_speech_structure(source,ai)
    assert len(result)==3


def test_unknown_speaker_marked_and_long_gap_blocks_merge():
    source = units(3)
    for s in source:
        s.speaker=""
    source[2].start=10
    source[2].end=11
    ai,_=service([reply(range(3),joins=(0,1))])
    result=analyze_speech_structure(source,ai)
    assert len(result)==2
    assert "neznámý mluvčí" in result[0].timing_warning
    assert "zamítnuto" in result[0].timing_warning


def test_checkpoint_resume_and_join_across_batches(tmp_path):
    source=units(25)
    path=tmp_path/"checkpoint.json"
    ai,_=service([reply(range(24),joins=(23,)),SimpleNamespace(output_text="")])
    with pytest.raises(OpenAIResponseError,match="24/25"):
        analyze_speech_structure(source,ai,checkpoint=path)
    ai2,calls=service([reply([24])])
    result=analyze_speech_structure(source,ai2,checkpoint=path)
    assert len(calls)==1
    assert result[-1].source_text=="Source 23 Source 24"
    ai3,calls3=service([])
    assert analyze_speech_structure(source,ai3,checkpoint=path)==result
    assert not calls3


def test_bad_structure_does_not_replace_checkpoint(tmp_path):
    ai,calls=service([reply([0,2])])
    path=tmp_path/"checkpoint.json"
    with pytest.raises(OpenAIResponseError,match="neplatné ID"):
        analyze_speech_structure(units(2),ai,checkpoint=path)
    assert len(calls)==1
    assert not path.exists()


def test_refusal_is_not_retried(tmp_path):
    ai,calls=service([SimpleNamespace(output_text="",output=[
        SimpleNamespace(content=[SimpleNamespace(type="refusal")])])])
    with pytest.raises(OpenAIResponseError,match="odmítl"):
        analyze_speech_structure(units(2),ai,checkpoint=tmp_path/"checkpoint.json")
    assert len(calls)==1


def test_pipeline_ai_structure_runs_before_local_assignment(tmp_path,monkeypatch):
    from dubber.pipeline import DubberPipeline
    vtt=tmp_path/"source.vtt"
    vtt.write_text("WEBVTT\n\n00:00:01.000 --> 00:00:02.000\nA: First.\n\n"
                   "00:00:02.100 --> 00:00:03.000\nSecond.\n",encoding="utf-8")
    cz=tmp_path/"cz.srt"
    cz.write_text("1\n00:00:50,000 --> 00:00:55,000\nPrvní věta. Druhá věta.\n",encoding="utf-8")
    pipe=DubberPipeline(api_key="sk-test",text_model="test")
    ai,_=service([reply(["000","001"],joins=("000",))])
    pipe.ai=ai
    result,_=pipe.prepare("",str(cz),None,None,en_vtt=str(vtt),
                          ai_speech_structure=True,group_short_vtt_units=True,
                          output_dir=str(tmp_path))
    assert len(result)==1
    assert result[0].start==1 and result[0].end==3
    assert result[0].czech_text=="První věta. Druhá věta."
    assert (tmp_path/"ai_structure_comparison.json").exists()
