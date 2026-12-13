from types import SimpleNamespace
import pytest

from dubber.models import DubbingSegment
from dubber.openai_service import OpenAIService


def _service(responses):
    service = OpenAIService.__new__(OpenAIService)
    service.text_model = "test-model"
    queue = list(responses)
    service.client = SimpleNamespace(
        responses=SimpleNamespace(
            create=lambda **_: SimpleNamespace(output_text=queue.pop(0))
        )
    )
    return service


def _segments(n=9):
    return [
        DubbingSegment(id=f"{i:03d}", start=i*2.0, end=i*2.0+1.5,
                       source_text=f"English {i}", czech_text=f"Starý {i}",
                       speaker="mom" if i < 5 else "daughter",
                       voice_profile="TestVoice")
        for i in range(n)
    ]


def test_ai_global_revision_preserves_metadata_and_changes_all_texts():
    import json
    chunks = [
        json.dumps({"segments": [{"id": f"{i:03d}", "text": f"Nový {i}"}
                                 for i in range(8)]}),
        json.dumps({"segments": [{"id": "008", "text": "Nový 8"}]})
    ]
    service = _service(chunks)
    originals = _segments()
    result = service.revise_full_scenario(
        originals, "Všechny dcery oslovuj v ženském rodě."
    )
    assert [s.czech_text for s in result] == [f"Nový {i}" for i in range(9)]
    assert [s.czech_text for s in originals] == [f"Starý {i}" for i in range(9)]
    assert [(s.id,s.start,s.end,s.speaker,s.voice_profile) for s in result] == [
        (s.id,s.start,s.end,s.speaker,s.voice_profile) for s in originals
    ]


def test_ai_global_revision_is_atomic_when_late_batch_is_incomplete():
    import json
    service = _service([
        json.dumps({"segments": [{"id": f"{i:03d}", "text": f"Nový {i}"}
                                  for i in range(8)]}),
        json.dumps({"segments": []}),
    ])
    originals = _segments()
    with pytest.raises(ValueError, match="úplný scénář"):
        service.revise_full_scenario(originals, "Sjednoť rod mluvčích.")
    assert [s.czech_text for s in originals] == [f"Starý {i}" for i in range(9)]


def test_ai_revision_rejects_empty_instruction():
    with pytest.raises(ValueError, match="instrukci"):
        _service([]).revise_full_scenario(_segments(1), "")


def _revision_response(start, stop):
    import json
    return json.dumps({"segments": [
        {"id": f"{i:03d}", "text": f"Nový {i}"} for i in range(start, stop)
    ]})


def test_global_revision_resume_from_checkpoint(tmp_path):
    import json
    path = tmp_path / "revision.json"
    original = _segments(17)
    first = _service([_revision_response(0, 8), "not json"])
    with pytest.raises(ValueError, match="Checkpoint: 8/17"):
        first.revise_full_scenario(original, "Sjednoť terminologii.", checkpoint=path)
    assert len(json.loads(path.read_text())["rows"]) == 8
    assert [s.czech_text for s in original] == [f"Starý {i}" for i in range(17)]
    second = _service([_revision_response(8, 16), _revision_response(16, 17)])
    result = second.revise_full_scenario(original, "Sjednoť terminologii.", checkpoint=path)
    assert [s.czech_text for s in result] == [f"Nový {i}" for i in range(17)]
    assert [(s.id,s.start,s.end,s.speaker,s.voice_profile) for s in result] == [
        (s.id,s.start,s.end,s.speaker,s.voice_profile) for s in original
    ]
    assert _service([]).revise_full_scenario(
        original, "Sjednoť terminologii.", checkpoint=path) == result


@pytest.mark.parametrize("change", ["instruction", "text", "model", "timing"])
def test_global_revision_checkpoint_invalidated_by_changed_inputs(tmp_path, change):
    path = tmp_path / "revision.json"
    original = _segments(1)
    _service([_revision_response(0, 1)]).revise_full_scenario(
        original, "Pokyn A", checkpoint=path)
    instruction = "Pokyn A"
    new = _service(['{"segments":[{"id":"000","text":"Jiný výsledek"}]}'])
    if change == "instruction":
        instruction = "Pokyn B"
    elif change == "text":
        original[0].czech_text = "Ruční úprava"
    elif change == "model":
        new.text_model = "another-model"
    else:
        original[0].end += 0.1
    assert new.revise_full_scenario(
        original, instruction, checkpoint=path)[0].czech_text == "Jiný výsledek"


def test_global_revision_refusal_preserves_checkpoint_without_retry(tmp_path):
    path = tmp_path / "revision.json"
    service = _service([])
    queue = [
        SimpleNamespace(status="completed", output_text=_revision_response(0, 8)),
        SimpleNamespace(output_text="", output=[
            SimpleNamespace(content=[SimpleNamespace(type="refusal")])]),
    ]
    calls = []
    def create(**kwargs):
        calls.append(kwargs)
        return queue.pop(0)
    service.client.responses.create = create
    original = _segments()
    with pytest.raises(ValueError, match="odmítl"):
        service.revise_full_scenario(original, "Pokyn", checkpoint=path)
    assert len(calls) == 2
    assert calls[0]["text"]["format"]["type"] == "json_schema"
    assert calls[0]["text"]["format"]["strict"] is True
    assert [s.czech_text for s in original] == [f"Starý {i}" for i in range(9)]
    assert _service([_revision_response(8, 9)]).revise_full_scenario(
        original, "Pokyn", checkpoint=path)[8].czech_text == "Nový 8"


def test_global_revision_cancel_keeps_completed_batch(tmp_path):
    path = tmp_path / "revision.json"
    original = _segments()
    count = 0
    def check():
        nonlocal count
        count += 1
        if count == 2:
            raise RuntimeError("cancelled")
    with pytest.raises(RuntimeError, match="cancelled"):
        _service([_revision_response(0,8)]).revise_full_scenario(
            original, "Pokyn", checkpoint=path, check_cancel=check)
    assert _service([_revision_response(8,9)]).revise_full_scenario(
        original, "Pokyn", checkpoint=path)[8].czech_text == "Nový 8"
