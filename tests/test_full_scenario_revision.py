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
