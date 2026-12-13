from types import SimpleNamespace
import json

import pytest

from dubber.models import DubbingSegment
from dubber.openai_service import OpenAIService, OpenAIResponseError


def _service(*responses):
    calls = []
    queue = list(responses)

    def create(**kwargs):
        calls.append(kwargs)
        return queue.pop(0)

    service = OpenAIService.__new__(OpenAIService)
    service.text_model = "test-model"
    service.client = SimpleNamespace(responses=SimpleNamespace(create=create))
    return service, calls


def _segments(n=17):
    return [DubbingSegment(id=f"{i:03d}", start=i*2, end=i*2+1,
                           source_text=f"Source {i}", draft_czech=f"Návrh {i}",
                           czech_text=f"Návrh {i}", speaker="A", voice_profile="Test")
            for i in range(n)]


def _valid():
    return SimpleNamespace(status="completed", output_text=json.dumps({
        "segments": [{"id": f"{i:03d}", "text": f"Nový {i}", "delivery": ""}
                     for i in range(8)]
    }))


@pytest.mark.parametrize("bad_response", [
    SimpleNamespace(output_text=""),
    SimpleNamespace(output_text="{broken"),
    SimpleNamespace(output_text="[]"),
    SimpleNamespace(output_text='{"segments": []}'),
    SimpleNamespace(status="incomplete", output_text=""),
    SimpleNamespace(status="completed", output_text="", output=[
        SimpleNamespace(content=[SimpleNamespace(type="refusal")])
    ]),
])
def test_optional_polish_preserves_completed_batches_and_remaining_draft(bad_response):
    service, calls = _service(_valid(), bad_response)
    rows = _segments()
    log = []
    before = [(s.id, s.start, s.end, s.speaker, s.voice_profile) for s in rows]
    result = service.polish_segments(rows, log=log.append, preserve_draft_on_error=True)
    assert [s.czech_text for s in result] == [
        *[f"Nový {i}" for i in range(8)], *[f"Návrh {i}" for i in range(8, 17)]
    ]
    assert [(s.id, s.start, s.end, s.speaker, s.voice_profile) for s in result] == before
    assert len(calls) == 2
    assert any("VAROVÁNÍ" in line and "2/3" in line for line in log)


def test_required_translation_fails_clearly_without_silent_source_fallback():
    service, _ = _service(SimpleNamespace(output_text=""))
    rows = _segments(1)
    rows[0].draft_czech = rows[0].czech_text = ""
    with pytest.raises(OpenAIResponseError, match="překlad není kompletní"):
        service.polish_segments(rows)
    assert rows[0].czech_text == ""


def test_global_revision_refusal_is_atomic_and_not_retried():
    refusal = SimpleNamespace(status="completed", output_text="", output=[
        SimpleNamespace(content=[SimpleNamespace(type="refusal")])
    ])
    service, calls = _service(_valid(), refusal)
    rows = _segments()
    with pytest.raises(OpenAIResponseError, match="původní texty zůstaly zachované"):
        service.revise_full_scenario(rows, "Sjednoť terminologii.")
    assert [s.czech_text for s in rows] == [f"Návrh {i}" for i in range(17)]
    assert len(calls) == 2
