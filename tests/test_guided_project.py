from pathlib import Path
import pytest
from dubber.guided_project import save_checkpoint, load_checkpoint, scenario_digest, reading_cues, publish_outputs, ORIGINAL, READING

def test_checkpoint(tmp_path):
    video = tmp_path / "source.mp4"
    video.write_bytes(b"test")
    out = tmp_path / "Output"
    p = dict(video=str(video), output_dir=str(out), xtts_profile="TestVoice", tts_provider="moss")
    rows = [dict(id="001", start=0, end=2, source_text="Hello", czech_text="Ahoj")]
    save_checkpoint(p, rows)
    assert load_checkpoint(p)["segments"][0]["czech_text"] == "Ahoj"
    video.write_bytes(b"changed")
    assert load_checkpoint(p) is None

def test_reading_preserves_words():
    text = " ".join(["příklad"] * 30)
    cues = reading_cues([(0, 20, text)])
    assert " ".join(t.replace("\n"," ") for _,_,t in cues) == text
    assert all(len(t.splitlines()) <= 2 for _,_,t in cues)
    assert cues[0][0] == 0 and cues[-1][1] == 20

def test_publish(tmp_path):
    out = tmp_path / "Output"
    out.mkdir()
    video = out / "render.mp4"
    video.write_bytes(b"render")
    (out / ORIGINAL).write_text("en")
    (out / READING).write_text("cs")
    p = dict(video="Example.mp4", output_dir=str(out))
    with pytest.raises(ValueError):
        publish_outputs(p, {"video":str(video), "failed_segments":"1"})
    result = publish_outputs(p, {"video":str(video)})
    assert Path(result["video"]).read_bytes() == b"render"
    assert (tmp_path / "Example.en.srt").read_text() == "en"
    assert (tmp_path / "Example.cs.srt").read_text() == "cs"
    assert video.exists()


def test_review_fingerprint_survives_reload_and_detects_text_changes(tmp_path):
    video = tmp_path / "test.mp4"
    video.write_bytes(b"movie")
    params = dict(video=str(video), output_dir=str(tmp_path / "Output"),
                  xtts_profile="TestVoice", tts_provider="moss")
    rows = [dict(id="040", start=1.0, end=4.0, source_text="Hello",
                 czech_text="Ahoj.", voice_profile="", seed_variant=0)]
    save_checkpoint(params, rows, reviewed=True)
    state = load_checkpoint(params)
    assert state["reviewed_digest"] == scenario_digest(state["segments"])
    edited = state["segments"]
    edited[0]["czech_text"] = "Dobrý den."
    assert state["reviewed_digest"] != scenario_digest(edited)
    save_checkpoint(params, edited, reviewed=False)
    assert load_checkpoint(params)["reviewed_digest"] == ""


def test_legacy_checkpoint_does_not_count_as_approved(tmp_path):
    video = tmp_path / "test.mp4"
    video.write_bytes(b"movie")
    params = dict(video=str(video), output_dir=str(tmp_path / "Output"),
                  xtts_profile="TestVoice", tts_provider="moss")
    rows = [dict(id="040", start=1.0, end=2.0, source_text="Hi", czech_text="Ahoj")]
    save_checkpoint(params, rows)
    assert not load_checkpoint(params).get("reviewed_digest")
