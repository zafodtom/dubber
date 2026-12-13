from pathlib import Path
import pytest
from dubber.guided_project import save_checkpoint, load_checkpoint, mark_checkpoint_digest, scenario_digest, reading_cues, publish_outputs, ORIGINAL, READING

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


def test_repeated_publication_preserves_previous_final_video(tmp_path):
    root = tmp_path / "Project"
    out = root / "Output"
    out.mkdir(parents=True)
    source = out / "new_dubbing.mp4"
    source.write_bytes(b"NEW")
    (out / ORIGINAL).write_text("new en", encoding="utf-8")
    (out / READING).write_text("new cs", encoding="utf-8")
    previous = root / "demo_CZE_DUB.mp4"
    previous.write_bytes(b"OLD")
    (root / "demo.en.srt").write_bytes(b"old en")
    (root / "demo.cs.srt").write_bytes(b"old cs")
    params = {"video": str(root / "Input" / "demo.mp4"), "output_dir": str(out)}
    result = publish_outputs(params, {"video": str(source)})
    assert previous.read_bytes() == b"NEW"
    assert result["video"] == str(previous)
    history = list((out / "history").glob("*/demo_CZE_DUB.mp4"))
    assert len(history) == 1
    assert history[0].read_bytes() == b"OLD"
    assert (history[0].parent / "demo.en.srt").read_bytes() == b"old en"


def test_project_digest_marks_survive_reviewed_script_edit(tmp_path):
    video = tmp_path / "demo.mp4"
    video.write_bytes(b"source")
    p = dict(video=str(video), output_dir=str(tmp_path / "Output"),
             xtts_profile="TestVoice", tts_provider="moss")
    old = [dict(id="000", start=0.0, end=2.0, source_text="Hello", czech_text="Ahoj")]
    save_checkpoint(p, old, reviewed=True)
    digest = scenario_digest(old)
    mark_checkpoint_digest(p, "rendered_digest", digest)
    mark_checkpoint_digest(p, "exported_digest", digest)
    new = [dict(old[0], czech_text="Dobrý den")]
    save_checkpoint(p, new, reviewed=False)
    state = load_checkpoint(p)
    assert state["rendered_digest"] == digest
    assert state["exported_digest"] == digest
    assert state["reviewed_digest"] == ""
    assert state["segments"][0]["czech_text"] == "Dobrý den"


def test_publication_lock_preserves_render_and_previous_version(tmp_path, monkeypatch):
    import dubber.guided_project as guided
    out = tmp_path / "Output"
    out.mkdir()
    new_video = out / "demo_CZ_MOSS_test_CZ_dubbed.mp4"
    new_video.write_bytes(b"NEW")
    (out / ORIGINAL).write_bytes(b"new en")
    (out / READING).write_bytes(b"new cs")
    previous = tmp_path / "demo_CZE_DUB.mp4"
    previous.write_bytes(b"OLD")
    real_replace = guided.os.replace

    def replace(src, dst):
        if Path(dst) == previous:
            raise PermissionError(13, "MP4 is open in another player", str(dst))
        return real_replace(src, dst)

    monkeypatch.setattr(guided.os, "replace", replace)
    with pytest.raises(PermissionError):
        publish_outputs(
            {"video": str(tmp_path / "Input" / "demo.mp4"), "output_dir": str(out)},
            {"video": str(new_video)},
        )
    assert previous.read_bytes() == b"OLD"
    assert new_video.read_bytes() == b"NEW"
    assert not list(tmp_path.glob("*.tmp"))
    backups = list((out / "history").glob("*/demo_CZE_DUB.mp4"))
    assert backups and backups[0].read_bytes() == b"OLD"


def test_speaker_metadata_survives_checkpoint_without_changing_old_digests(tmp_path):
    from dubber.scenario import read_scenario
    import json
    from dubber.guided_project import STATE
    video = tmp_path / "source.mp4"
    video.write_bytes(b"video")
    p = dict(video=str(video), output_dir=str(tmp_path / "Output"),
             xtts_profile="TestVoice", tts_provider="moss")
    old = [dict(id="000", start=0.0, end=2.0, source_text="Hi", czech_text="Ahoj")]
    assert scenario_digest(old) == scenario_digest([dict(old[0], speaker="")])
    new = [dict(old[0], speaker="daughter")]
    assert scenario_digest(old) != scenario_digest(new)
    save_checkpoint(p, new, reviewed=True)
    state = load_checkpoint(p)
    assert state["segments"][0]["speaker"] == "daughter"
    assert state["reviewed_digest"] == scenario_digest(new)


def test_reading_subtitles_use_vtt_time_with_existing_czech_text(tmp_path):
    from dubber.guided_project import prepare_reading
    from dubber.subtitles import parse_srt
    vtt = tmp_path / "source.en.vtt"
    vtt.write_text(
        "WEBVTT\n\n"
        "00:00:01.000 --> 00:00:03.000\nmom: Hello.\n\n"
        "00:00:03.000 --> 00:00:05.000\ndaughter: Goodbye.\n",
        encoding="utf-8"
    )
    cz = tmp_path / "old.cs.srt"
    cz.write_text(
        "1\n00:01:00,000 --> 00:01:03,000\nAhoj.\n\n"
        "2\n00:02:00,000 --> 00:02:04,000\nNa shledanou.\n",
        encoding="utf-8"
    )
    out = tmp_path / "Output"
    out.mkdir()
    prepare_reading(
        {"en_vtt": str(vtt), "en_srt": "", "cz_srt": str(cz),
         "output_dir": str(out)}, None, lambda _: None)
    produced = parse_srt(out / READING)
    assert len(produced) == 2
    assert [(c.start, c.end) for c in produced] == [(1, 3), (3, 5)]
    assert [c.text for c in produced] == ["Ahoj.", "Na shledanou."]
    original = parse_srt(out / ORIGINAL)
    assert original[0].start == 1
    assert original[0].text == "Hello."
