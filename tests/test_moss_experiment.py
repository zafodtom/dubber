"""Tests for the isolated MOSS experiment; no model dependencies needed."""

import importlib.util
import json
from pathlib import Path

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "tools" / "moss_tts_experiment.py"
SPEC = importlib.util.spec_from_file_location("moss_tts_experiment", SCRIPT)
moss = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(moss)


def _scenario(tmp_path):
    path = tmp_path / "scenario.json"
    path.write_text(json.dumps({
        "format": "dubber-czech-scenario",
        "version": 1,
        "segments": [
            {"id": "000", "start": 0, "end": 2.4, "czech_text": "Dobrý den."},
            {"id": "001", "start": 3, "end": 4, "czech_text": "Jak se máte?"},
        ],
    }), encoding="utf-8")
    return path


def test_selects_limited_segments_without_translating(tmp_path):
    rows = moss.load_segments(_scenario(tmp_path), set(), 1)
    assert rows == [{"id": "000", "text": "Dobrý den.", "seconds": 2.4}]


def test_exact_selection_and_validation(tmp_path):
    rows = moss.load_segments(_scenario(tmp_path), {"001"}, 3)
    assert rows[0]["text"] == "Jak se máte?"
    with pytest.raises(ValueError, match="Nenalezená"):
        moss.load_segments(_scenario(tmp_path), {"999"}, 3)


def test_duration_token_count_is_explicit_opt_in():
    assert moss.frame_count(2.0) == 25
    assert moss.build_parser().parse_args(["--scenario", "test.json"]).duration_control is False


def test_dry_run_does_not_import_model_or_write_audio(tmp_path, capsys):
    scenario = _scenario(tmp_path)
    destination = tmp_path / "audio"
    args = moss.build_parser().parse_args([
        "--scenario", str(scenario), "--output", str(destination), "--dry-run",
    ])
    moss.run(args)
    assert not destination.exists()
    assert "Model nebyl načten" in capsys.readouterr().out
