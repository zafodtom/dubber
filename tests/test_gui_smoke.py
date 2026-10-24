import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from dubber.gui import MainWindow


def test_main_window_and_script_table(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("APPDATA", str(tmp_path))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    window._fill_table([
        {
            "id": "000",
            "start": 1.0,
            "end": 4.0,
            "source_text": "Hello.",
            "draft_czech": "Ahoj.",
            "czech_text": "Ahoj.",
            "delivery": "Natural.",
            "audio_path": "",
            "audio_duration": 0.0,
            "speed": 1.0,
        }
    ])
    assert window.table.rowCount() == 1
    assert window.table.item(0, 4).text() == "Ahoj."
    assert window.tts_provider.currentData() == "openai"
    assert window.tts_model.currentText() == "gpt-realtime-2.1-mini"
    assert window.timing_mode.currentData() == "adaptive"
    assert window.verify_tts_text.isChecked()
    assert window.fallback_on_mismatch.isChecked()
    assert window.fallback_provider.currentData() == "legacy_openai"
    assert window.cache_enabled.isChecked()
    assert abs(window.xtts_speed.value() - 1.08) < 0.001
    assert window.xtts_compact_pauses.isChecked()
    assert window.match_srt_duration.isChecked()
    assert window.loudness_match.isChecked()
    assert abs(window.loudness_offset_lu.value()) < 0.001
    assert window.mixed_output.isChecked()
    assert window.fallback_tts_model.currentText() == "gpt-4o-mini-tts-2025-12-15"
    window.close()
    window.deleteLater()
    app.processEvents()
    app.quit()
