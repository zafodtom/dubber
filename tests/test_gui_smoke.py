import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication, QScrollArea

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
    assert isinstance(window.tabs.widget(0), QScrollArea)
    assert window.table.rowCount() == 1
    assert window.table.item(0, 4).text() == "Ahoj."
    assert not hasattr(window, "tts_provider")
    assert not hasattr(window, "tts_model")
    assert window.cache_enabled.isChecked()
    assert abs(window.xtts_speed.value() - 1.08) < 0.001
    assert window.xtts_compact_pauses.isChecked()
    assert window.match_srt_duration.isChecked()
    assert not window.adapt_czech_timing.isChecked()
    assert window.loudness_match.isChecked()
    assert abs(window.loudness_offset_lu.value()) < 0.001
    assert window.queue_table.columnCount() == 6
    assert not window.queue_jobs
    assert not window.queue_start_btn.isEnabled()
    window.close()
    window.deleteLater()
    app.processEvents()
    app.quit()
