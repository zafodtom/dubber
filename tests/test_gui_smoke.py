import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication, QFileDialog, QScrollArea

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
    assert window.tabs.widget(0) is window.guide_tab
    assert isinstance(window.input_tab, QScrollArea)
    assert window.table.rowCount() == 1
    assert window.table.item(0, 4).text() == "Ahoj."
    assert window.tts_provider.currentData() == "xtts"
    window.tts_provider.setCurrentIndex(window.tts_provider.findData("moss"))
    assert window._params()["tts_provider"] == "moss"
    window.tts_provider.setCurrentIndex(window.tts_provider.findData("xtts"))
    assert not hasattr(window, "tts_model")
    assert window.cache_enabled.isChecked()
    assert abs(window.xtts_speed.value() - 1.08) < 0.001
    assert window.xtts_compact_pauses.isChecked()
    assert window.match_srt_duration.isChecked()
    assert window.natural_voice_mode.isChecked()
    assert window._params()["natural_voice_mode"] is True
    assert not window.adapt_czech_timing.isChecked()
    assert not window.ai_directing.isChecked()
    assert window.loudness_match.isChecked()
    assert abs(window.loudness_offset_lu.value()) < 0.001
    assert window.queue_table.columnCount() == 8
    assert hasattr(window, "en_vtt")
    assert not window.queue_jobs
    assert not window.queue_start_btn.isEnabled()
    window.close()
    window.deleteLater()
    app.processEvents()
    app.quit()



def test_queue_captures_snapshot_of_current_inputs(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("APPDATA", str(tmp_path))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    app = QApplication.instance() or QApplication([])
    window = MainWindow()

    video1 = tmp_path / "one.mp4"
    video2 = tmp_path / "two.mp4"
    cz1 = tmp_path / "one.cs.srt"
    out = tmp_path / "out"
    video1.write_bytes(b"video")
    video2.write_bytes(b"video")
    cz1.write_text("1\n00:00:00,000 --> 00:00:01,000\nAhoj.\n", encoding="utf-8")
    out.mkdir()

    if window.xtts_profile.findText("Queue Voice") < 0:
        window.xtts_profile.addItem("Queue Voice")
    window.xtts_profile.setCurrentText("Queue Voice")
    window.video.setText(str(video1))
    window.cz_srt.setText(str(cz1))
    window.en_srt.setText("")
    window.output.setText(str(out))

    window._queue_add_current()
    assert len(window.queue_jobs) == 1
    assert window.queue_jobs[0]["params"]["video"] == str(video1)
    assert window.queue_jobs[0]["params"]["xtts_profile"] == "Queue Voice"

    window.video.setText(str(video2))
    assert window.queue_jobs[0]["params"]["video"] == str(video1)
    assert window.queue_table.item(0, 0).text() == "Čeká"

    window.close()
    window.deleteLater()
    app.processEvents()
    app.quit()


def test_ai_directing_explicit_saved_preference_is_preserved(tmp_path, monkeypatch) -> None:
    import json

    monkeypatch.setenv("APPDATA", str(tmp_path))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    settings_dir = tmp_path / "Dubber"
    settings_dir.mkdir()
    (settings_dir / "settings.json").write_text(
        json.dumps({"ai_directing": True}), encoding="utf-8"
    )
    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    assert window.ai_directing.isChecked()
    window.close()
    window.deleteLater()
    app.processEvents()
    app.quit()


def test_imported_scenario_can_render_without_translation(tmp_path, monkeypatch) -> None:
    from dubber.scenario import write_scenario

    monkeypatch.setenv("APPDATA", str(tmp_path))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    video = tmp_path / "source.mp4"
    video.write_bytes(b"video")
    scenario_path = tmp_path / "script.json"
    write_scenario(scenario_path, str(video), [{
        "id": "001", "start": 0.0, "end": 2.0,
        "source_text": "Hi", "czech_text": "Ahoj",
        "draft_czech": "Ahoj",
    }])
    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    window.en_vtt.setText("old.vtt")
    window.adapt_czech_timing.setChecked(True)
    monkeypatch.setattr(
        QFileDialog, "getOpenFileName",
        lambda *args, **kwargs: (str(scenario_path), "json")
    )
    window._load_scenario()
    assert window.video.text() == str(video)
    assert window.table.item(0, 4).text() == "Ahoj"
    assert not window.en_vtt.text()
    assert not window.adapt_czech_timing.isChecked()
    assert not window._params()["en_srt"]
    assert window._table_to_segments()[0]["czech_text"] == "Ahoj"
    dispatched = []
    monkeypatch.setattr(window, "_validate", lambda mode: True)
    monkeypatch.setattr(window, "_save_settings", lambda: None)
    monkeypatch.setattr(
        window, "_start_worker",
        lambda mode, *args, **kwargs: dispatched.append(mode),
    )
    window._start("full")
    assert dispatched == ["render"]  # Never silently retranslate an imported script.
    window.close()
    window.deleteLater()
    app.processEvents()
    app.quit()


def test_file_row_places_browse_button_before_textbox():
    from dubber.gui import FileRow
    app = QApplication.instance() or QApplication([])
    row = FileRow("file", "Text (*.txt)")
    assert row.layout().itemAt(0).widget().text() == "…"
    assert row.layout().itemAt(1).widget() is row.edit



def test_single_regeneration_uses_dedicated_worker_mode(tmp_path, monkeypatch):
    monkeypatch.setenv("APPDATA", str(tmp_path))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    window._fill_table([{
        "id": "040", "start": 2.0, "end": 4.0,
        "source_text": "Original.", "czech_text": "Přeložená replika.",
        "seed_variant": 2, "audio_duration": 1.0,
        "cache_key": "existing-cache",
    }])
    window.table.selectRow(0)
    monkeypatch.setattr(window, "_validate", lambda mode: True)
    monkeypatch.setattr(window, "_save_settings", lambda: None)
    started = []
    monkeypatch.setattr(
        window, "_start_worker",
        lambda mode, params, **kwargs: started.append((mode, kwargs)),
    )
    window._regenerate_selected()

    assert len(started) == 1
    assert started[0][0] == "regenerate"
    assert started[0][1]["force_segment_ids"] == {"040"}
    assert started[0][1]["segments"][0]["seed_variant"] == 3
    window.close()
    window.deleteLater()
    app.processEvents()
    app.quit()



def test_installed_updater_preserves_open_scenario_before_launch(tmp_path, monkeypatch):
    import json
    from PySide6.QtWidgets import QMessageBox
    import dubber.gui as gui

    monkeypatch.setenv("APPDATA", str(tmp_path))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    window.video.setText(str(tmp_path / "source.mp4"))
    window._fill_table([{
        "id": "040", "start": 2.0, "end": 4.0,
        "source_text": "Original.", "draft_czech": "Původní.",
        "czech_text": "Opravená replika.", "seed_variant": 3,
    }])
    window._downloaded_update = str(tmp_path / "DUBBER_Setup_0.3.6-dev.4.exe")
    launched = []
    monkeypatch.setattr(gui.sys, "frozen", True, raising=False)
    monkeypatch.setattr(QMessageBox, "question", lambda *args, **kw: QMessageBox.StandardButton.Yes)
    monkeypatch.setattr(gui.subprocess, "Popen", lambda *args, **kwargs: launched.append(args[0]))
    window._install_downloaded_update()

    recovery = list((tmp_path / "Dubber").glob("update-recovery-*.json"))
    assert len(recovery) == 1
    snapshot = json.loads(recovery[0].read_text(encoding="utf-8"))
    assert snapshot["segments"][0]["czech_text"] == "Opravená replika."
    assert snapshot["segments"][0]["seed_variant"] == 3
    assert launched == [[str(tmp_path / "DUBBER_Setup_0.3.6-dev.4.exe")]]
    window.deleteLater()
    app.processEvents()
    app.quit()



def test_updater_offers_install_after_verified_download_even_if_finished_first(tmp_path, monkeypatch):
    import dubber.gui as gui

    monkeypatch.setenv("APPDATA", str(tmp_path))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    window._update_thread = None
    window._update_download_active = True
    install_offers = []
    scheduled = []
    monkeypatch.setattr(window, "_install_downloaded_update", lambda: install_offers.append(True))
    monkeypatch.setattr(gui.QTimer, "singleShot", lambda delay, callback: scheduled.append(callback))
    path = str(tmp_path / "DUBBER_Setup_0.3.6-dev.45.exe")
    window._update_downloaded(path)
    assert window._downloaded_update == path
    assert len(scheduled) == 1
    scheduled[0]()
    assert install_offers == [True]
    window.close()
    window.deleteLater()
    app.processEvents()
    app.quit()


def test_updater_reports_download_error_even_if_automatic_check_silent(tmp_path, monkeypatch):
    import dubber.gui as gui
    from PySide6.QtWidgets import QMessageBox

    monkeypatch.setenv("APPDATA", str(tmp_path))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    window._update_download_active = True
    window._update_silent = True
    warnings = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: warnings.append(args[2]))
    window._update_error("Network failure")
    assert warnings and "Network failure" in warnings[0]
    assert window.status.text() == "Aktualizace selhala."
    window.close()
    window.deleteLater()
    app.processEvents()
    app.quit()


def test_guided_script_requires_review_before_cloud_export(tmp_path, monkeypatch):
    from PySide6.QtWidgets import QMessageBox
    import dubber.gui as gui
    from dubber.guided_project import scenario_digest, load_checkpoint

    monkeypatch.setenv("APPDATA", str(tmp_path))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    video = tmp_path / "source.mp4"
    video.write_bytes(b"video")
    p = {
        "video": str(video),
        "output_dir": str(tmp_path / "Output"),
        "xtts_profile": "TestVoice",
        "tts_provider": "moss",
    }
    window.video.setText(str(video))
    window.output.setText(p["output_dir"])
    window._fill_table([{
        "id": "040", "start": 1.0, "end": 4.0,
        "source_text": "The original sentence.",
        "czech_text": "První český text.",
        "locked_text": True,
    }])
    window._guide_ready = True
    window._guide_input_snapshot = gui.input_identity(p)
    monkeypatch.setattr(window, "_guide_params", lambda: p)
    monkeypatch.setattr(window, "_cloud_context", lambda: ())
    summaries = []
    monkeypatch.setattr(gui, "export_job", lambda *args: summaries.append(
        window._table_to_segments()[0]["czech_text"]) or {"exported": 1, "skipped": 0})
    monkeypatch.setattr(window, "_on_job_ready", lambda summary: None)
    window._guide_reading_ready = True
    warnings = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: warnings.append(args[2]))
    monkeypatch.setattr(QMessageBox, "question", lambda *args, **kwargs: QMessageBox.StandardButton.Yes)

    try:
        window._guide_export()
        assert False, "Unreviewed script must not be sent to Kaggle"
    except ValueError as exc:
        assert "potvrzen" in str(exc)

    window._guide_open_review()
    assert window.tabs.currentIndex() == 1
    assert "The original sentence" in window.scenario_source.toPlainText()
    window.table.item(0, 4).setText("Opravený český text.")
    assert window.segments[0]["locked_text"] is False
    window._guide_approve_and_export()
    assert not warnings
    assert summaries == ["Opravený český text."]
    assert load_checkpoint(p)["reviewed_digest"] == scenario_digest(window._table_to_segments())

    window.table.item(0, 4).setText("Ještě jiný text.")
    assert window._guide_review_digest == ""
    try:
        window._guide_export()
        assert False, "Editing approved line must block stale export"
    except ValueError as exc:
        assert "potvrzen" in str(exc)
    window.close()
    window.deleteLater()
    app.processEvents()
    app.quit()


def test_updater_starts_download_on_first_confirmation_after_check_thread_finishes(tmp_path, monkeypatch):
    """Regression: a modal dialog during result signal used to strand pending downloads."""
    import dubber.gui as gui
    from PySide6.QtWidgets import QMessageBox

    monkeypatch.setenv("APPDATA", str(tmp_path))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    window._update_silent = False
    window._update_download_active = False
    events = []

    class FinishedCheckThread:
        def deleteLater(self):
            events.append("released")

    window._update_thread = FinishedCheckThread()
    monkeypatch.setattr(gui.QTimer, "singleShot",
                        lambda delay, callback: events.append(("scheduled", callback)))
    monkeypatch.setattr(QMessageBox, "question",
                        lambda *args, **kwargs: events.append("confirmed") or QMessageBox.StandardButton.Yes)
    monkeypatch.setattr(window, "_update_start_download",
                        lambda update: events.append(("download", update["version"])))
    update = dict(version="0.3.6-dev.48", prerelease=True, size=160 * 1024**2,
                  name="DUBBER_Setup_0.3.6-dev.48.exe")
    window._update_found(update)
    assert events == []  # no modal prompt while check thread still owns its result
    window._update_done()
    assert events[0] == "released"
    assert events[1][0] == "scheduled"
    assert window._update_thread is None
    events[1][1]()
    assert events[2:] == ["confirmed", ("download", "0.3.6-dev.48")]
    assert window._offered_update is None
    window.close()
    window.deleteLater()
    app.processEvents()
    app.quit()


def test_scenario_editor_updates_selected_czech_line_and_supports_column_resize(tmp_path, monkeypatch):
    from PySide6.QtWidgets import QHeaderView
    monkeypatch.setenv("APPDATA", str(tmp_path))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    window._fill_table([
        {"id": "000", "start": 0.0, "end": 2.0,
         "source_text": "The original first sentence.",
         "czech_text": "Původní překlad.", "locked_text": True},
        {"id": "001", "start": 2.5, "end": 5.0,
         "source_text": "The second sentence.",
         "czech_text": "Druhá věta."},
    ])

    header = window.table.horizontalHeader()
    assert header.sectionResizeMode(4) == QHeaderView.ResizeMode.Interactive
    width = window.table.columnWidth(4)
    window.table.setColumnWidth(4, width + 55)
    assert window.table.columnWidth(4) == width + 55

    window.table.setCurrentCell(0, 4)
    assert window.scenario_source.toPlainText() == "The original first sentence."
    assert window.scenario_czech.toPlainText() == "Původní překlad."
    window.scenario_czech.setPlainText("Nová česká věta.\\nDruhý řádek.")
    assert window.table.item(0, 4).text() == "Nová česká věta.\\nDruhý řádek."
    assert window._table_to_segments()[0]["czech_text"] == "Nová česká věta.\\nDruhý řádek."
    assert window.segments[0]["locked_text"] is False
    window.table.setCurrentCell(1, 4)
    assert window.scenario_czech.toPlainText() == "Druhá věta."
    assert window.scenario_source.toPlainText() == "The second sentence."
    assert window.table.item(0, 4).text().startswith("Nová česká")

    # Editing directly in the table stays in sync with the larger editor.
    window.table.item(1, 4).setText("Změněná druhá věta.")
    assert window.scenario_czech.toPlainText() == "Změněná druhá věta."
    window.close()
    window.deleteLater()
    app.processEvents()
    app.quit()


def test_video_review_can_mark_and_reopen_issues_without_modifying_scenario(tmp_path, monkeypatch):
    from dubber.review import load_review
    from PySide6.QtMultimedia import QMediaPlayer

    monkeypatch.setenv("APPDATA", str(tmp_path))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    window._fill_table([
        {"id": "040", "start": 2.0, "end": 4.5,
         "source_text": "The original.", "czech_text": "Původní překlad."},
        {"id": "041", "start": 4.7, "end": 6.3,
         "source_text": "Second.", "czech_text": "Druhá věta."},
    ])
    video = tmp_path / "test_dubbed.mp4"
    video.write_bytes(b"fake video; only persistence and UI routing are under test")
    original_text = window.table.item(0, 4).text()
    assert window._review_open_video(str(video))
    window.review_segment.setCurrentIndex(0)
    window.review_type.setCurrentIndex(window.review_type.findData("pronunciation"))
    window.review_note.setPlainText("Zde je špatná výslovnost.")
    window._review_save_issue()
    assert load_review(video)["040"]["type"] == "pronunciation"
    assert window.review_issues.rowCount() == 1
    assert window.table.item(0, 4).text() == original_text
    assert window.review_player.source().isLocalFile()

    # Persist across re-opening the identical output video.
    assert window._review_open_video(str(video))
    assert "špatná výslovnost" in window.review_note.toPlainText()
    window._review_edit_script()
    assert window.tabs.currentIndex() == 1
    assert window.table.currentRow() == 0
    assert window.scenario_czech.toPlainText() == original_text
    window._review_remove_issue()
    assert load_review(video) == {}
    window.review_player.stop()
    window.review_player.setSource(window.review_player.source().__class__())
    window.close()
    window.deleteLater()
    app.processEvents()
    app.quit()


def test_video_review_selects_relevant_segment_from_playback_position(tmp_path, monkeypatch):
    monkeypatch.setenv("APPDATA", str(tmp_path))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    window._fill_table([
        {"id": "000", "start": 0.0, "end": 2.0,
         "source_text": "One", "czech_text": "Jedna"},
        {"id": "001", "start": 2.5, "end": 4.0,
         "source_text": "Two", "czech_text": "Dvě"},
    ])
    monkeypatch.setattr(window.review_player, "position", lambda: 3000)
    monkeypatch.setattr(window.review_player, "setPosition", lambda value: None)
    window._review_select_current()
    assert window.review_segment.currentData() == "001"
    window.close()
    window.deleteLater()
    app.processEvents()
    app.quit()


def test_review_notes_autosave_on_switch_and_close(tmp_path, monkeypatch):
    from dubber.review import load_review, review_path
    monkeypatch.setenv("APPDATA", str(tmp_path))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    window._fill_table([
        {"id": "000", "start": 0.0, "end": 2.0, "source_text": "One", "czech_text": "Jedna"},
        {"id": "001", "start": 2.0, "end": 4.0, "source_text": "Two", "czech_text": "Dvě"},
    ])
    video = tmp_path / "final.mp4"
    video.write_bytes(b"mp4")
    assert window._review_open_video(str(video))
    window.review_segment.setCurrentIndex(0)
    window.review_note.setPlainText("Zde chybná výslovnost.")
    window.review_segment.setCurrentIndex(1)  # saves previous line
    assert load_review(video)["000"]["note"] == "Zde chybná výslovnost."
    window.review_note.setPlainText("Špatné časování.")
    window.review_type.setCurrentIndex(window.review_type.findData("timing"))
    window.close()  # flushes second line even without pressing Save
    assert load_review(video)["001"]["type"] == "timing"
    assert review_path(video).is_file()
    assert str(review_path(video)) in window.review_saved_path.text()
    window.deleteLater()
    app.processEvents()
    app.quit()


def test_video_review_audio_tracks_are_labelled_in_actual_order(tmp_path, monkeypatch):
    monkeypatch.setenv("APPDATA", str(tmp_path))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    # Do not require a multimedia decoder in this UI-only regression.
    monkeypatch.setattr(window.review_player, "audioTracks", lambda: [{}, {}, {}])
    monkeypatch.setattr(window.review_player, "activeAudioTrack", lambda: 0)
    window._review_update_tracks()
    assert [window.review_tracks.itemText(i) for i in range(3)] == [
        "1. Český mix", "2. Originál", "3. Český dabing",
    ]
    window.close()
    window.deleteLater()
    app.processEvents()
    app.quit()


def test_open_project_folder_restores_scenario_and_finished_video(tmp_path, monkeypatch):
    from dubber.guided_project import save_checkpoint
    from dubber.review import save_review
    monkeypatch.setenv("APPDATA", str(tmp_path / "settings"))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "settings"))
    app = QApplication.instance() or QApplication([])
    root = tmp_path / "DubProject"
    inp = root / "Input"
    out = root / "Output"
    inp.mkdir(parents=True)
    out.mkdir()
    video = inp / "demo.mp4"
    video.write_bytes(b"video")
    en = inp / "demo.en.srt"
    en.write_text("test", encoding="utf-8")
    params = {
        "video": str(video),
        "en_srt": str(en),
        "output_dir": str(out),
        "xtts_profile": "TestVoice", "tts_provider": "moss",
    }
    save_checkpoint(params, [
        {"id": "000", "start": 0, "end": 2,
         "source_text": "Hello!", "czech_text": "Ahoj!"},
    ], reviewed=True)
    finished = root / "demo_CZE_DUB.mp4"
    finished.write_bytes(b"finished")
    save_review(finished, {
        "000": {"type": "pronunciation", "note": "Vysloveno špatně", "position_ms": 700},
    })
    window = MainWindow()
    assert window._apply_project_folder(str(root))
    assert window.table.rowCount() == 1
    assert window.table.item(0, 4).text() == "Ahoj!"
    assert window._review_video_path == str(finished.resolve())
    assert window.review_issues.rowCount() == 1
    assert window.review_note.toPlainText() == "Vysloveno špatně"
    assert window._guide_ready is True
    window.close()
    window.deleteLater()
    app.processEvents()
    app.quit()


def test_wizard_is_default_and_technical_controls_are_contextual(tmp_path, monkeypatch):
    monkeypatch.setenv("APPDATA", str(tmp_path))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    assert window.tabs.currentWidget() is window.guide_tab
    assert window.tabs.isTabVisible(0)  # Wizard is first
    assert window.tabs.isTabVisible(1)  # Czech scenario
    assert window.tabs.isTabVisible(2)  # Video review
    assert window.tabs.isTabVisible(3)  # Progress always visible
    assert not window.tabs.isTabVisible(4)  # advanced settings
    assert not window.tabs.isTabVisible(5)  # queue
    assert window.tabs.isTabVisible(window.tabs.indexOf(window.review_tab))
    assert window.scenario_advanced_actions.isHidden()
    # The manual rendering controls live in the advanced inputs page,
    # not in a permanent footer shared by every wizard page.
    assert window.prepare_btn.parentWidget() is not window.centralWidget()
    assert window._wizard_stage() == "project"
    assert window.wizard_next_btn.text().startswith("Otevřít projekt")
    window._wizard_open_advanced()
    assert window.tabs.isTabVisible(4)
    assert not window.scenario_advanced_actions.isHidden()
    window.tabs.setCurrentWidget(window.script_tab)
    assert not window.scenario_advanced_actions.isHidden()
    window._wizard_open_advanced()
    assert not window.tabs.isTabVisible(4)
    assert window.tabs.isTabVisible(3)
    assert window.tabs.currentWidget() is window.guide_tab
    window.close()
    window.deleteLater()
    app.processEvents()
    app.quit()


def test_wizard_continue_routes_to_scenario_review_without_old_footer(tmp_path, monkeypatch):
    monkeypatch.setenv("APPDATA", str(tmp_path))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    source = tmp_path / "source.mp4"
    source.write_bytes(b"video")
    window.video.setText(str(source))
    window._fill_table([{
        "id": "000", "start": 0.0, "end": 2.0,
        "source_text": "Hello", "czech_text": "Ahoj.",
    }])
    window._guide_ready = True
    assert window._wizard_stage() == "review"
    window._wizard_continue()
    assert window.tabs.currentWidget() is window.script_tab
    assert not window.scenario_continue.isHidden()
    assert not window.scenario_advanced_actions.isVisible()
    window.close()
    window.deleteLater()
    app.processEvents()
    app.quit()


def test_review_inline_czech_edit_marks_only_scenario_dirty(tmp_path, monkeypatch):
    from dubber.guided_project import scenario_digest
    monkeypatch.setenv("APPDATA", str(tmp_path))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    window._fill_table([{"id": "000", "start": 0.0, "end": 2.0,
                         "source_text": "Original", "czech_text": "Původní."}])
    video = tmp_path / "source.mp4"
    video.write_bytes(b"mp4")
    assert window._review_open_video(str(video))
    digest = scenario_digest(window._table_to_segments())
    window._guide_rendered_digest = digest
    window._guide_review_digest = digest
    window.review_segment.setCurrentIndex(0)
    window.review_czech.setPlainText("Nová opravená věta.")
    assert window.table.item(0, 4).text() == "Nová opravená věta."
    assert window._guide_review_digest == ""
    window.video.setText(str(video))
    assert window._wizard_stage() == "review"
    window.close()
    window.deleteLater()
    app.processEvents()
    app.quit()


def test_completed_video_allows_partial_repair_after_script_review(tmp_path, monkeypatch):
    from dubber.guided_project import scenario_digest
    monkeypatch.setenv("APPDATA", str(tmp_path))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    original = tmp_path / "original.mp4"
    rendered = tmp_path / "dubbed.mp4"
    original.write_bytes(b"source")
    rendered.write_bytes(b"render")
    window.video.setText(str(original))
    window._fill_table([{"id": "000", "start": 1.0, "end": 4.0,
                         "source_text": "Hello", "czech_text": "Ahoj."}])
    assert window._review_open_video(str(rendered))
    old_digest = scenario_digest(window._table_to_segments())
    window._guide_rendered_digest = old_digest
    window._guide_review_digest = old_digest
    window._guide_exported_digest = old_digest
    assert window._wizard_stage() == "video"
    window.table.item(0, 4).setText("Dobrý den.")
    assert window._wizard_stage() == "review"
    changed = scenario_digest(window._table_to_segments())
    window._guide_review_digest = changed
    assert window._wizard_stage() == "export"
    window._guide_exported_digest = changed
    assert window._wizard_stage() == "export" or window._wizard_stage() == "import"
    window.close()
    window.deleteLater()
    app.processEvents()
    app.quit()


def test_rebuild_releases_media_source_before_worker_publish(tmp_path, monkeypatch):
    from PySide6.QtCore import QUrl
    from dubber.review import load_review
    monkeypatch.setenv("APPDATA", str(tmp_path))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    window._fill_table([{"id": "000", "start": 0.0, "end": 2.0,
                         "source_text": "Hello", "czech_text": "Ahoj"}])
    video = tmp_path / "existing_CZE_DUB.mp4"
    video.write_bytes(b"mp4")
    assert window._review_open_video(str(video))
    window.review_segment.setCurrentIndex(0)
    window.review_note.setPlainText("Opravit výslovnost")
    assert window.review_player.source().isLocalFile()

    assert window._release_video_for_publish() is True
    assert window.review_player.source().isEmpty()
    assert load_review(video)["000"]["note"] == "Opravit výslovnost"
    assert window._review_video_path == str(video.resolve())
    assert window._review_open_video(str(video))
    assert window.review_player.source().isLocalFile()
    window.review_player.stop()
    window.review_player.setSource(QUrl())
    window.close()
    window.deleteLater()
    app.processEvents()
    app.quit()


def test_descript_speaker_selection_is_editable_and_persisted(tmp_path, monkeypatch):
    from dubber.guided_project import scenario_digest
    monkeypatch.setenv("APPDATA", str(tmp_path))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    window._fill_table([
        {"id": "000", "start": 1.0, "end": 2.0, "source_text": "Hi",
         "czech_text": "Ahoj.", "speaker": "mom"},
        {"id": "001", "start": 2.0, "end": 3.0, "source_text": "Hello",
         "czech_text": "Nazdar.", "speaker": "daughter"},
    ])
    assert window.table.columnCount() == 9
    assert window.table.cellWidget(0, 6).currentData() == "mom"
    assert window.table.cellWidget(1, 6).currentData() == "daughter"
    # No hidden QTableWidgetItem may be painted behind the combo box.
    assert window.table.item(0, 6) is None
    assert window.table.item(1, 6) is None
    assert window.table.cellWidget(1, 6).findData("mom") >= 0
    before = scenario_digest(window._table_to_segments())
    window.table.cellWidget(1, 6).setCurrentIndex(
        window.table.cellWidget(1, 6).findData("mom")
    )
    rows = window._table_to_segments()
    assert [row["speaker"] for row in rows] == ["mom", "mom"]
    assert before != scenario_digest(rows)
    window.close()
    window.deleteLater()
    app.processEvents()
    app.quit()


def test_wizard_ai_polish_checkbox_has_explicit_default(tmp_path, monkeypatch):
    monkeypatch.setenv("APPDATA", str(tmp_path))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    assert window.guide_ai_polish.isChecked() is False
    assert window._params()["ai_polish_translation"] is False
    window.guide_ai_polish.setChecked(True)
    assert window._params()["ai_polish_translation"] is True
    assert window.scenario_ai_revise_btn.text().startswith("Přepracovat")
    window.close()
    window.deleteLater()
    app.processEvents()
    app.quit()
