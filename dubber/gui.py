from __future__ import annotations

import json
import os
import re
import tempfile
import threading
import time
from datetime import datetime, timedelta
import traceback
import shutil
import uuid
import webbrowser
import sys
import subprocess
from dataclasses import asdict
from pathlib import Path

import keyring
from PySide6.QtCore import QObject, QThread, QTimer, Qt, QUrl, Signal, Slot
from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer
from PySide6.QtMultimediaWidgets import QVideoWidget
from PySide6.QtWidgets import (
    QAbstractItemView, QApplication, QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFileDialog, QFormLayout,
    QHBoxLayout, QHeaderView, QInputDialog, QLabel, QLineEdit, QMainWindow,
    QMessageBox, QPlainTextEdit, QProgressBar, QProgressDialog, QPushButton, QScrollArea, QSlider, QSpinBox, QTableWidget,
    QTableWidgetItem, QTabWidget, QVBoxLayout, QWidget,
)

from . import __version__
from .models import DubbingSegment, seconds_to_ts
from .scenario import read_scenario, write_scenario
from .review import ISSUE_TYPES, load_review, save_review, review_path
from .voice_matching import match_project_voice
from .project_layout import discover_project, find_rendered_video, find_rendered_project
from .guided_project import save_checkpoint, load_checkpoint, mark_checkpoint_digest, prepare_reading, publish_outputs, input_identity, scenario_digest, READING, ORIGINAL
from .voice_clip import VoiceClipDialog, extract_voice_clip
from .updater import check_update, download_update
from .pipeline import DubberPipeline
from .tts_provider import GenerationCancelled
from .moss import MossSession
from .cloud import export_job, import_result
from .tts_cache import TTSCache
from .xtts import (
    MODEL_DOWNLOAD_GB,
    XttsManager,
    XttsProfileStore,
    XttsSession,
    XttsVoiceProfile,
    default_xtts_home,
    prepare_reference_wav,
)

APP_NAME = "Dubber"
KEYRING_SERVICE = "Dubber OpenAI API"
KEYRING_USER = "default"


def settings_path() -> Path:
    base = Path(os.getenv("APPDATA") or (Path.home() / ".config")) / APP_NAME
    base.mkdir(parents=True, exist_ok=True)
    return base / "settings.json"


class Worker(QObject):
    log = Signal(str)
    progress = Signal(int)
    prepared = Signal(object, str)
    job_ready = Signal(object)
    reading_progress = Signal(str)
    segments_updated = Signal(object)
    finished = Signal(object)
    failed = Signal(str)
    cancelled = Signal(str)
    done = Signal()

    def __init__(
        self,
        mode: str,
        params: dict,
        segments: list[dict] | None = None,
        voice_instruction: str = "",
        force_segment_ids: set[str] | None = None,
    ) -> None:
        super().__init__()
        self.mode = mode
        self.params = params
        self.segment_dicts = segments or []
        self.voice_instruction = voice_instruction
        self.force_segment_ids = set(force_segment_ids or set())
        self.cancel_event = threading.Event()

    @Slot()
    def cancel(self) -> None:
        self.cancel_event.set()
        self.log.emit("Požadavek na přerušení přijat; dokončené segmenty zůstanou v cache.")

    def _reading_log(self, text):
        if self.cancel_event.is_set():
            raise GenerationCancelled("Překlad titulků přerušen.")
        self.log.emit(text)
        self.reading_progress.emit(text)

    @Slot()
    def run(self) -> None:
        segments: list[DubbingSegment] = []
        timed_video = self.mode in {"full", "render", "rebuild", "regenerate"}
        started_at = datetime.now().astimezone() if timed_video else None
        start_clock = time.monotonic() if timed_video else None
        if started_at is not None:
            self.log.emit(
                f"Video {Path(self.params['video']).name}: začátek zpracování "
                f"{started_at:%Y-%m-%d %H:%M:%S}"
            )
        try:
            p = self.params

            if self.mode == "xtts_status":
                status = XttsManager(p["xtts_home"], log=self.log.emit).status()
                self.finished.emit({"utility": "xtts_status", **asdict(status)})
                return

            if self.mode == "xtts_install":
                self.log.emit(
                    f"Instaluji XTTS-v2. Model má přibližně {MODEL_DOWNLOAD_GB:.1f} GB; "
                    "první instalace může stáhnout i velké PyTorch závislosti."
                )
                status = XttsManager(p["xtts_home"], log=self.log.emit).install(
                    accept_cpml=p["xtts_accept_cpml"],
                    device=p["xtts_device"],
                )
                self.finished.emit({"utility": "xtts_install", **asdict(status)})
                return

            if self.mode == "xtts_test":
                profiles = XttsProfileStore().available()
                test_name = "dubber_moss_voice_test.wav" if p.get("tts_provider") == "moss" else "dubber_xtts_voice_test.wav"
                output = Path(tempfile.gettempdir()) / test_name
                if p.get("tts_provider") == "moss":
                    session_factory = MossSession(
                        profiles=profiles, default_profile=p["xtts_profile"],
                        log=self.log.emit, cancel=self.cancel_event.is_set)
                else:
                    session_factory = XttsSession(
                        home=p["xtts_home"], device=p["xtts_device"],
                        profiles=profiles, default_profile=p["xtts_profile"],
                        log=self.log.emit, cancel=self.cancel_event.is_set)
                with session_factory as session:
                    take = session.synthesize(
                        "Toto je test lokálního českého hlasu v aplikaci Dubber.",
                        output,
                        target_seconds=4.0,
                        voice_profile=p["xtts_profile"],
                        speed=p["xtts_speed"],
                    )
                self.finished.emit({
                    "utility": "xtts_test",
                    "test_wav": str(output),
                    "device": take.device,
                    "generation_seconds": take.generation_seconds,
                })
                return

            pipe = DubberPipeline(
                api_key=p["api_key"],
                text_model=p["text_model"],
                xtts_home=p["xtts_home"],
                xtts_device=p["xtts_device"],
                xtts_default_profile=p["xtts_profile"],
                tts_provider=p.get("tts_provider", "xtts"),
                xtts_speed=p["xtts_speed"],
                xtts_compact_pauses=p["xtts_compact_pauses"],
                match_srt_duration=p["match_srt_duration"],
                natural_voice_mode=p.get("natural_voice_mode", True),
                adapt_czech_timing=p["adapt_czech_timing"],
                ai_directing=p.get("ai_directing", False),
                loudness_match=p["loudness_match"],
                loudness_offset_lu=p["loudness_offset_lu"],
                max_tempo_factor=p["max_tempo_factor"],
                cache_enabled=p["cache_enabled"],
                force_segment_ids=self.force_segment_ids,
                cancel=self.cancel_event.is_set,
                log=self.log.emit,
                progress=self.progress.emit,
            )

            if self.mode == "rewrite_all":
                if pipe.ai is None:
                    raise ValueError("Hromadná AI revize vyžaduje OpenAI API klíč.")
                updated = pipe.ai.revise_full_scenario(
                    [DubbingSegment(**item) for item in self.segment_dicts],
                    p["global_review_instruction"], log=self._reading_log,
                    checkpoint=Path(p["output_dir"])/"ai_revision_checkpoint.json",
                    check_cancel=pipe._check_cancel,
                )
                if self.cancel_event.is_set():
                    raise GenerationCancelled("AI revize byla přerušena.")
                self.segments_updated.emit([asdict(seg) for seg in updated])
                self.finished.emit({"utility": "scenario_ai_revised"})
                return

            if self.mode == "reading":
                prepare_reading(p, pipe.ai, self._reading_log)
                self.finished.emit({"utility": "reading_ready"})
                return

            if self.mode in {"prepare", "full"}:
                segments, instruction = pipe.prepare(
                    p["en_srt"],
                    p.get("cz_srt") or None,
                    p.get("transcript_en") or None,
                    p.get("transcript_cz") or None,
                    en_vtt=p.get("en_vtt") or None,
                    ai_polish_translation=bool(p.get("ai_polish_translation", False)),
                    alignment_method=p.get("alignment_method", "local"),
                    output_dir=p.get("output_dir") or None,
                    group_short_vtt_units=bool(p.get("group_short_vtt_units", False)),
                    ai_speech_structure=bool(p.get("ai_speech_structure", False)),
                )
                if self.mode == "prepare":
                    if p.get("guided"):
                        # The user must review/edit the translated lines BEFORE
                        # a cloud job containing those lines can be generated.
                        save_checkpoint(p, [asdict(s) for s in segments])
                        out = Path(p["output_dir"])
                        for name in (READING, ORIGINAL):
                            (out / name).unlink(missing_ok=True)
                        self.prepared.emit([asdict(s) for s in segments], instruction)
                        self.finished.emit({"utility": "scenario_review_ready"})
                    else:
                        self.prepared.emit([asdict(s) for s in segments], instruction)
                    return
                limit = int(p.get("segment_limit") or 0)
                if limit > 0:
                    segments = segments[:limit]
                    self.log.emit(f"Testovací dabing: prvních {len(segments)} titulků.")
                self.prepared.emit([asdict(s) for s in segments], instruction)
            else:
                segments = [DubbingSegment(**d) for d in self.segment_dicts]
                instruction = self.voice_instruction

            if self.mode == "repair":
                summary = pipe.repair_moss_timing(segments)
                self.segments_updated.emit([asdict(s) for s in segments])
                self.finished.emit({"utility": "timing_repair", **summary})
                return

            if self.mode in {"render", "rebuild"} and int(p.get("segment_limit") or 0) > 0:
                segments = segments[:int(p["segment_limit"])]
            result = pipe.render(
                video=p["video"],
                segments=segments,
                voice_instruction=instruction,
                output_dir=p["output_dir"],
                generate_cz_only=p["cz_only"],
                generate_mixed=p["mixed_output"],
                segment_limit=int(p.get("segment_limit") or 0),
                save_support_files=not p.get("only_final_video", True),
                reuse_cached_only=self.mode == "rebuild",
                synthesize_only_ids=self.force_segment_ids if self.mode == "regenerate" else None,
            )
            if p.get("guided") and self.mode == "rebuild":
                result.update(publish_outputs(p, result))
                save_checkpoint(p, [asdict(s) for s in segments], phase="complete")
            self.segments_updated.emit([asdict(s) for s in segments])
            self.finished.emit(result)
        except GenerationCancelled as exc:
            if segments:
                self.segments_updated.emit([asdict(s) for s in segments])
            self.cancelled.emit(str(exc))
        except Exception:
            if segments:
                self.segments_updated.emit([asdict(s) for s in segments])
            self.failed.emit(traceback.format_exc())
        finally:
            if start_clock is not None:
                ended_at = datetime.now().astimezone()
                elapsed = timedelta(seconds=int(round(time.monotonic() - start_clock)))
                self.log.emit(
                    f"Video {Path(self.params['video']).name}: konec zpracování "
                    f"{ended_at:%Y-%m-%d %H:%M:%S} | celkový čas: {elapsed}"
                )
            self.done.emit()


class FileRow(QWidget):
    changed = Signal()

    def __init__(self, mode: str, filt: str, optional: bool = False) -> None:
        super().__init__()
        self.mode, self.filt, self.optional = mode, filt, optional
        self.edit = QLineEdit()
        self.edit.textChanged.connect(lambda _text: self.changed.emit())
        btn = QPushButton("…")
        btn.setFixedWidth(36)
        btn.clicked.connect(self.browse)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(btn)
        lay.addWidget(self.edit, 1)

    def browse(self) -> None:
        if self.mode == "dir":
            value = QFileDialog.getExistingDirectory(
                self,
                "Vyber složku",
                self.edit.text() or str(Path.home()),
            )
        else:
            value, _ = QFileDialog.getOpenFileName(
                self,
                "Vyber soubor",
                self.edit.text() or str(Path.home()),
                self.filt,
            )
        if value:
            self.edit.setText(value)

    def text(self) -> str:
        return self.edit.text().strip()

    def setText(self, value: str) -> None:
        self.edit.setText(value or "")


class UpdateWorker(QThread):
    result = Signal(object)
    error = Signal(str)
    percent = Signal(int)

    def __init__(self, development, update=None, parent=None):
        super().__init__(parent)
        self.development = development
        self.update = update

    def run(self):
        try:
            if self.update:
                self.result.emit(str(download_update(self.update, progress=self.percent.emit)))
            else:
                self.result.emit(check_update(__version__, self.development))
        except Exception as exc:
            self.error.emit(str(exc))


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Dubber – český AI dabing")
        help_menu = self.menuBar().addMenu("Nápověda")
        help_menu.addAction("O aplikaci…", self._show_about)
        help_menu.addAction("Zkontrolovat aktualizace…", lambda: self._check_updates(False))
        self.update_channel = help_menu.addAction("Vývojové aktualizace")
        self.update_channel.setCheckable(True)
        self.update_channel.setChecked(True)
        self.auto_update = help_menu.addAction("Kontrolovat aktualizace při spuštění")
        self.auto_update.setCheckable(True)
        self.auto_update.setChecked(True)
        self._update_thread = None
        self._downloaded_update = None
        self._offered_update = None
        self._update_progress_dialog = None
        self._update_download_active = False
        self._update_had_error = False
        self.update_channel.toggled.connect(lambda _: self._save_settings())
        self.auto_update.toggled.connect(lambda _: self._save_settings())
        self.resize(1260, 880)
        self.segments: list[dict] = []
        self._imported_scenario = False
        self.thread: QThread | None = None
        self.worker: Worker | None = None
        self.queue_jobs: list[dict] = []
        self.queue_active = False
        self.queue_stop_requested = False
        self.queue_current_index: int | None = None
        self.profile_store = XttsProfileStore()
        self._xtts_error_active = False
        self._guided_action = None
        self._advanced_mode = False
        self._wizard_busy = False
        self._guide_ready = False
        self._guide_export_after_prepare = False
        self._guide_input_snapshot = None
        self._guide_reading_ready = False
        self._guide_cloud_ready = False
        self._guide_review_digest = ""
        self._guide_exported_digest = ""
        self._guide_rendered_digest = ""
        self._ai_revise_pending = False
        self._ai_revise_applied = False
        self._review_video_path = ""
        self._publish_launch_pending = False
        self._review_notes = {}
        self._review_note_id = None
        self._review_note_dirty = False
        self._review_note_timer = QTimer(self)
        self._review_note_timer.setSingleShot(True)
        self._review_note_timer.setInterval(650)
        self._review_note_timer.timeout.connect(self._review_flush_note)
        self._build_ui()
        self._load_settings()
        self._refresh_profiles()
        self._refresh_xtts_status()
        self._refresh_guide()
        self.tabs.setCurrentWidget(self.guide_tab)
        if self.auto_update.isChecked():
            QTimer.singleShot(2000, lambda: self._check_updates(True))

    def _check_updates(self, silent=False):
        if self._update_thread is not None or self._update_download_active:
            return
        self._update_silent = silent
        self._offered_update = None
        self._update_thread = UpdateWorker(self.update_channel.isChecked(), parent=self)
        self._update_thread.result.connect(self._update_found)
        self._update_thread.error.connect(self._update_error)
        self._update_thread.finished.connect(self._update_done)
        self._update_thread.start()

    @Slot(object)
    def _update_found(self, update):
        if not update:
            if not self._update_silent:
                QMessageBox.information(self, APP_NAME, f"Verze {__version__} je aktuální.")
            return
        self._offered_update = update
        self._log(f"Nová verze DUBBER {update['version']} je dostupná.")
        # Never display a modal QMessageBox from a QThread result slot.
        # Its nested Qt event loop can deliver QThread.finished before the
        # user's response, leaving a pending download stranded until the
        # NEXT check. _update_done() offers the download once the thread ends.

    def _update_prompt_download(self):
        update = self._offered_update
        self._offered_update = None
        if not update:
            return
        if self.thread is not None or self.queue_active:
            self._log("Aktualizace: běží dabing; instalaci nabídnu po jeho dokončení.")
            return
        answer = QMessageBox.question(
            self, APP_NAME,
            f"Nová verze {update['version']} ({'vývojová' if update['prerelease'] else 'stabilní'}) je dostupná.\n"
            f"Velikost: {update['size']/1024**2:.1f} MB.\n\nStáhnout aktualizaci?",
        )
        if answer == QMessageBox.StandardButton.Yes:
            self._update_start_download(update)

    def _update_close_progress(self):
        dialog = self._update_progress_dialog
        self._update_progress_dialog = None
        if dialog is not None:
            dialog.hide()
            dialog.deleteLater()

    def _update_start_download(self, update):
        self._update_silent = False
        self._update_download_active = True
        self._update_had_error = False
        self._downloaded_update = None
        dialog = QProgressDialog(
            f"Stahuji a ověřuji aktualizaci Dubber {update['version']}…",
            "", 0, 100, self,
        )
        dialog.setCancelButton(None)
        dialog.setAutoClose(False)
        dialog.setMinimumDuration(0)
        dialog.setWindowModality(Qt.WindowModality.NonModal)
        dialog.setValue(0)
        dialog.show()
        self._update_progress_dialog = dialog
        self.status.setText(f"Stahuji aktualizaci {update['version']}: 0 %")
        self._log(f"Aktualizace: začínám stahovat {update['name']} ({update['size']/1024**2:.1f} MB).")
        self._update_thread = UpdateWorker(False, update=update, parent=self)
        self._update_thread.result.connect(self._update_downloaded)
        self._update_thread.error.connect(self._update_error)
        self._update_thread.percent.connect(self._update_download_progress)
        self._update_thread.finished.connect(self._update_done)
        self._update_thread.start()

    @Slot(int)
    def _update_download_progress(self, value):
        if not self._update_download_active:
            return
        value = max(0, min(100, value))
        self.status.setText(f"Stahuji aktualizaci: {value} %")
        if self._update_progress_dialog is not None:
            self._update_progress_dialog.setValue(value)

    @Slot()
    def _update_done(self):
        old = self._update_thread
        self._update_thread = None
        if old is not None:
            old.deleteLater()
        if self._update_download_active:
            self._update_download_active = False
            self._update_close_progress()
            if self._downloaded_update:
                self.status.setText("Instalátor ověřen – připraven k instalaci.")
                QTimer.singleShot(0, self._install_downloaded_update)
            elif not self._update_had_error:
                self._update_error("Stahování skončilo bez instalátoru. Zkontrolujte záznam v záložce Průběh.")
        elif self._offered_update:
            # Schedule after QThread.finished, never inside the result slot.
            QTimer.singleShot(0, self._update_prompt_download)

    @Slot(str)
    def _update_error(self, detail):
        was_downloading = self._update_download_active
        self._update_had_error = True
        self._offered_update = None
        self._log("Aktualizace: " + detail)
        self.status.setText("Aktualizace selhala.")
        self._update_close_progress()
        # Download errors must never be swallowed because the initial
        # automatic check happened to be silent.
        if was_downloading or not self._update_silent:
            QMessageBox.warning(self, APP_NAME, "Aktualizace se nepodařila:\n" + detail)

    @Slot(object)
    def _update_downloaded(self, path):
        self._downloaded_update = str(path)
        self._log("Instalátor stažen a ověřen pomocí SHA-256: " + str(path))
        self.status.setText("Aktualizace stažena a ověřena.")
        # Signal ordering between result and QThread.finished should not
        # silently lose the installation offer.
        if self._update_thread is None:
            self._update_download_active = False
            self._update_close_progress()
            QTimer.singleShot(0, self._install_downloaded_update)

    def _install_downloaded_update(self):
        if not self._downloaded_update:
            return
        path = self._downloaded_update
        self._downloaded_update = None
        if self.thread is not None or self.queue_active or not getattr(sys, "frozen", False):
            QMessageBox.information(self, APP_NAME,
                "Instalátor je ověřen, ale běží zpracování nebo aplikace není instalovaná. "
                "Po jeho dokončení spusťte instalační soubor:\n" + path)
            return
        prompt = "Instalátor je ověřen. Ukončit DUBBER a spustit aktualizaci?"
        if self.segments:
            prompt += ("\n\nOtevřený scénář bude před aktualizací automaticky zálohován "
                       "do uživatelské složky Dubber. Rozpracované zpracování se nespouští.")
        if QMessageBox.question(self, APP_NAME, prompt) != QMessageBox.StandardButton.Yes:
            self._log("Stažený instalátor: " + path)
            return
        try:
            self._save_settings()
            if self.segments:
                recovery = settings_path().parent / (
                    "update-recovery-" + datetime.now().strftime("%Y%m%d-%H%M%S")
                    + "-" + uuid.uuid4().hex[:6] + ".json"
                )
                write_scenario(recovery, self.video.text(), self._table_to_segments())
                self._log(f"Záloha scénáře před aktualizací: {recovery}")
            subprocess.Popen([path], creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            self.close()
        except Exception as exc:
            QMessageBox.warning(self, APP_NAME, str(exc))

    def _show_about(self) -> None:
        """Product information and developer attribution following the Trimenor About guide."""
        dialog = QDialog(self)
        dialog.setWindowTitle("O aplikaci Dubber")
        dialog.setMinimumWidth(390)
        layout = QVBoxLayout(dialog)
        title = QLabel(f"<h2>Dubber <small>v{__version__}</small></h2>")
        layout.addWidget(title)
        description = QLabel(
            "Lokální nástroj pro tvorbu českého AI dabingu videa "
            "s hlasovými enginy MOSS-TTS a XTTS-v2."
        )
        description.setWordWrap(True)
        layout.addWidget(description)
        publisher = QLabel(
            'Vyvíjeno pod značkou <a href="https://github.com/zafodtom/trimenor">Trimenor</a>'
        )
        publisher.setOpenExternalLinks(True)
        layout.addWidget(publisher)
        project = QLabel(
            '<a href="https://github.com/zafodtom/dubber">Projekt Dubber na GitHubu</a>'
        )
        project.setOpenExternalLinks(True)
        layout.addWidget(project)
        note = QLabel(
            "Hlasové modely mají vlastní licenční podmínky. "
            "Aplikace neobsahuje jejich modelové váhy."
        )
        note.setWordWrap(True)
        layout.addWidget(note)
        buttons = QDialogButtonBox(QDialogButtonBox.Close)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        dialog.exec()

    def _build_ui(self) -> None:
        root = QWidget()
        outer = QVBoxLayout(root)
        self.tabs = QTabWidget()
        outer.addWidget(self.tabs, 1)
        self.setCentralWidget(root)

        input_tab = QScrollArea()
        input_tab.setWidgetResizable(True)
        input_tab.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        input_content = QWidget()
        form = QFormLayout(input_content)
        form.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
        input_tab.setWidget(input_content)

        self.video = FileRow("file", "Video (*.mp4 *.mkv *.mov *.avi);;Všechny soubory (*)")
        self.en_srt = FileRow("file", "Titulky (*.srt);;Všechny soubory (*)", optional=True)
        self.en_vtt = FileRow("file", "Descript WebVTT (*.vtt);;Všechny soubory (*)", optional=True)
        self.cz_srt = FileRow("file", "Titulky (*.srt);;Všechny soubory (*)", optional=True)
        self.tr_en = FileRow("file", "Transcript (*.docx *.txt);;Všechny soubory (*)", optional=True)
        self.tr_cz = FileRow("file", "Transcript (*.docx *.txt);;Všechny soubory (*)", optional=True)
        self.output = FileRow("dir", "", optional=False)
        self.project_open_btn = QPushButton("Otevřít projektovou složku…")
        self.project_open_btn.clicked.connect(self._open_project_folder)
        form.addRow("Projekt", self.project_open_btn)
        form.addRow("Video *", self.video)
        form.addRow("České SRT (preferované)", self.cz_srt)
        form.addRow("Descript EN VTT (přesnější časování)", self.en_vtt)
        form.addRow("Anglické SRT (záložní vstup)", self.en_srt)
        form.addRow("EN transcript (volitelný)", self.tr_en)
        form.addRow("CZ transcript (volitelný)", self.tr_cz)
        subtitle_info = QLabel(
            "Priorita: CZ SRT = přesný český text a časování (bez nutnosti OpenAI); "
            "jinak Descript EN VTT = časování po slovech a překlad EN→CZ; "
            "jinak EN SRT = běžný překlad. VTT má přednost před EN SRT. "
            "TXT/DOCX transcript je jen doplňkový kontext; časové značky v něm nejsou potřeba."
        )
        subtitle_info.setWordWrap(True)
        form.addRow("Logika titulků", subtitle_info)
        form.addRow("Výstupní složka *", self.output)

        self.api_key = QLineEdit()
        self.api_key.setEchoMode(QLineEdit.Password)
        self.save_key = QCheckBox("Uložit API klíč bezpečně do systémového úložiště")
        key_wrap = QWidget()
        key_lay = QVBoxLayout(key_wrap)
        key_lay.setContentsMargins(0, 0, 0, 0)
        key_lay.addWidget(self.api_key)
        key_lay.addWidget(self.save_key)
        form.addRow("OpenAI API key (EN→CZ překlad / CZ timing adaptace)", key_wrap)

        self.text_model = QComboBox()
        self.text_model.setEditable(True)
        self.text_model.addItems(["gpt-5.6-luna", "gpt-5.6-terra", "gpt-5.6-sol"])

        self.natural_voice_mode = QCheckBox(
            "Přirozený hlas XTTS (referenční režim bez úprav pauz a tempa)"
        )
        self.natural_voice_mode.setChecked(True)
        natural_info = QLabel(
            "Výchozí doporučení pro kvalitu: jeden přirozený XTTS take (případně "
            "alternativní seed při podezřelém konci), bez následného natahování, "
            "stlačování či vkládání pauz. Replika může přesáhnout časové okno. "
            "Vypnutím se vrátí původní adaptivní algoritmus."
        )
        natural_info.setWordWrap(True)

        self.match_srt_duration = QCheckBox(
            "Přenést jen delší frázové pauzy originálu (bez mikro-pauz a natahování slov)"
        )
        self.match_srt_duration.setChecked(True)

        self.adapt_czech_timing = QCheckBox(
            "Dabingově přizpůsobit CZ text délce přes OpenAI (jen výrazně krátké/dlouhé repliky)"
        )
        self.adapt_czech_timing.setChecked(False)
        self.ai_directing = QCheckBox(
            "AI režie dabingu po překladu (emoce, tempo, důrazy a kontinuita)"
        )
        self.ai_directing.setChecked(False)
        directing_info = QLabel(
            "Volitelný druhý průchod OpenAI: ukládá režijní poznámky ke každé replice. "
            "XTTS používá pouze jemné úpravy tempa; emoce jsou zatím metadata. "
            "Vyžaduje API klíč a další textové požadavky."
        )
        directing_info.setWordWrap(True)
        adapt_info = QLabel(
            "Volitelné: původní CZ SRT zůstává významovým podkladem. Pokud skutečný XTTS take výrazně "
            "nesedí do času, OpenAI jednou upraví pouze formulaci dané repliky a XTTS ji znovu vygeneruje."
        )
        adapt_info.setWordWrap(True)

        self.max_tempo_factor = QDoubleSpinBox()
        self.max_tempo_factor.setRange(1.05, 4.00)
        self.max_tempo_factor.setSingleStep(0.05)
        self.max_tempo_factor.setDecimals(2)
        self.max_tempo_factor.setValue(1.25)
        self.max_tempo_factor.setSuffix("×")

        self.cache_enabled = QCheckBox("Používat persistentní XTTS cache")
        self.cache_enabled.setChecked(True)

        form.addRow("Model pro překlad/adaptaci", self.text_model)
        form.addRow("Kvalita hlasu", self.natural_voice_mode)
        form.addRow("", natural_info)
        form.addRow("Synchronizace SRT (adaptivní režim)", self.match_srt_duration)
        form.addRow("AI režie", self.ai_directing)
        form.addRow("", directing_info)
        form.addRow("CZ text a timing", self.adapt_czech_timing)
        form.addRow("", adapt_info)
        form.addRow("Maximální finální zrychlení (při překročení může řeč přesahovat)", self.max_tempo_factor)
        form.addRow("Cache", self.cache_enabled)

        self.tts_provider = QComboBox()
        self.tts_provider.addItem("XTTS-v2 (stabilní)", "xtts")
        self.tts_provider.addItem("MOSS-TTS 4B (experiment, CPU)", "moss")

        self.xtts_home = FileRow("dir", "", optional=True)
        self.xtts_device = QComboBox()
        self.xtts_device.addItem("Auto", "auto")
        self.xtts_device.addItem("CPU", "cpu")
        self.xtts_device.addItem("CUDA (pouze kompatibilní GPU/PyTorch)", "cuda")

        self.xtts_profile = QComboBox()
        self.xtts_speed = QDoubleSpinBox()
        self.xtts_speed.setRange(0.50, 1.50)
        self.xtts_speed.setSingleStep(0.05)
        self.xtts_speed.setDecimals(2)
        self.xtts_speed.setValue(1.08)
        self.xtts_compact_pauses = QCheckBox("Zkrátit jen nepřirozeně dlouhé vnitřní pauzy XTTS")
        self.xtts_compact_pauses.setChecked(True)

        profile_wrap = QWidget()
        profile_lay = QHBoxLayout(profile_wrap)
        profile_lay.setContentsMargins(0, 0, 0, 0)
        profile_lay.addWidget(self.xtts_profile, 1)
        self.add_profile_btn = QPushButton("Přidat WAV…")
        self.add_profile_btn.clicked.connect(self._add_xtts_profile)
        self.edit_profile_btn = QPushButton("Nastavení…")
        self.edit_profile_btn.clicked.connect(self._edit_xtts_profile)
        self.remove_profile_btn = QPushButton("Odebrat")
        self.remove_profile_btn.clicked.connect(self._remove_xtts_profile)
        profile_lay.addWidget(self.add_profile_btn)
        profile_lay.addWidget(self.edit_profile_btn)
        profile_lay.addWidget(self.remove_profile_btn)

        self.xtts_status = QLabel("XTTS: zjišťuji stav…")
        self.xtts_status.setWordWrap(True)
        self.xtts_accept_cpml = QCheckBox(
            "Souhlasím s Coqui Public Model License (XTTS-v2 je pouze pro nekomerční použití)"
        )
        self.xtts_license_link = QLabel(
            '<a href="https://coqui.ai/cpml">Otevřít Coqui Public Model License</a>'
        )
        self.xtts_license_link.setOpenExternalLinks(True)
        self.xtts_install_btn = QPushButton(f"Instalovat / stáhnout XTTS-v2 (~{MODEL_DOWNLOAD_GB:.1f} GB)")
        self.xtts_install_btn.clicked.connect(self._install_xtts)
        self.xtts_test_btn = QPushButton("Test hlasu")
        self.xtts_test_btn.clicked.connect(self._test_xtts)
        self.xtts_check_btn = QPushButton("Zkontrolovat stav")
        self.xtts_check_btn.clicked.connect(self._refresh_xtts_status)

        xtts_actions = QWidget()
        xtts_actions_lay = QHBoxLayout(xtts_actions)
        xtts_actions_lay.setContentsMargins(0, 0, 0, 0)
        xtts_actions_lay.addWidget(self.xtts_install_btn)
        xtts_actions_lay.addWidget(self.xtts_test_btn)
        xtts_actions_lay.addWidget(self.xtts_check_btn)

        form.addRow("Hlasový engine", self.tts_provider)
        form.addRow("XTTS data / model", self.xtts_home)
        form.addRow("XTTS stav", self.xtts_status)
        form.addRow("XTTS zařízení", self.xtts_device)
        form.addRow("XTTS hlasový profil", profile_wrap)
        form.addRow("XTTS základní tempo", self.xtts_speed)
        form.addRow("XTTS pauzy", self.xtts_compact_pauses)
        license_wrap = QWidget()
        license_lay = QVBoxLayout(license_wrap)
        license_lay.setContentsMargins(0, 0, 0, 0)
        license_lay.addWidget(self.xtts_accept_cpml)
        license_lay.addWidget(self.xtts_license_link)
        form.addRow("XTTS licence", license_wrap)
        form.addRow("XTTS správa", xtts_actions)

        info = QLabel(
            "XTTS-v2 běží v odděleném Python prostředí. Model se načte jednou pro celou dávku; "
            "referenční hlas se klonuje z WAV a jeho embedding se v rámci dávky znovu používá. "
            "MOSS běží samostatně v .venv-moss; vlastní XTTS profily s WAV lze použít i pro MOSS. "
            "Vestavěné hlasy Coqui bez WAV se v MOSS nahradí výchozím hlasem."
        )
        info.setWordWrap(True)
        form.addRow("", info)

        audio_info = QLabel(
            "Hlavní MP4 vždy obsahuje 3 stopy: 1 Original • 2 Český dabing • 3 Český mix"
        )
        audio_info.setWordWrap(True)
        self.loudness_match = QCheckBox("Automaticky srovnat hlasitost CZ s originální řečí v SRT oknech")
        self.loudness_match.setChecked(True)
        self.loudness_offset_lu = QDoubleSpinBox()
        self.loudness_offset_lu.setRange(-12.0, 12.0)
        self.loudness_offset_lu.setSingleStep(0.5)
        self.loudness_offset_lu.setDecimals(1)
        self.loudness_offset_lu.setValue(0.0)
        self.loudness_offset_lu.setSuffix(" LU")

        mix_info = QLabel(
            "Český mix je vždy třetí audio stopa stejného MP4. V řečových SRT oknech se originál "
            "výrazně ztlumí a český hlas se přimíchá nad něj; mimo řečová okna zůstává originál beze změny."
        )
        mix_info.setWordWrap(True)

        form.addRow("Audio v hlavním MP4", audio_info)
        form.addRow("Hlasitost dabingu", self.loudness_match)
        form.addRow("CZ hlas vs originál", self.loudness_offset_lu)
        form.addRow("", mix_info)
        self.only_final_video = QCheckBox("Ukládat pouze finální MP4 (bez samostatných WAV, SRT a projektových souborů)")
        self.only_final_video.setChecked(True)
        self.only_final_video.setToolTip(
            "České titulky se při EN-only vstupu stále vytvoří pro dabing. "
            "Jejich samostatný SRT soubor se uloží jen při vypnutí této volby."
        )
        form.addRow("Výstupní soubory", self.only_final_video)
        self.segment_limit = QSpinBox()
        self.segment_limit.setRange(0, 9999)
        self.segment_limit.setSpecialValueText("Celé video")
        self.segment_limit.setValue(0)
        self.segment_limit.setToolTip("Například 5 = nadabovat jen prvních pět titulků; video zůstane v původní délce.")
        form.addRow("Rozsah dabingu (počet prvních titulků)", self.segment_limit)

        self.queue_add_btn = QPushButton("＋ Přidat aktuální nastavení do fronty")
        self.queue_add_btn.clicked.connect(self._queue_add_current)
        form.addRow("Fronta", self.queue_add_btn)
        self.tabs.addTab(input_tab, "1. Vstupy a nastavení")

        script_tab = QWidget()
        script_lay = QVBoxLayout(script_tab)
        script_lay.addWidget(QLabel(
            "Hlas generuje lokální XTTS-v2 nebo MOSS-TTS. OpenAI se používá jen pro překlad EN→CZ, pokud chybí české SRT."
        ))

        self.table = QTableWidget(0, 9)
        self.table.itemChanged.connect(self._on_scenario_item_changed)
        self.table.setHorizontalHeaderLabels([
            "ID", "Start", "Konec", "Okno [s]", "Český dabing",
            "Lokální intonace", "Mluvčí", "Hlasový profil", "Stav",
        ])
        hdr = self.table.horizontalHeader()
        # Explicit widths + interactive sections allow each column to be
        # resized independently. Never force columns to occupy the viewport:
        # wide scripts need horizontal scrolling, not ellipsized text.
        hdr.setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        hdr.setStretchLastSection(False)
        for column, width in enumerate((56, 116, 116, 82, 420, 160, 110, 155, 190)):
            self.table.setColumnWidth(column, width)
        self.table.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        script_lay.addWidget(self.table, 1)
        self.speakers_assign_btn = QPushButton("Přiřadit hlasy mluvčím…")
        self.speakers_assign_btn.clicked.connect(self._assign_voices_to_speakers)
        script_lay.addWidget(self.speakers_assign_btn)
        script_lay.addWidget(QLabel("Anglický originál vybrané repliky (pouze pro čtení)"))
        self.scenario_source = QPlainTextEdit()
        self.scenario_source.setReadOnly(True)
        self.scenario_source.setFixedHeight(64)
        self.scenario_source.setPlaceholderText("Vyberte repliku ze seznamu.")
        script_lay.addWidget(self.scenario_source)
        script_lay.addWidget(QLabel("Český text vybrané repliky – zde upravujte text pro dabing a Kaggle"))
        self.scenario_czech = QPlainTextEdit()
        self.scenario_czech.setFixedHeight(100)
        self.scenario_czech.setPlaceholderText("Vyberte repliku a upravte český překlad…")
        self.scenario_czech.textChanged.connect(self._scenario_czech_edited)
        script_lay.addWidget(self.scenario_czech)
        script_lay.addWidget(QLabel(
            "Hromadná AI revize českých replik pro dabing – jedna společná instrukce. "
            "Samostatná čtenářská SRT se tím nemění."
        ))
        self.scenario_ai_instruction = QPlainTextEdit()
        self.scenario_ai_instruction.setPlaceholderText(
            "Např.: V celém dialogu důsledně používej ženský rod pro mluvčí daughter. "
            "Neměň význam a zachovej přirozený český přednes."
        )
        self.scenario_ai_instruction.setMaximumHeight(76)
        script_lay.addWidget(self.scenario_ai_instruction)
        self.scenario_ai_revise_btn = QPushButton("Přepracovat celý český scénář podle instrukce (AI)…")
        self.scenario_ai_revise_btn.clicked.connect(self._rewrite_scenario_with_ai)
        script_lay.addWidget(self.scenario_ai_revise_btn)
        self.scenario_ai_undo_btn = QPushButton("Vrátit poslední AI revizi scénáře")
        self.scenario_ai_undo_btn.clicked.connect(self._undo_last_ai_revision)
        script_lay.addWidget(self.scenario_ai_undo_btn)
        self.table.currentCellChanged.connect(self._scenario_selection_changed)

        row_actions = QHBoxLayout()
        self.regen_btn = QPushButton("Regenerovat vybranou repliku")
        self.regen_btn.clicked.connect(self._regenerate_selected)
        row_actions.addWidget(self.regen_btn)
        self.save_scenario_btn = QPushButton("Uložit český scénář…")
        self.save_scenario_btn.clicked.connect(self._save_scenario)
        row_actions.addWidget(self.save_scenario_btn)
        self.load_scenario_btn = QPushButton("Načíst scénář / projekt…")
        self.load_scenario_btn.clicked.connect(self._load_scenario)
        row_actions.addWidget(self.load_scenario_btn)
        row_actions.addStretch(1)
        self.scenario_advanced_actions = QWidget()
        self.scenario_advanced_actions.setLayout(row_actions)
        script_lay.addWidget(self.scenario_advanced_actions)
        self.script_tab = script_tab
        self.tabs.addTab(script_tab, "Český scénář")
        self.scenario_continue = QPushButton("Potvrdit scénář a pokračovat →")
        self.scenario_continue.clicked.connect(self._wizard_confirm_scenario)
        script_lay.addWidget(self.scenario_continue)

        self.queue_tab = QWidget()
        queue_lay = QVBoxLayout(self.queue_tab)
        queue_info = QLabel(
            "Fronta ukládá snapshot aktuálního videa, titulků, hlasového profilu a nastavení. "
            "Položky se zpracují postupně v pořadí shora dolů."
        )
        queue_info.setWordWrap(True)
        queue_lay.addWidget(queue_info)

        self.queue_table = QTableWidget(0, 8)
        self.queue_table.setHorizontalHeaderLabels([
            "Stav", "Video", "CZ SRT", "EN VTT", "EN SRT", "XTTS profil", "Rozsah", "Výstup",
        ])
        qhdr = self.queue_table.horizontalHeader()
        qhdr.setSectionResizeMode(QHeaderView.ResizeToContents)
        qhdr.setSectionResizeMode(1, QHeaderView.Stretch)
        qhdr.setSectionResizeMode(7, QHeaderView.Stretch)
        self.queue_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.queue_table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        queue_lay.addWidget(self.queue_table, 1)

        queue_actions = QHBoxLayout()
        self.queue_remove_btn = QPushButton("Odebrat vybrané")
        self.queue_remove_btn.setEnabled(False)
        self.queue_remove_btn.clicked.connect(self._queue_remove_selected)
        self.queue_clear_btn = QPushButton("Vyčistit frontu")
        self.queue_clear_btn.setEnabled(False)
        self.queue_clear_btn.clicked.connect(self._queue_clear)
        self.queue_start_btn = QPushButton("▶ Spustit frontu")
        self.queue_start_btn.setEnabled(False)
        self.queue_start_btn.clicked.connect(self._queue_start)
        self.queue_stop_btn = QPushButton("■ Zastavit frontu")
        self.queue_stop_btn.setEnabled(False)
        self.queue_stop_btn.clicked.connect(self._queue_stop)

        queue_actions.addWidget(self.queue_remove_btn)
        queue_actions.addWidget(self.queue_clear_btn)
        queue_actions.addStretch(1)
        queue_actions.addWidget(self.queue_stop_btn)
        queue_actions.addWidget(self.queue_start_btn)
        queue_lay.addLayout(queue_actions)
        self.tabs.addTab(self.queue_tab, "3. Fronta")

        self.log_tab = QWidget()
        log_lay = QVBoxLayout(self.log_tab)
        self.log_box = QPlainTextEdit()
        self.log_box.setReadOnly(True)
        log_lay.addWidget(self.log_box)
        self.tabs.addTab(self.log_tab, "4. Průběh")

        controls = QHBoxLayout()
        self.prepare_btn = QPushButton("Připravit texty a styl hlasu")
        self.prepare_btn.clicked.connect(lambda: self._start("prepare"))
        self.render_btn = QPushButton("Vytvořit hotové video")
        self.render_btn.clicked.connect(self._render_clicked)
        self.rebuild_btn = QPushButton("Sestavit z cache (bez MOSS)")
        self.rebuild_btn.clicked.connect(lambda: self._start("rebuild"))
        self.repair_btn = QPushButton("Opravit časování CZ")
        self.repair_btn.clicked.connect(lambda: self._start("repair"))
        self.cancel_btn = QPushButton("■ Přerušit")
        self.cancel_btn.setEnabled(False)
        self.cancel_btn.clicked.connect(self._cancel)
        self.full_btn = QPushButton("▶ Spustit vše automaticky")
        self.full_btn.setDefault(True)
        self.full_btn.clicked.connect(lambda: self._start("full"))
        controls.addWidget(self.prepare_btn)
        controls.addWidget(self.render_btn)
        controls.addWidget(self.rebuild_btn)
        controls.addWidget(self.repair_btn)
        controls.addWidget(self.cancel_btn)
        controls.addStretch(1)
        controls.addWidget(self.full_btn)
        # Legacy manual operations remain available only in the advanced
        # input/settings page, never across every wizard step.
        advanced_actions = QWidget()
        advanced_actions_layout = QVBoxLayout(advanced_actions)
        advanced_actions_layout.setContentsMargins(0, 0, 0, 0)
        advanced_actions_layout.addLayout(controls)
        cloud_controls = QHBoxLayout()
        self.cloud_export_btn = QPushButton("Kaggle: export zakázky…")
        self.cloud_import_btn = QPushButton("Kaggle: import výsledků…")
        self.cloud_export_btn.clicked.connect(self._cloud_export)
        self.cloud_import_btn.clicked.connect(self._cloud_import)
        cloud_controls.addWidget(self.cloud_export_btn)
        cloud_controls.addWidget(self.cloud_import_btn)
        cloud_controls.addStretch(1)
        advanced_actions_layout.addLayout(cloud_controls)
        form.addRow("Pokročilé operace", advanced_actions)

        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        outer.addWidget(self.progress)
        self.status = QLabel("Připraveno.")
        outer.addWidget(self.status)
        self._build_guide()
        self._build_review()
        # One primary navigation: Wizard, Scenario, Video, Progress.
        # Technical inputs and batch queue remain accessible in Advanced.
        self.input_tab = input_tab
        self.tabs.clear()
        for widget, title in (
            (self.guide_tab, "Průvodce"),
            (self.script_tab, "Český scénář"),
            (self.review_tab, "Kontrola videa"),
            (self.log_tab, "Průběh"),
            (self.input_tab, "Pokročilé nastavení"),
            (self.queue_tab, "Fronta"),
        ):
            self.tabs.addTab(widget, title)
        self.tabs.currentChanged.connect(lambda _: self._guide_visibility())
        self._guide_visibility()
        # The wizard is the entry point; advanced tabs are opt-in.
        self.tabs.setCurrentWidget(self.guide_tab)

    def _build_review(self):
        """Review a rendered MP4 without changing the synthesis project/cache."""
        self.review_tab = QWidget()
        lay = QVBoxLayout(self.review_tab)
        lay.addWidget(QLabel("Kontrola hotového dabingu – přehrát, označit chyby a vrátit se k opravám"))
        controls = QHBoxLayout()
        self.review_open_btn = QPushButton("Otevřít hotové MP4…")
        self.review_open_btn.clicked.connect(self._review_choose_video)
        self.review_filename = QLabel("Žádné video")
        controls.addWidget(self.review_open_btn)
        controls.addWidget(self.review_filename, 1)
        lay.addLayout(controls)

        self.review_player = QMediaPlayer(self)
        self.review_audio = QAudioOutput(self)
        self.review_audio.setVolume(0.75)
        self.review_player.setAudioOutput(self.review_audio)
        self.review_video_widget = QVideoWidget(self.review_tab)
        self.review_video_widget.setMinimumHeight(190)
        self.review_player.setVideoOutput(self.review_video_widget)
        lay.addWidget(self.review_video_widget, 4)

        transport = QHBoxLayout()
        self.review_play_btn = QPushButton("▶ Přehrát")
        self.review_play_btn.clicked.connect(self._review_toggle_play)
        self.review_seek = QSlider(Qt.Orientation.Horizontal)
        self.review_seek.setRange(0, 0)
        self.review_seek.sliderMoved.connect(self.review_player.setPosition)
        self.review_clock = QLabel("00:00 / 00:00")
        self.review_tracks = QComboBox()
        self.review_tracks.setMinimumWidth(140)
        self.review_tracks.currentIndexChanged.connect(self._review_change_track)
        self.review_at_position_btn = QPushButton("Najít repliku v čase")
        self.review_at_position_btn.clicked.connect(self._review_select_current)
        transport.addWidget(self.review_play_btn)
        transport.addWidget(self.review_seek, 1)
        transport.addWidget(self.review_clock)
        transport.addWidget(QLabel("Zvuk:"))
        transport.addWidget(self.review_tracks)
        transport.addWidget(self.review_at_position_btn)
        lay.addLayout(transport)

        issue_line = QHBoxLayout()
        issue_line.addWidget(QLabel("Replika:"))
        self.review_segment = QComboBox()
        self.review_segment.setMinimumWidth(250)
        self.review_segment.currentIndexChanged.connect(self._review_segment_changed)
        issue_line.addWidget(self.review_segment, 1)
        issue_line.addWidget(QLabel("Problém:"))
        self.review_type = QComboBox()
        for code, label in ISSUE_TYPES.items():
            self.review_type.addItem(label, code)
        issue_line.addWidget(self.review_type)
        lay.addLayout(issue_line)
        lay.addWidget(QLabel("Český text této repliky – uprav přímo během přehrávání:"))
        self.review_czech = QPlainTextEdit()
        self.review_czech.setMaximumHeight(84)
        self.review_czech.setPlaceholderText("Vyberte repliku ve videu nebo ze seznamu.")
        self.review_czech.textChanged.connect(self._review_czech_edited)
        lay.addWidget(self.review_czech)
        lay.addWidget(QLabel("Poznámka k opravě (např. špatně vyslovené slovo):"))
        self.review_note = QPlainTextEdit()
        self.review_note.setPlaceholderText("Co je v této replice špatně a co má být opraveno?")
        self.review_note.setMaximumHeight(80)
        self.review_note.textChanged.connect(self._review_note_edited)
        self.review_type.currentIndexChanged.connect(self._review_note_edited)
        lay.addWidget(self.review_note)
        actions = QHBoxLayout()
        self.review_save_btn = QPushButton("Uložit označení chyby")
        self.review_save_btn.clicked.connect(self._review_save_issue)
        self.review_remove_btn = QPushButton("Odebrat označení")
        self.review_remove_btn.clicked.connect(self._review_remove_issue)
        self.review_edit_btn = QPushButton("Otevřít celý scénář…")
        self.review_edit_btn.clicked.connect(self._review_edit_script)
        self.review_prepare_fixes_btn = QPushButton("Připravit opravy označených replik →")
        self.review_prepare_fixes_btn.clicked.connect(self._review_prepare_fixes)
        actions.addWidget(self.review_save_btn)
        actions.addWidget(self.review_remove_btn)
        actions.addWidget(self.review_edit_btn)
        actions.addStretch(1)
        actions.addWidget(self.review_prepare_fixes_btn)
        lay.addLayout(actions)

        self.review_issues = QTableWidget(0, 4)
        self.review_issues.setHorizontalHeaderLabels(["Replika", "Typ", "Čas", "Poznámka"])
        self.review_issues.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        for column, width in enumerate((75, 160, 90, 490)):
            self.review_issues.setColumnWidth(column, width)
        self.review_issues.setMinimumHeight(115)
        self.review_issues.cellClicked.connect(self._review_jump_to_issue)
        lay.addWidget(self.review_issues, 2)
        self.review_status = QLabel("Otevřete hotové MP4. Poznámky se ukládají do projektové složky Output.")
        lay.addWidget(self.review_status)
        review_saved = QHBoxLayout()
        self.review_saved_path = QLabel("Soubor poznámek: žádný")
        self.review_saved_path.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.review_saved_path.setWordWrap(True)
        self.review_show_folder = QPushButton("Otevřít složku poznámek")
        self.review_show_folder.clicked.connect(self._review_show_saved_folder)
        review_saved.addWidget(self.review_saved_path, 1)
        review_saved.addWidget(self.review_show_folder)
        lay.addLayout(review_saved)
        self.tabs.addTab(self.review_tab, "Kontrola videa")
        self.review_player.positionChanged.connect(self._review_position_changed)
        self.review_player.durationChanged.connect(self._review_duration_changed)
        self.review_player.playbackStateChanged.connect(self._review_playback_changed)
        self.review_player.tracksChanged.connect(self._review_update_tracks)
        self.review_player.errorOccurred.connect(
            lambda _error, message: self.review_status.setText("Přehrávání: " + message)
        )
        self._review_sync_segments()
        self._review_set_enabled()

    def _review_set_enabled(self):
        has_video = bool(self._review_video_path)
        has_segment = self.review_segment.currentData() is not None
        self.review_play_btn.setEnabled(has_video)
        self.review_seek.setEnabled(has_video)
        self.review_tracks.setEnabled(has_video)
        self.review_save_btn.setEnabled(has_video and has_segment)
        self.review_remove_btn.setEnabled(has_video and has_segment)
        self.review_edit_btn.setEnabled(has_segment)
        self.review_czech.setEnabled(has_segment)
        self.review_prepare_fixes_btn.setEnabled(has_video and bool(self._review_notes or self.segments))
        self.review_at_position_btn.setEnabled(has_video and bool(self.segments))
        self.review_show_folder.setEnabled(has_video)

    @staticmethod
    def _review_time(milliseconds):
        total_seconds = max(0, int(milliseconds)) // 1000
        return f"{total_seconds // 60:02d}:{total_seconds % 60:02d}"

    def _review_sync_segments(self):
        if not hasattr(self, "review_segment"):
            return
        selected = self.review_segment.currentData()
        self.review_segment.blockSignals(True)
        self.review_segment.clear()
        for seg in self.segments:
            text = (f"{seg['id']}  {self._review_time(float(seg['start']) * 1000)}"
                    f"–{self._review_time(float(seg['end']) * 1000)}  "
                    f"{seg.get('czech_text', '')[:58]}")
            self.review_segment.addItem(text, seg["id"])
        idx = self.review_segment.findData(selected)
        self.review_segment.setCurrentIndex(idx if idx >= 0 else (0 if self.segments else -1))
        self.review_segment.blockSignals(False)
        self._review_segment_changed(self.review_segment.currentIndex())

    def _review_choose_video(self):
        folder = self.output.text() or str(Path.home())
        filename, _ = QFileDialog.getOpenFileName(
            self, "Vyberte dokončené MP4", folder, "Video (*.mp4 *.mkv *.mov *.webm)"
        )
        if filename:
            self._review_open_video(filename)

    def _review_open_video(self, filename):
        video = Path(filename)
        if not video.is_file():
            QMessageBox.warning(self, APP_NAME, f"Video nebylo nalezeno: {filename}")
            return False
        try:
            issues = load_review(video, self._review_output_dir(video))
        except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
            QMessageBox.warning(self, APP_NAME, f"Nelze načíst poznámky k videu: {exc}")
            return False
        if not self._review_flush_note():
            return False
        self.review_player.stop()
        self.review_player.setVideoOutput(self.review_video_widget)
        self._review_video_path = str(video.resolve())
        self._review_notes = issues
        self._review_note_id = None
        self._review_note_dirty = False
        saved = review_path(video, self._review_output_dir(video))
        self.review_saved_path.setText(f"Soubor poznámek: {saved}")
        self.review_saved_path.setToolTip(str(saved))
        self.review_filename.setText(video.name)
        self.review_filename.setToolTip(str(video))
        self.review_player.setSource(QUrl.fromLocalFile(str(video.resolve())))
        self._review_refresh_issues()
        self._review_segment_changed(self.review_segment.currentIndex())
        self._review_set_enabled()
        self.review_status.setText(
            f"Video otevřeno. Označených replik: {len(issues)}. "
            f"Poznámky se automaticky ukládají do {saved}."
        )
        return True

    def _review_toggle_play(self):
        if not self._review_video_path:
            return
        if self.review_player.playbackState() == QMediaPlayer.PlaybackState.PlayingState:
            self.review_player.pause()
        else:
            self.review_player.play()

    def _review_playback_changed(self, state):
        self.review_play_btn.setText(
            "⏸ Pozastavit" if state == QMediaPlayer.PlaybackState.PlayingState else "▶ Přehrát"
        )

    def _review_position_changed(self, position):
        if not self.review_seek.isSliderDown():
            self.review_seek.setValue(position)
        self.review_clock.setText(
            f"{self._review_time(position)} / {self._review_time(self.review_player.duration())}"
        )
        # While playing, follow the spoken segment. Do not seek backwards to
        # its start when updating the selector from the playback clock.
        if self.review_player.playbackState() == QMediaPlayer.PlaybackState.PlayingState:
            seconds = position / 1000.0
            for index, seg in enumerate(self.segments):
                if float(seg["start"]) <= seconds < float(seg["end"]):
                    if index != self.review_segment.currentIndex():
                        self.review_segment.blockSignals(True)
                        self.review_segment.setCurrentIndex(index)
                        self.review_segment.blockSignals(False)
                        self._review_segment_changed(index, seek=False)
                    break

    def _review_duration_changed(self, duration):
        self.review_seek.setRange(0, max(0, duration))
        self._review_position_changed(self.review_player.position())

    def _review_update_tracks(self):
        current = self.review_player.activeAudioTrack()
        self.review_tracks.blockSignals(True)
        self.review_tracks.clear()
        # Actual channel order in the shipped output, verified in Dubber player:
        # 0 = combined mix, 1 = original, 2 = isolated Czech dubbing.
        names = ("Český mix", "Originál", "Český dabing")
        for idx, _track in enumerate(self.review_player.audioTracks()):
            name = names[idx] if idx < len(names) else f"Stopa {idx + 1}"
            self.review_tracks.addItem(f"{idx + 1}. {name}", idx)
        index = self.review_tracks.findData(current)
        self.review_tracks.setCurrentIndex(index if index >= 0 else 0)
        self.review_tracks.blockSignals(False)

    def _review_change_track(self, index):
        track = self.review_tracks.itemData(index) if index >= 0 else None
        if track is not None:
            self.review_player.setActiveAudioTrack(int(track))

    def _review_segment_changed(self, index, seek=True):
        if not self._review_flush_note():
            return
        if seek and self._review_video_path and index >= 0:
            self._review_seek_to_selected()
        sid = self.review_segment.itemData(index) if index >= 0 else None
        note = self._review_notes.get(str(sid), {}) if sid is not None else {}
        self._review_note_id = str(sid) if sid is not None else None
        kind = self.review_type.findData(note.get("type", "pronunciation"))
        self.review_type.blockSignals(True)
        self.review_note.blockSignals(True)
        self.review_type.setCurrentIndex(max(0, kind))
        self.review_note.setPlainText(note.get("note", ""))
        self.review_note.blockSignals(False)
        self.review_type.blockSignals(False)
        self.review_czech.blockSignals(True)
        text = self.table.item(index, 4) if 0 <= index < len(self.segments) else None
        self.review_czech.setPlainText(text.text() if text else "")
        self.review_czech.blockSignals(False)
        self._review_note_dirty = False
        self._review_set_enabled()

    def _review_output_dir(self, video=None):
        video = Path(video or self._review_video_path)
        output = Path(self.output.text()) if self.output.text() else None
        if output is not None and output.name.casefold() == "output":
            if video.parent.resolve() in (output.resolve(), output.parent.resolve()):
                return output
        return None

    def _review_czech_edited(self):
        # Keep the selected line stable while typing a correction.
        if self.review_player.playbackState() == QMediaPlayer.PlaybackState.PlayingState:
            self.review_player.pause()
        row = self.review_segment.currentIndex()
        if row < 0 or row >= len(self.segments):
            return
        item = self.table.item(row, 4)
        if item is not None:
            value = self.review_czech.toPlainText()
            if value != item.text():
                item.setText(value)  # triggers the existing checkpoint/autosave
                self.review_segment.setItemText(
                    row, f"{self.segments[row]['id']}  {value[:65]}"
                )
                self.review_status.setText("Český text změněn – při opravě se znovu vytvoří jen potřebné hlasy.")

    def _review_note_edited(self, *_):
        if not self._review_video_path or self._review_note_id is None:
            return
        self._review_note_dirty = True
        self.review_status.setText("Poznámka změněna – automaticky ukládám…")
        self._review_note_timer.start()

    def _review_flush_note(self):
        if not self._review_note_dirty:
            return True
        self._review_note_timer.stop()
        sid = self._review_note_id
        if sid is None or not self._review_video_path:
            return False
        notes = dict(self._review_notes)
        notes[sid] = {
            "type": self.review_type.currentData(),
            "note": self.review_note.toPlainText().strip(),
            "position_ms": self.review_player.position(),
        }
        try:
            path = save_review(self._review_video_path, notes, self._review_output_dir())
        except (OSError, ValueError) as exc:
            self.review_status.setText(f"POZOR – poznámka není uložená: {exc}")
            return False
        self._review_notes = load_review(self._review_video_path, self._review_output_dir())
        self._review_note_dirty = False
        self._review_refresh_issues()
        self.review_status.setText(
            f"Uloženo: replika {sid} • {len(notes)} označených • {path.name}"
        )
        return True

    def _review_show_saved_folder(self):
        if self._review_video_path:
            path = review_path(self._review_video_path, self._review_output_dir())
            if path.parent.is_dir():
                os.startfile(str(path.parent))

    def _review_select_current(self):
        milliseconds = self.review_player.position()
        position = milliseconds / 1000.0
        for idx, seg in enumerate(self.segments):
            if float(seg["start"]) <= position <= float(seg["end"]):
                self.review_segment.setCurrentIndex(idx)
                # The "find in current time" action must preserve the exact
                # audible position so pronunciation errors can be marked.
                self.review_player.setPosition(milliseconds)
                return

    def _review_jump_to_issue(self, row, _column):
        sid_item = self.review_issues.item(row, 0)
        if sid_item is None:
            return
        index = self.review_segment.findData(sid_item.text())
        if index >= 0:
            self.review_segment.setCurrentIndex(index)
            self._review_seek_to_selected()

    def _review_seek_to_selected(self):
        idx = self.review_segment.currentIndex()
        if 0 <= idx < len(self.segments):
            self.review_player.setPosition(max(0, int(float(self.segments[idx]["start"]) * 1000)))

    def _review_save_issue(self):
        sid = self.review_segment.currentData()
        if not self._review_video_path or sid is None:
            return
        notes = dict(self._review_notes)
        notes[str(sid)] = {
            "type": self.review_type.currentData(),
            "note": self.review_note.toPlainText().strip(),
            "position_ms": self.review_player.position(),
        }
        try:
            path = save_review(self._review_video_path, notes)
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, APP_NAME, f"Poznámku nelze uložit: {exc}")
            return
        self._review_notes = load_review(self._review_video_path)
        self._review_note_id = str(sid)
        self._review_note_dirty = False
        self._review_note_timer.stop()
        self._review_refresh_issues()
        self.review_status.setText(f"Uloženo: replika {sid} • {path}")

    def _review_remove_issue(self):
        self._review_note_dirty = False
        self._review_note_timer.stop()
        sid = self.review_segment.currentData()
        if not self._review_video_path or sid is None or str(sid) not in self._review_notes:
            return
        notes = dict(self._review_notes)
        del notes[str(sid)]
        try:
            save_review(self._review_video_path, notes, self._review_output_dir())
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, APP_NAME, f"Poznámku nelze odstranit: {exc}")
            return
        self._review_notes = notes
        self._review_note_dirty = False
        self._review_note_timer.stop()
        self._review_refresh_issues()
        self._review_segment_changed(self.review_segment.currentIndex())
        self.review_status.setText(f"Označení odebráno. Uloženo do {review_path(self._review_video_path, self._review_output_dir())}")

    def _review_refresh_issues(self):
        self.review_issues.setRowCount(len(self._review_notes))
        for row, (sid, issue) in enumerate(sorted(self._review_notes.items())):
            values = (
                sid, ISSUE_TYPES.get(issue["type"], issue["type"]),
                self._review_time(issue["position_ms"]), issue["note"],
            )
            for col, value in enumerate(values):
                item = QTableWidgetItem(str(value))
                item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
                self.review_issues.setItem(row, col, item)

    def _review_prepare_fixes(self):
        """Reuse every unchanged take; new seed only for marked speech defects."""
        if not self._review_flush_note():
            QMessageBox.warning(self, APP_NAME, "Nejdřív se musí uložit poznámky.")
            return
        if not self.segments or not self._review_video_path:
            return
        try:
            p = self._guide_params()
            if not self._guide_ready or self._guide_input_snapshot != input_identity(p):
                raise ValueError("Projekt nemá obnovitelný scénář. Otevřete původní projekt s Input a Output.")
            source_stem = Path(p["video"]).stem
            rendered_name = Path(self._review_video_path).name
            if not (rendered_name == f"{source_stem}_CZE_DUB.mp4"
                    or rendered_name.startswith(source_stem + "_")):
                raise ValueError("Otevřené video nepatří aktuálnímu projektu. Otevřete správnou projektovou složku.")
            seed_types = {"pronunciation", "voice", "artifact"}
            affected = []
            manual = []
            for seg in self.segments:
                issue = self._review_notes.get(str(seg["id"]))
                if not issue:
                    continue
                if issue["type"] in seed_types:
                    seg["seed_variant"] = int(seg.get("seed_variant", 0)) + 1
                    affected.append(str(seg["id"]))
                elif issue["type"] in {"timing", "volume", "other"}:
                    manual.append(str(seg["id"]))
            rows = self._table_to_segments()
            changed = scenario_digest(rows) != self._guide_rendered_digest
            if not changed and not affected:
                QMessageBox.information(self, APP_NAME,
                    "Zatím nejsou žádné změněné české texty ani označené hlasové chyby. "
                    "Poznámky k časování a hlasitosti zůstávají uložené k ruční kontrole.")
                return
            save_checkpoint(p, rows, reviewed=False)
            self._guide_review_digest = ""
            self._guide_cloud_ready = False
            self._guide_review_status_update()
            self.guide_status.setText(
                f"Opravy připraveny. Nový seed: {', '.join(affected) or 'žádný'}. "
                f"Další krok: potvrdit texty a exportovat pouze hlasy mimo cache."
            )
            if manual:
                self._log(f"Opravy vyžadující ruční kontrolu časování/hlasitosti: {', '.join(manual)}")
            self.tabs.setCurrentWidget(self.guide_tab)
            self._wizard_refresh()
        except (OSError, ValueError, KeyError) as exc:
            QMessageBox.warning(self, APP_NAME, str(exc))

    def _review_edit_script(self):
        idx = self.review_segment.currentIndex()
        if idx < 0 or idx >= len(self.segments):
            return
        self.tabs.setCurrentWidget(self.script_tab)
        self.table.setCurrentCell(idx, 4)
        self.scenario_czech.setFocus()

    def _build_guide(self):
        self.guide_tab = QWidget()
        lay = QVBoxLayout(self.guide_tab)
        heading = QLabel("DUBBER • Průvodce dabingem")
        heading.setStyleSheet("font-size: 24px; font-weight: bold; padding: 12px;")
        lay.addWidget(heading)
        intro = QLabel("1. Projekt a hlas  →  2. Překlad  →  3. Kontrola scénáře  →  4. Kaggle  →  5. Video")
        intro.setWordWrap(True)
        lay.addWidget(intro)
        self.guide_project_btn = QPushButton("1. Otevřít projektovou složku…")
        self.guide_project_btn.clicked.connect(self._guide_open)
        lay.addWidget(self.guide_project_btn)
        self.guide_inputs = QLabel("Vyberte složku s podklady v Input.")
        self.guide_inputs.setWordWrap(True)
        lay.addWidget(self.guide_inputs)
        form = QFormLayout()
        self.guide_voice = QComboBox()
        self.guide_voice.currentTextChanged.connect(self._guide_voice_changed)
        form.addRow("Hlas", self.guide_voice)
        self.guide_alignment = QComboBox()
        self.guide_alignment.addItem("Významové párování pomocí AI (doporučeno)", "ai")
        self.guide_alignment.addItem("Lokální párování podle textu a interpunkce", "local")
        self.guide_alignment.setToolTip(
            "Pouze při kombinaci EN VTT + CZ SRT. AI vybere hranice existujícího českého textu; "
            "nepřepisuje překlad. Výsledky dávek se ukládají do Output."
        )
        form.addRow("Přiřazení překladu", self.guide_alignment)
        self.guide_ai_structure = QCheckBox("AI členění promluv před přiřazením překladu (doporučeno)")
        self.guide_ai_structure.setChecked(True)
        self.guide_ai_structure.setToolTip(
            "AI navrhne spojení sousedních časovaných jednotek podle významu. "
            "Časové značky ani text nepřepisuje. Neznámé hlasy je třeba zkontrolovat."
        )
        form.addRow("AI struktura", self.guide_ai_structure)
        self.guide_group_short = QCheckBox("Spojit krátké sousední VTT promluvy (lokální alternativa)")
        self.guide_group_short.setChecked(True)
        self.guide_group_short.setToolTip(
            "Po přiřazení textu spojí blízké promluvy stejného mluvčího. "
            "Pokud VTT neobsahuje mluvčí a video má více hlasů, volbu raději vypněte."
        )
        form.addRow("Členění promluv", self.guide_group_short)
        self.guide_ai_structure.toggled.connect(lambda _: self._wizard_refresh())
        self.guide_structure_preview = QPushButton("Porovnat poslední návrh AI členění s původními hranicemi…")
        self.guide_structure_preview.clicked.connect(self._show_structure_comparison)
        form.addRow("", self.guide_structure_preview)
        self.guide_ai_polish = QCheckBox(
            "Vylepšit existující český překlad přes OpenAI (jinak použít původní znění)"
        )
        self.guide_ai_polish.setChecked(False)
        self.guide_ai_polish.setToolTip(
            "Pokud chybí české SRT, AI musí překlad vytvořit vždy. "
            "Tato volba ovládá pouze vylepšování již dodaného CZ SRT při přípravě nového scénáře."
        )
        form.addRow("Český překlad", self.guide_ai_polish)
        self.guide_translation_hint = QLabel("")
        self.guide_translation_hint.setWordWrap(True)
        form.addRow("Způsob zpracování", self.guide_translation_hint)
        self.guide_clip_btn = QPushButton("Vybrat hlas přímo z videa…")
        self.guide_clip_btn.clicked.connect(self._guide_voice_clip)
        form.addRow("", self.guide_clip_btn)
        lay.addLayout(form)
        self.guide_prepare_btn = QPushButton("2. Připravit český scénář")
        self.guide_prepare_btn.clicked.connect(self._guide_prepare)
        lay.addWidget(self.guide_prepare_btn)
        self.guide_reprepare_btn = QPushButton("Připravit nový scénář / pokračovat v AI párování…")
        self.guide_reprepare_btn.clicked.connect(lambda: self._guide_prepare(force=True))
        lay.addWidget(self.guide_reprepare_btn)
        self.guide_review_btn = QPushButton("3. Zkontrolovat a upravit český scénář")
        self.guide_review_btn.clicked.connect(self._guide_open_review)
        lay.addWidget(self.guide_review_btn)
        self.guide_approve_btn = QPushButton("4. Potvrdit scénář a exportovat Kaggle zakázku")
        self.guide_approve_btn.clicked.connect(self._guide_approve_and_export)
        lay.addWidget(self.guide_approve_btn)
        self.guide_review_status = QLabel("Scénář ještě nebyl potvrzen.")
        self.guide_review_status.setWordWrap(True)
        lay.addWidget(self.guide_review_status)
        self.guide_wait = QLabel("Nahrajte pouze dub_job.dubjob do stálého soukromého datasetu, obnovte jeho verzi a spusťte notebook. Soubor .local.json zůstává na PC.")
        self.guide_wait.setWordWrap(True)
        lay.addWidget(self.guide_wait)
        self.guide_kaggle_btn = QPushButton("Otevřít Kaggle")
        self.guide_kaggle_btn.clicked.connect(lambda: webbrowser.open("https://www.kaggle.com/code"))
        self.guide_folder_btn = QPushButton("Otevřít Output")
        self.guide_folder_btn.clicked.connect(self._guide_open_output)
        lay.addWidget(self.guide_kaggle_btn)
        lay.addWidget(self.guide_folder_btn)
        self.guide_import_btn = QPushButton("5. Načíst výsledek z Kaggle a dokončit")
        self.guide_import_btn.clicked.connect(self._guide_import)
        lay.addWidget(self.guide_import_btn)
        self.guide_finish_btn = QPushButton("Sestavit z již dostupných hlasů (cache)")
        self.guide_finish_btn.clicked.connect(self._guide_finish)
        lay.addWidget(self.guide_finish_btn)
        self.guide_reading_status = QLabel("Čtenářské titulky: nepřipraveny")
        self.guide_reading_status.setWordWrap(True)
        lay.addWidget(self.guide_reading_status)
        self.guide_cloud_status = QLabel("Kaggle: čeká na zakázku")
        self.guide_cloud_status.setWordWrap(True)
        lay.addWidget(self.guide_cloud_status)
        self.guide_status = QLabel("")
        self.guide_status.setWordWrap(True)
        lay.addWidget(self.guide_status)
        self.wizard_next_btn = QPushButton("Pokračovat →")
        self.wizard_next_btn.clicked.connect(self._wizard_continue)
        lay.addWidget(self.wizard_next_btn)
        self.guide_publish_retry_btn = QPushButton("Dokončit uložení vytvořeného videa z Output →")
        self.guide_publish_retry_btn.clicked.connect(self._guide_retry_publication)
        lay.addWidget(self.guide_publish_retry_btn)
        self.wizard_advanced_btn = QPushButton("Pokročilé nástroje…")
        self.wizard_advanced_btn.clicked.connect(self._wizard_open_advanced)
        lay.addWidget(self.wizard_advanced_btn)
        lay.addStretch(1)
        self.tabs.addTab(self.guide_tab, "Průvodce")
        for field in (self.video, self.en_srt, self.en_vtt, self.cz_srt, self.tr_en, self.tr_cz, self.output):
            field.changed.connect(self._refresh_guide)
        self.xtts_profile.currentTextChanged.connect(lambda _: self._refresh_guide())

    def _guide_visibility(self):
        if not hasattr(self, "guide_tab") or not hasattr(self, "review_tab"):
            return
        for widget in (self.guide_prepare_btn, self.guide_review_btn,
                       self.guide_approve_btn, self.guide_import_btn):
            widget.hide()  # actions are routed through the single Continue button
        # Hide background utilities unless the user explicitly opens them.
        for widget in (self.input_tab, self.queue_tab):
            self.tabs.setTabVisible(self.tabs.indexOf(widget), self._advanced_mode)
        if hasattr(self, "scenario_advanced_actions"):
            self.scenario_advanced_actions.setVisible(self._advanced_mode)
        self._wizard_refresh()

    def _wizard_open_advanced(self):
        self._advanced_mode = not self._advanced_mode
        self._guide_visibility()
        if self._advanced_mode:
            self.tabs.setCurrentWidget(self.input_tab)
        else:
            self.tabs.setCurrentWidget(self.guide_tab)

    def _wizard_stage(self):
        if not self.video.text() or not Path(self.video.text()).is_file():
            return "project"
        if not self.segments:
            return "prepare"
        digest = scenario_digest(self._table_to_segments())
        if digest != self._guide_review_digest:
            return "review"
        video_ready = bool(self._review_video_path and Path(self._review_video_path).is_file())
        if video_ready and digest == self._guide_rendered_digest:
            return "video"
        # A previous completed video must never conceal newly edited lines.
        if digest != self._guide_exported_digest:
            return "export"
        if self._guide_cloud_ready:
            return "finish"
        if self.output.text() and (Path(self.output.text()) / "dub_job.dubjob").is_file():
            return "import"
        return "export"

    def _wizard_refresh(self):
        if not hasattr(self, "wizard_next_btn"):
            return
        stage = self._wizard_stage()
        labels = {
            "project": "Otevřít projekt →",
            "prepare": "Pokračovat – připravit český scénář →",
            "review": "Pokračovat – zkontrolovat český text →",
            "export": "Pokračovat – vytvořit Kaggle zakázku →",
            "import": "Pokračovat – načíst výsledek Kaggle →",
            "finish": "Pokračovat – sestavit video z cache →",
            "video": "Pokračovat – zkontrolovat hotové video →",
        }
        self.wizard_next_btn.setText(labels[stage])
        self.wizard_next_btn.setEnabled(not self._wizard_busy and self.thread is None and not self.queue_active)
        if hasattr(self, "guide_reprepare_btn"):
            self.guide_reprepare_btn.setVisible(stage != "project")
            self.guide_reprepare_btn.setEnabled(not self._wizard_busy and not self.queue_active)
        if hasattr(self, "guide_alignment"):
            self.guide_alignment.setEnabled(bool(self.cz_srt.text() and self.en_vtt.text())
                                            and not self._wizard_busy)
        if hasattr(self, "guide_ai_structure"):
            self.guide_ai_structure.setEnabled(bool(self.en_vtt.text()) and not self._wizard_busy)
        if hasattr(self, "guide_group_short"):
            self.guide_group_short.setEnabled(bool(self.en_vtt.text()) and not self._wizard_busy
                                              and not self.guide_ai_structure.isChecked())
        if hasattr(self, "guide_structure_preview"):
            self.guide_structure_preview.setEnabled(bool(self.output.text())
                and (Path(self.output.text())/"ai_structure_comparison.json").is_file()
                and not self._wizard_busy)
        if hasattr(self, "guide_kaggle_btn"):
            cloud_step = stage == "import"
            for item in (self.guide_kaggle_btn, self.guide_folder_btn, self.guide_wait):
                item.setVisible(cloud_step)
            self.guide_finish_btn.setVisible(cloud_step and self._guide_reading_ready)
        if hasattr(self, "guide_project_btn"):
            self.guide_project_btn.setText("Změnit projekt…" if stage != "project" else "Otevřít projekt…")
        if hasattr(self, "guide_publish_retry_btn"):
            self.guide_publish_retry_btn.setVisible(
                self._publication_candidate() is not None and
                not self._wizard_busy and not self._publish_launch_pending
            )

    def _wizard_continue(self):
        stage = self._wizard_stage()
        if stage == "project":
            self._guide_open()
        elif stage == "prepare":
            self._guide_prepare()
        elif stage == "review":
            self._guide_open_review()
        elif stage == "export":
            self._guide_approve_and_export()
        elif stage == "import":
            self._guide_import()
        elif stage == "finish":
            self._guide_finish()
        elif stage == "video":
            self.tabs.setCurrentWidget(self.review_tab)

    def _wizard_confirm_scenario(self):
        if not self.segments:
            QMessageBox.information(self, APP_NAME, "Nejdřív připravte český scénář.")
            return
        self._guide_approve_and_export()
        if self._guide_review_digest and scenario_digest(self._table_to_segments()) == self._guide_review_digest:
            self.tabs.setCurrentWidget(self.guide_tab)
        self._wizard_refresh()

    def _refresh_guide(self):
        if not hasattr(self, "guide_inputs"):
            return
        wanted = self.xtts_profile.currentText()
        profiles = self.profile_store.available()
        self.guide_voice.blockSignals(True)
        self.guide_voice.clear()
        self.guide_voice.addItems(sorted(name for name, p in profiles.items() if p.reference_wav and Path(p.reference_wav).is_file() and not p.builtin_speaker))
        self.guide_voice.setCurrentIndex(self.guide_voice.findText(wanted))
        self.guide_voice.blockSignals(False)
        fields = (("Video",self.video),("EN SRT",self.en_srt),("EN VTT",self.en_vtt),
                  ("CZ SRT",self.cz_srt),("EN přepis",self.tr_en),("CZ přepis",self.tr_cz))
        self.guide_inputs.setText("\n".join(f"{name}: {Path(field.text()).name if field.text() else '—'}" for name,field in fields)
                                  + "\nOutput: " + self.output.text())
        if self.cz_srt.text() and self.en_vtt.text():
            self.guide_translation_hint.setText(
                "Český text = CZ SRT; časování = EN VTT. "
                "Párování a volitelná AI úprava jsou oddělené; výsledek vždy zkontrolujte."
            )
        elif self.cz_srt.text():
            self.guide_translation_hint.setText(
                "Český text i časování = CZ SRT (není dostupné VTT)."
            )
        else:
            self.guide_translation_hint.setText(
                "Chybí české SRT: OpenAI vytvoří český překlad anglického podkladu."
            )
        self._wizard_refresh()

    def _guide_voice_changed(self, name):
        if name:
            self.xtts_profile.setCurrentText(name)

    def _guide_open(self):
        folder = QFileDialog.getExistingDirectory(self, "Vyberte projekt nebo Input",
                                                  str(Path(self.output.text()).parent) if self.output.text() else "")
        if not folder or not self._apply_project_folder(folder):
            return
        self.tabs.setCurrentWidget(self.guide_tab)
        self._refresh_guide()

    def _show_structure_comparison(self):
        try:
            data = json.loads((Path(self.output.text())/"ai_structure_comparison.json")
                              .read_text(encoding="utf-8"))
            groups = data["rows"]
            lines = [f"Poslední AI návrh: {sum(len(g['original']) for g in groups)} "
                     f"vstupních časovaných jednotek → {len(groups)} promluv.",
                     "Porovnání vychází z poslední dokončené analýzy VTT, nikoli z ručních úprav scénáře.", ""]
            for group in groups:
                lines.append(f"{group['id']}  {seconds_to_ts(group['start'])} – "
                             f"{seconds_to_ts(group['end'])}  {group['speaker'] or 'Neznámý mluvčí'}")
                for unit in group["original"]:
                    lines.append(f"  {unit['id']}  {seconds_to_ts(unit['start'])} – "
                                 f"{seconds_to_ts(unit['end'])}: {unit['text']}")
                lines.append("  → " + group["text"])
                if group.get("warning"):
                    lines.append("  VAROVÁNÍ: " + group["warning"])
                lines.append("")
            dialog = QDialog(self)
            dialog.setWindowTitle("Porovnání členění promluv")
            dialog.resize(950, 650)
            layout = QVBoxLayout(dialog)
            view = QPlainTextEdit()
            view.setReadOnly(True)
            view.setPlainText("\n".join(lines))
            layout.addWidget(view)
            buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
            buttons.rejected.connect(dialog.reject)
            layout.addWidget(buttons)
            dialog.exec()
        except (OSError, ValueError, KeyError, TypeError) as exc:
            QMessageBox.warning(self, APP_NAME, f"Návrh členění nelze načíst: {exc}")

    def _guide_open_output(self):
        if self.output.text() and Path(self.output.text()).is_dir():
            os.startfile(str(Path(self.output.text())))
        else:
            QMessageBox.information(self, APP_NAME, "Nejdříve otevřete projekt.")

    def _guide_voice_clip(self):
        if not self.video.text():
            QMessageBox.warning(self, APP_NAME, "Nejprve vyberte video.")
            return
        try:
            dialog = VoiceClipDialog(self.video.text(), self)
            if dialog.exec() != QDialog.DialogCode.Accepted:
                return
            name = dialog.name.text().strip()
            if not name or name in self.profile_store.available():
                raise ValueError("Zadejte nový, jedinečný název hlasu.")
            directory = (Path(self.xtts_home.text() or default_xtts_home()) / "voices"
                         if dialog.persist.isChecked() else Path(self.output.text()) / "voices")
            if not dialog.persist.isChecked() and not self.output.text():
                raise ValueError("Nejprve vyberte projekt.")
            dst = directory / (uuid.uuid4().hex + ".wav")
            extract_voice_clip(self.video.text(), dst, dialog.start.value(), dialog.duration.value())
            # Both modes register a local profile so existing workers can resolve it.
            # The unchecked mode stores the actual WAV only in the project Output.
            self.profile_store.upsert(XttsVoiceProfile(name=name, reference_wav=str(dst.resolve())))
            self._refresh_profiles()
            self.xtts_profile.setCurrentText(name)
            self._refresh_guide()
        except Exception as exc:
            QMessageBox.warning(self, APP_NAME, str(exc))

    def _guide_params(self):
        p = self._params()
        video = Path(p["video"])
        out = Path(p["output_dir"])
        if not p["video"] or not p["output_dir"] or not video.is_file():
            raise ValueError("Nejdříve načtěte projektové video.")
        if out.name.casefold() != "output" or video.parent.name.casefold() != "input" or video.parent.parent.resolve() != out.parent.resolve():
            raise ValueError("Průvodce vyžaduje složky Input a Output stejného projektu.")
        if not p["en_srt"] and not p["en_vtt"]:
            raise ValueError("Pro finální originální titulky je potřeba EN SRT nebo VTT.")
        name = self.guide_voice.currentText()
        if not name:
            raise ValueError("Vyberte hlas s referenční WAV.")
        self.xtts_profile.setCurrentText(name)
        self.tts_provider.setCurrentIndex(self.tts_provider.findData("moss"))
        self.segment_limit.setValue(0)
        self.cache_enabled.setChecked(True)
        p = self._params()
        p.update(guided=True, only_final_video=False)
        return p

    def _guide_review_status_update(self):
        if not hasattr(self, "guide_review_status"):
            return
        current = scenario_digest(self._table_to_segments()) if self.segments else ""
        approved = bool(current and current == self._guide_review_digest)
        self.guide_review_status.setText(
            "Scénář potvrzen – připraven k exportu." if approved else
            "Scénář čeká na kontrolu a potvrzení (nebo byl změněn)."
        )
        self._wizard_refresh()

    def _scenario_selection_changed(self, row, column, previous_row, previous_column):
        if not hasattr(self, "scenario_source"):
            return
        selected = 0 <= row < len(self.segments)
        original = self.segments[row].get("source_text", "") if selected else ""
        item = self.table.item(row, 4) if selected else None
        czech = item.text() if item is not None else ""
        self.scenario_source.setPlainText(original)
        self.scenario_czech.blockSignals(True)
        self.scenario_czech.setPlainText(czech)
        self.scenario_czech.setEnabled(selected)
        self.scenario_czech.blockSignals(False)

    def _scenario_czech_edited(self):
        if getattr(self, "_filling_scenario_table", False):
            return
        row = self.table.currentRow()
        if row < 0 or row >= len(self.segments):
            return
        item = self.table.item(row, 4)
        if item is None:
            return
        new_text = self.scenario_czech.toPlainText()
        if item.text() != new_text:
            item.setText(new_text)  # triggers the existing checkpoint/autosave logic

    def _guide_draft_changed(self):
        self._guide_review_digest = ""
        self._guide_review_status_update()
        try:
            p = self._params()
            if self._guide_ready and self._guide_input_snapshot and input_identity(p) == self._guide_input_snapshot:
                save_checkpoint(p, self._table_to_segments(), reviewed=False)
                self._log("Kontrola scénáře: upravené texty automaticky uloženy do projektu.")
            elif self.video.text() and self.output.text() and self.segments:
                # Older non-guided projects still need durable inline edits.
                draft = Path(self.output.text()) / "corrected_scenario.json"
                draft.parent.mkdir(parents=True, exist_ok=True)
                write_scenario(draft, self.video.text(), self._table_to_segments())
                self._log(f"Kontrola scénáře: opravy staršího projektu uloženy: {draft}")
        except (OSError, ValueError, KeyError) as exc:
            self._log(f"Kontrola scénáře: automatické uložení se nezdařilo: {exc}")

    def _on_scenario_item_changed(self, item):
        if getattr(self, "_filling_scenario_table", False) or item.column() not in (4, 5):
            return
        if 0 <= item.row() < len(self.segments):
            if item.column() == 4:
                self.segments[item.row()]["locked_text"] = False
                if self.table.currentRow() == item.row() and hasattr(self, "scenario_czech"):
                    if self.scenario_czech.toPlainText() != item.text():
                        self.scenario_czech.blockSignals(True)
                        self.scenario_czech.setPlainText(item.text())
                        self.scenario_czech.blockSignals(False)
            self._guide_draft_changed()

    def _undo_last_ai_revision(self):
        if self.thread and self.thread.isRunning():
            return
        history = Path(self.output.text()) / "scenario_history"
        versions = sorted(history.glob("before_ai_revision_*.json"), reverse=True)
        if not versions:
            QMessageBox.information(self, APP_NAME, "Žádná předchozí AI revize není uložená.")
            return
        previous = versions[0]
        if QMessageBox.question(
            self, APP_NAME,
            f"Obnovit české texty před poslední AI revizí?\\n{previous.name}\\n"
            "Současná verze se pro jistotu také zazálohuje."
        ) != QMessageBox.StandardButton.Yes:
            return
        try:
            restored = read_scenario(previous)
            if Path(restored["video"]).resolve() != Path(self.video.text()).resolve():
                raise ValueError("Historie patří jinému videu.")
            current = history / ("before_ai_undo_" +
                        datetime.now().strftime("%Y%m%d_%H%M%S_%f") + ".json")
            write_scenario(current, self.video.text(), self._table_to_segments())
            self._fill_table(restored["segments"])
            self._guide_draft_changed()
            previous.rename(history / ("restored_" + previous.name))
            self._log(f"AI revize: obnovena předchozí verze {previous.name}.")
        except (OSError, ValueError, KeyError) as exc:
            QMessageBox.warning(self, APP_NAME, f"Nepodařilo se obnovit scénář: {exc}")

    def _rewrite_scenario_with_ai(self):
        if self.thread and self.thread.isRunning():
            return
        if not self.segments:
            QMessageBox.information(self, APP_NAME, "Nejdřív připravte český scénář.")
            return
        instruction = self.scenario_ai_instruction.toPlainText().strip()
        if not instruction:
            QMessageBox.information(self, APP_NAME, "Zadejte společnou instrukci pro AI revizi.")
            return
        p = self._params()
        if not p["api_key"]:
            QMessageBox.warning(self, APP_NAME, "AI revize vyžaduje nastavený OpenAI API klíč.")
            return
        if not p.get("output_dir"):
            QMessageBox.warning(self, APP_NAME, "Nejdřív nastavte výstupní složku pro checkpoint a zálohu.")
            return
        answer = QMessageBox.question(
            self, APP_NAME,
            f"Poslat všech {len(self.segments)} replik OpenAI s jednou instrukcí?\\n"
            "Původní scénář se při úspěchu uloží do Output/scenario_history. "
            "Dokončené dávky se ukládají do Output/ai_revision_checkpoint.json. "
            "Při stejné instrukci a scénáři lze pokračovat. "
            "Časování a hlasy zůstanou beze změny. Nový text je nutné znovu potvrdit."
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        p["global_review_instruction"] = instruction
        self._ai_revise_pending = True
        self._ai_revise_applied = False
        self._guided_action = "rewrite_all"
        self._start_worker("rewrite_all", p, segments=self._table_to_segments())

    def _guide_open_review(self):
        if not self._guide_ready or not self.segments:
            QMessageBox.information(self, APP_NAME, "Nejdřív připravte český scénář.")
            return
        self.tabs.setCurrentIndex(1)
        self.table.setCurrentCell(0, 4)
        self.table.setFocus()
        self._log("Kontrola scénáře: upravte české texty v tabulce a poté je potvrďte v průvodci.")

    def _guide_approve_and_export(self):
        try:
            p = self._guide_params()
            if not self._guide_ready or self._guide_input_snapshot != input_identity(p):
                raise ValueError("Vstupy se změnily. Připravte scénář znovu.")
            rows = self._table_to_segments()
            if not rows or any(not row["czech_text"].strip() for row in rows):
                raise ValueError("Každá replika musí mít český text.")
            digest = scenario_digest(rows)
            if digest != self._guide_review_digest:
                answer = QMessageBox.question(
                    self, APP_NAME,
                    f"Potvrdit aktuální český scénář ({len(rows)} replik)?\n"
                    "Do Kaggle se zařadí jen repliky, pro které chybí použitelný hlas v cache.\n"
                    "Ostatní již hotové hlasy zůstanou zachované.",
                )
                if answer != QMessageBox.StandardButton.Yes:
                    return
            save_checkpoint(p, rows, reviewed=True)
            self._guide_review_digest = digest
            self._guide_review_status_update()
            self._guide_export()
        except Exception as exc:
            QMessageBox.warning(self, APP_NAME, str(exc))

    def _guide_prepare(self, force=False):
        try:
            p = self._guide_params()
            if not self._validate_params(p, "prepare"):
                return
            state = load_checkpoint(p)
            if self.segments and self._guide_ready and state and not force:
                self._guide_open_review()
                return
            if force and self.segments:
                if QMessageBox.question(self, APP_NAME,
                    "Připravit scénář znovu? Současné texty se zazálohují. "
                    "Shodné dokončené AI dávky se obnoví z checkpointu. "
                    "Nový scénář je nutné znovu potvrdit."
                ) != QMessageBox.StandardButton.Yes:
                    return
                history = Path(p["output_dir"]) / "scenario_history"
                history.mkdir(parents=True, exist_ok=True)
                write_scenario(history / ("before_reprepare_" +
                    datetime.now().strftime("%Y%m%d_%H%M%S_%f") + ".json"),
                    p["video"], self._table_to_segments())
            self._guide_review_digest = ""
            self._guide_review_status_update()
            self._guide_ready = False
            self._guide_reading_ready = False
            self._guide_cloud_ready = False
            self.guide_reading_status.setText("Čtenářské titulky: čekají na scénář")
            self.guide_cloud_status.setText("Kaggle: čeká na potvrzený scénář")
            self._guide_export_after_prepare = False
            self._guided_action = "prepare"
            self._start_worker("prepare", p)
        except Exception as exc:
            QMessageBox.warning(self, APP_NAME, str(exc))

    def _guide_export(self):
        p = self._guide_params()
        if not self._guide_ready or self._guide_input_snapshot != input_identity(p):
            raise ValueError("Vstupy se změnily. Připravte scénář znovu.")
        out = Path(p["output_dir"])
        rows = self._table_to_segments()
        if not self._guide_review_digest or scenario_digest(rows) != self._guide_review_digest:
            raise ValueError("Scénář nebyl potvrzen. Zkontrolujte a potvrďte české texty.")
        save_checkpoint(p, rows, reviewed=True)
        summary = export_job(out / "dub_job.dubjob", *self._cloud_context())
        mark_checkpoint_digest(p, "exported_digest", scenario_digest(rows))
        self._guide_exported_digest = scenario_digest(rows)
        self._log(f"Kaggle: exportováno {summary['exported']}, v cache {summary['skipped']}.")
        if summary.get("cloud_protocol") == "RC2":
            self._log("Kaggle RC2: zakázka obsahuje individuální seedy opravovaných replik.")
            self._log("POZOR: starý Kaggle RC1 notebook ji nepodporuje; použijte notebooks/kaggle_rc2_runner.py.")
        self._wizard_refresh()
        self._on_job_ready(summary)
        if not self._guide_reading_ready:
            self._guided_action = "reading"
            self._start_worker("reading", p)
        elif self._guide_cloud_ready:
            self._guide_finish()

    @Slot(object)
    def _on_job_ready(self, summary):
        self._guide_cloud_ready = not bool(summary["exported"])
        if summary["exported"]:
            self.guide_cloud_status.setText(f"Kaggle: {summary['exported']} replik připraveno – čeká na import.")
            self.guide_status.setText("Zakázka je připravena. Nahrajte dub_job.dubjob do Kaggle.")
            self.tabs.setCurrentWidget(self.guide_tab)
            # Non-modal notification: translation continues in the worker.
            details = ("Kaggle zakázka RC2 obsahuje opravy s individuálním seedem.\\n"
                       "Vyžaduje nový Kaggle RC2 runner; původní notebook RC1 není kompatibilní."
                       if summary.get("cloud_protocol") == "RC2"
                       else "Kaggle zakázka je připravena. Můžete ji nahrát.")
            self._job_notice = QMessageBox(QMessageBox.Icon.Information, APP_NAME,
                details, QMessageBox.StandardButton.Ok, self)
            self._job_notice.setModal(False)
            self._job_notice.show()
        else:
            self.guide_cloud_status.setText("Kaggle: všechny repliky jsou v cache.")
        if not self._guide_reading_ready:
            self.guide_reading_status.setText("Čtenářské titulky: překládám…")
            self.progress.setRange(0, 0)

    @Slot(str)
    def _on_reading_progress(self, text):
        self.guide_reading_status.setText(text)
        match = re.search(r"dávka (\d+)/(\d+)", text)
        if match:
            self.progress.setRange(0, int(match.group(2)))
            self.progress.setValue(max(0, int(match.group(1))-1))

    def _guide_import(self):
        try:
            p = self._guide_params()
            if not self._guide_ready or self._guide_input_snapshot != input_identity(p):
                raise ValueError("Vstupy se změnily nebo chybí scénář. Připravte zakázku znovu.")
            if not self._guide_review_digest or scenario_digest(self._table_to_segments()) != self._guide_review_digest:
                raise ValueError("Český scénář je od posledního exportu změněn. Potvrďte a znovu exportujte Kaggle zakázku.")
            out = Path(p["output_dir"])
            job = out / "dub_job.dubjob"
            if not job.is_file():
                raise ValueError("Nejdříve připravte zakázku.")
            filename, _ = QFileDialog.getOpenFileName(self, "Výsledek Kaggle", str(out), "Výsledek (*.zip *.dubresult)")
            if not filename:
                return
            context = self._cloud_context()
            summary = import_result(job, filename, *context)
            # Archive result before replacing the input package during repair.
            archive = out / Path(filename).name
            if Path(filename).resolve() != archive.resolve():
                shutil.copy2(filename, archive)
            self._log(f"Kaggle: import {summary['imported']}, přeskočeno {summary['skipped']}, chybné {summary['failed']}.")
            if summary["failed"] or summary["skipped"]:
                self._guide_export()
            else:
                self._guide_finish()
        except Exception as exc:
            QMessageBox.warning(self, APP_NAME, str(exc))

    def _publication_candidate(self):
        """Detect a completed Output render newer than the published project MP4."""
        if not self.output.text() or not self.video.text():
            return None
        output = Path(self.output.text())
        if output.name.casefold() != "output" or not output.is_dir():
            return None
        stem = Path(self.video.text()).stem
        choices = [
            p for p in output.glob(stem + "_*_CZ_dubbed.mp4")
            if p.is_file()
        ]
        if not choices:
            return None
        newest = max(choices, key=lambda p: p.stat().st_mtime_ns)
        published = output.parent / (stem + "_CZE_DUB.mp4")
        if published.is_file() and newest.stat().st_mtime_ns <= published.stat().st_mtime_ns:
            return None
        if not all((output / name).is_file() for name in (ORIGINAL, READING)):
            return None
        return newest

    def _guide_retry_publication(self):
        if self._publish_launch_pending or (self.thread and self.thread.isRunning()):
            return
        candidate = self._publication_candidate()
        if candidate is None:
            QMessageBox.information(self, APP_NAME,
                "V Output není novější dokončené video k publikování.")
            return
        answer = QMessageBox.question(
            self, APP_NAME,
            f"Dokončit publikování hotového videa bez další syntézy?\\n\\n"
            f"Soubor: {candidate.name}\\n"
            "Původní finální soubor a titulky se před výměnou archivují.",
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        if not self._release_video_for_publish():
            return
        self._publish_launch_pending = True
        self._wizard_busy = True
        self._wizard_refresh()
        QTimer.singleShot(350, lambda: self._complete_publication(candidate))

    def _complete_publication(self, candidate):
        try:
            p = self._guide_params()
            result = publish_outputs(p, {"video": str(candidate)})
            try:
                digest = scenario_digest(self._table_to_segments())
                mark_checkpoint_digest(p, "rendered_digest", digest)
                self._guide_rendered_digest = digest
            except (OSError, ValueError, KeyError) as exc:
                self._log(f"Publikováno, ale nepodařilo se zaznamenat otisk scénáře: {exc}")
            self._log("Publikování dokončeno bez nové syntézy: " + result["video"])
            self._review_open_video(result["video"])
            self.tabs.setCurrentWidget(self.review_tab)
            QMessageBox.information(self, APP_NAME,
                "Hotové video bylo uloženo. Předchozí verze je v Output/history.")
        except (OSError, ValueError, KeyError) as exc:
            self._log(f"Publikování nedokončeno: {exc}")
            QMessageBox.warning(self, APP_NAME,
                f"Nelze nahradit finální video: {exc}\\n"
                "Ukončete další přehrávače, které mohou soubor používat, a akci opakujte. "
                "Nově vytvořené MP4 v Output zůstalo zachované.")
        finally:
            self._publish_launch_pending = False
            self._wizard_busy = False
            self._wizard_refresh()

    def _release_video_for_publish(self) -> bool:
        """Release FFmpeg/Qt media handles before replacing the published MP4.

        Merely pausing is insufficient on Windows: an open QMediaPlayer source
        can prevent os.replace() even when playback is stopped.
        """
        if not self._review_flush_note():
            QMessageBox.warning(self, APP_NAME,
                "Nelze uložit poznámky. Původní video zůstává otevřené.")
            return False
        self.review_player.stop()
        self.review_player.setSource(QUrl())
        self.review_player.setVideoOutput(None)
        self._log("Publikování: přehrávač uvolnil původní MP4 před sestavením.")
        return True

    def _start_guided_rebuild_after_release(self, params, rows):
        self._publish_launch_pending = False
        self._start_worker("rebuild", params, segments=rows)

    def _guide_finish(self):
        if self._publish_launch_pending or (self.thread and self.thread.isRunning()):
            return
        try:
            p = self._guide_params()
            if not self.segments or not self._guide_ready or self._guide_input_snapshot != input_identity(p):
                raise ValueError("Nejdřív připravte scénář a čtenářské titulky.")
            if not self._guide_reading_ready:
                self._guide_cloud_ready = True
                self._guided_action = "reading"
                self._start_worker("reading", p)
                return
            if not self._validate_params(p, "rebuild"):
                return
            state = load_checkpoint(p)
            if state is None:
                raise ValueError("Vstupy se změnily. Připravte scénář znovu.")
            save_checkpoint(p, self._table_to_segments(),
                            reviewed=bool(self._guide_review_digest and
                                          scenario_digest(self._table_to_segments()) == self._guide_review_digest))
            rows = self._table_to_segments()
            if not self._release_video_for_publish():
                return
            self._guided_action = "finish"
            # Allow Qt's asynchronous FFmpeg backend to close the file handle
            # before the worker tries os.replace() on Windows.
            self._publish_launch_pending = True
            self._wizard_busy = True
            self.wizard_next_btn.setEnabled(False)
            QTimer.singleShot(350, lambda: self._start_guided_rebuild_after_release(p, rows))
        except Exception as exc:
            QMessageBox.warning(self, APP_NAME, str(exc))

    def _open_project_folder(self) -> None:
        if (self.thread and self.thread.isRunning()) or self.queue_active:
            return
        start = str(Path(self.output.text()).parent) if self.output.text() else ""
        folder = QFileDialog.getExistingDirectory(self, "Vyberte projekt nebo Input", start)
        if folder:
            self._apply_project_folder(folder)

    def _apply_project_folder(self, folder: str) -> bool:
        if not self._review_flush_note():
            QMessageBox.warning(self, APP_NAME, "Před změnou projektu nelze uložit poznámky k videu.")
            return False
        try:
            project = discover_project(folder)
            if self.segments and QMessageBox.question(
                self, APP_NAME, "Načtením projektu se vymaže aktuální scénář z okna. Pokračovat?"
            ) != QMessageBox.StandardButton.Yes:
                return False
            project.output_dir.mkdir(parents=True, exist_ok=True)
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, APP_NAME, str(exc))
            return False
        for key in ("video", "en_srt", "en_vtt", "cz_srt", "tr_en", "tr_cz"):
            getattr(self, key).setText(str(project.files[key]) if key in project.files else "")
        self.output.setText(str(project.output_dir))
        self._guide_ready = False
        self._guide_input_snapshot = None
        self._guide_reading_ready = False
        self._guide_cloud_ready = False
        self.guide_reading_status.setText("Čtenářské titulky: nepřipraveny")
        self.guide_cloud_status.setText("Kaggle: čeká na zakázku")
        self._fill_table([])
        self._imported_scenario = False
        self._log(f"Projekt: {project.root}")
        if project.ambiguous:
            details = "\n".join(f"{key}: " + ", ".join(p.name for p in paths)
                                for key, paths in project.ambiguous.items())
            QMessageBox.warning(self, APP_NAME, "Více možných podkladů; vyberte ručně:\n" + details)
        if "video" not in project.files and "video" not in project.ambiguous:
            QMessageBox.warning(self, APP_NAME, "Ve složce Input nebylo nalezeno video.")
        self._restore_project_contents(project)
        self.tabs.setCurrentWidget(self.guide_tab)
        return True

    def _restore_project_contents(self, project):
        """Restore the saved Czech scenario AND the matching finished MP4."""
        project_has_saved_profile = False
        self._guide_review_digest = ""
        self._guide_exported_digest = ""
        self._guide_rendered_digest = ""
        self._guide_cloud_ready = False
        self._guide_reading_ready = False
        self._guide_ready = False
        self._guide_input_snapshot = None
        state = None
        if "video" in project.files:
            try:
                state = load_checkpoint(self._params())
            except (OSError, ValueError, KeyError, TypeError) as exc:
                self._log(f"Checkpoint projektu nelze obnovit: {exc}")
            if state is None:
                draft = project.output_dir / "corrected_scenario.json"
                saved = (draft if draft.is_file() else
                         find_rendered_project(project.output_dir, project.files["video"]))
                if saved is not None:
                    try:
                        candidate = read_scenario(saved)
                        if Path(candidate["video"]).resolve() == project.files["video"].resolve():
                            state = candidate
                        else:
                            self._log(f"Jiné vstupní video v uloženém scénáři: {saved.name}")
                    except (OSError, ValueError, KeyError, TypeError) as exc:
                        self._log(f"Nelze otevřít projektový scénář {saved}: {exc}")
            if state:
                self._fill_table(state["segments"])
                self._imported_scenario = True
                profile = state.get("profile") or state.get("xtts_default_profile")
                if profile:
                    project_has_saved_profile = True
                    index = self.xtts_profile.findText(profile)
                    if index >= 0:
                        self.xtts_profile.setCurrentIndex(index)
                provider = state.get("provider") or state.get("tts_provider")
                if provider:
                    index = self.tts_provider.findData(provider)
                    if index >= 0:
                        self.tts_provider.setCurrentIndex(index)
                if "inputs" in state:
                    self._guide_ready = True
                    self._guide_input_snapshot = state["inputs"]
                    self._guide_review_digest = state.get("reviewed_digest", "")
                    self._guide_exported_digest = state.get("exported_digest", "")
                    self._guide_rendered_digest = state.get("rendered_digest", "")
                    self._guide_reading_ready = all(
                        (project.output_dir / name).is_file() for name in (READING, ORIGINAL)
                    )
                    self.guide_reading_status.setText(
                        "Čtenářské titulky: " + ("hotovo" if self._guide_reading_ready else "nepřipraveny")
                    )
                else:
                    # Upgrade a historical scenario to a resumable checkpoint
                    # only when the original project inputs and voice are valid.
                    try:
                        params = self._guide_params()
                        save_checkpoint(params, self._table_to_segments())
                        self._guide_input_snapshot = input_identity(params)
                        self._guide_ready = True
                        self._guide_reading_ready = all(
                            (project.output_dir / name).is_file()
                            for name in (READING, ORIGINAL)
                        )
                        self._log("Projekt: starší scénář převeden na obnovitelný checkpoint.")
                    except (OSError, ValueError, KeyError) as exc:
                        self._log(f"Starší scénář je otevřen pro úpravy; k obnovení Kaggle je třeba doplnit podklady: {exc}")
                self._guide_review_status_update()
                self._log(f"Projekt: obnoveno {len(self.segments)} českých replik.")
            else:
                self._log("Projekt: uložený scénář nebyl nalezen; je možné připravit nový.")
            rendered = find_rendered_video(project.root, project.files["video"])
            if rendered is not None:
                self._review_open_video(str(rendered))
                # Older checkpoints predate the rendered fingerprint.
                if state and "inputs" in state and not self._guide_rendered_digest:
                    self._guide_rendered_digest = scenario_digest(self._table_to_segments())
                    mark_checkpoint_digest(self._params(), "rendered_digest", self._guide_rendered_digest)
                self._log(f"Projekt: hotové video načteno: {rendered}")
            else:
                self._review_clear_video()
            self.guide_status.setText(
                f"Projekt otevřen: {len(self.segments)} replik; "
                + ("hotové video načteno." if rendered is not None else "hotové video zatím nenalezeno.")
            )
        else:
            self._review_clear_video()
            self.guide_status.setText("Vyberte jednoznačné vstupní video projektu.")
        if not project_has_saved_profile:
            self._auto_select_project_voice(project.root)

    def _auto_select_project_voice(self, project_root):
        """Pick only a unique filename match, never override a saved project voice."""
        profiles = self.profile_store.available()
        usable = [
            name for name, profile in profiles.items()
            if profile.reference_wav and Path(profile.reference_wav).is_file()
            and not profile.builtin_speaker
        ]
        name = match_project_voice(project_root, usable)
        if name is None:
            self._log("Výchozí hlas: projekt nemá jednoznačnou shodu s hlasovým profilem; ponechávám ruční volbu.")
            return
        index = self.xtts_profile.findText(name)
        if index < 0:
            return
        self.xtts_profile.setCurrentIndex(index)
        self._log(f"Výchozí hlas: automaticky vybrán profil '{name}' podle názvu projektu.")

    def _review_clear_video(self):
        if not self._review_flush_note():
            return False
        self.review_player.stop()
        self.review_player.setSource(QUrl())
        self._review_video_path = ""
        self._review_notes = {}
        self._review_note_id = None
        self._review_note_dirty = False
        self.review_filename.setText("Žádné video")
        self.review_saved_path.setText("Soubor poznámek: žádný")
        self.review_note.blockSignals(True)
        self.review_note.clear()
        self.review_note.blockSignals(False)
        self._review_refresh_issues()
        self._review_set_enabled()
        return True

    def _load_settings(self) -> None:
        try:
            data = json.loads(settings_path().read_text(encoding="utf-8")) if settings_path().exists() else {}
        except Exception:
            data = {}

        self.update_channel.blockSignals(True)
        self.auto_update.blockSignals(True)
        self.update_channel.setChecked(bool(data.get("development_updates", True)))
        self.auto_update.setChecked(bool(data.get("auto_update", True)))
        self.update_channel.blockSignals(False)
        self.auto_update.blockSignals(False)
        self.output.setText(data.get("output", ""))
        self.only_final_video.setChecked(bool(data.get("only_final_video", True)))
        self.segment_limit.setValue(int(data.get("segment_limit", 0)))
        self.text_model.setCurrentText(data.get("text_model", "gpt-5.6-luna"))
        self.match_srt_duration.setChecked(bool(data.get("match_srt_duration", True)))
        self.natural_voice_mode.setChecked(bool(data.get("natural_voice_mode", True)))
        self.adapt_czech_timing.setChecked(bool(data.get("adapt_czech_timing", False)))
        self.ai_directing.setChecked(bool(data.get("ai_directing", False)))
        self.max_tempo_factor.setValue(float(data.get("max_tempo_factor", 1.25)))
        self.cache_enabled.setChecked(bool(data.get("cache_enabled", True)))

        provider_index = self.tts_provider.findData(data.get("tts_provider", "xtts"))
        self.tts_provider.setCurrentIndex(provider_index if provider_index >= 0 else 0)
        self.xtts_home.setText(data.get("xtts_home", str(default_xtts_home())))
        device_i = self.xtts_device.findData(data.get("xtts_device", "auto"))
        self.xtts_device.setCurrentIndex(device_i if device_i >= 0 else 0)
        pacing_rev = int(data.get("xtts_pacing_rev", 0))
        saved_xtts_speed = float(data.get("xtts_speed", 1.08))
        if pacing_rev < 1 and abs(saved_xtts_speed - 1.0) < 0.001:
            saved_xtts_speed = 1.08
        self.xtts_speed.setValue(saved_xtts_speed)
        self.xtts_compact_pauses.setChecked(bool(data.get("xtts_compact_pauses", True)))
        self._saved_xtts_profile = data.get("xtts_profile", "")
        self.guide_ai_polish.setChecked(bool(data.get("ai_polish_translation", False)))
        index = self.guide_alignment.findData(data.get("alignment_method", "ai"))
        self.guide_alignment.setCurrentIndex(max(0, index))
        self.guide_group_short.setChecked(bool(data.get("group_short_vtt_units", True)))
        self.guide_ai_structure.setChecked(bool(data.get("ai_speech_structure", True)))
        self.loudness_match.setChecked(bool(data.get("loudness_match", True)))
        self.loudness_offset_lu.setValue(float(data.get("loudness_offset_lu", 0.0)))

        try:
            saved = keyring.get_password(KEYRING_SERVICE, KEYRING_USER)
            if saved:
                self.api_key.setText(saved)
                self.save_key.setChecked(True)
        except Exception:
            pass
        if not self.api_key.text() and os.getenv("OPENAI_API_KEY"):
            self.api_key.setText(os.environ["OPENAI_API_KEY"])

    def _save_settings(self) -> None:
        data = {
            "development_updates": self.update_channel.isChecked(),
            "auto_update": self.auto_update.isChecked(),
            "output": self.output.text(),
            "only_final_video": self.only_final_video.isChecked(),
            "segment_limit": self.segment_limit.value(),
            "text_model": self.text_model.currentText().strip(),
            "match_srt_duration": self.match_srt_duration.isChecked(),
            "natural_voice_mode": self.natural_voice_mode.isChecked(),
            "adapt_czech_timing": self.adapt_czech_timing.isChecked(),
            "ai_directing": self.ai_directing.isChecked(),
            "ai_polish_translation": self.guide_ai_polish.isChecked(),
            "alignment_method": self.guide_alignment.currentData() or "ai",
            "group_short_vtt_units": self.guide_group_short.isChecked(),
            "ai_speech_structure": self.guide_ai_structure.isChecked(),
            "max_tempo_factor": self.max_tempo_factor.value(),
            "cache_enabled": self.cache_enabled.isChecked(),
            "tts_provider": self.tts_provider.currentData() or "xtts",
            "xtts_home": self.xtts_home.text(),
            "xtts_device": self.xtts_device.currentData() or "auto",
            "xtts_profile": self.xtts_profile.currentText(),
            "xtts_speed": self.xtts_speed.value(),
            "xtts_compact_pauses": self.xtts_compact_pauses.isChecked(),
            "xtts_pacing_rev": 1,
            "loudness_match": self.loudness_match.isChecked(),
            "loudness_offset_lu": self.loudness_offset_lu.value(),
            "mixed_output": True,
            "cz_only": False,
        }
        settings_path().write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        try:
            if self.save_key.isChecked() and self.api_key.text().strip():
                keyring.set_password(KEYRING_SERVICE, KEYRING_USER, self.api_key.text().strip())
            elif not self.save_key.isChecked():
                try:
                    keyring.delete_password(KEYRING_SERVICE, KEYRING_USER)
                except Exception:
                    pass
        except Exception as exc:
            self._log(f"Varování: API klíč se nepodařilo uložit do keyringu: {exc}")

    def _params(self) -> dict:
        return {
            "video": self.video.text(),
            "en_srt": self.en_srt.text(),
            "en_vtt": self.en_vtt.text(),
            "cz_srt": self.cz_srt.text(),
            "transcript_en": self.tr_en.text(),
            "transcript_cz": self.tr_cz.text(),
            "output_dir": self.output.text(),
            "only_final_video": self.only_final_video.isChecked(),
            "segment_limit": self.segment_limit.value(),
            "api_key": self.api_key.text().strip(),
            "text_model": self.text_model.currentText().strip(),
            "match_srt_duration": self.match_srt_duration.isChecked(),
            "natural_voice_mode": self.natural_voice_mode.isChecked(),
            "adapt_czech_timing": self.adapt_czech_timing.isChecked(),
            "ai_directing": self.ai_directing.isChecked(),
            "ai_polish_translation": self.guide_ai_polish.isChecked(),
            "alignment_method": self.guide_alignment.currentData() or "ai",
            "group_short_vtt_units": self.guide_group_short.isChecked(),
            "ai_speech_structure": self.guide_ai_structure.isChecked(),
            "max_tempo_factor": self.max_tempo_factor.value(),
            "cache_enabled": self.cache_enabled.isChecked(),
            "tts_provider": self.tts_provider.currentData() or "xtts",
            "xtts_home": self.xtts_home.text() or str(default_xtts_home()),
            "xtts_device": self.xtts_device.currentData() or "auto",
            "xtts_profile": self.xtts_profile.currentText(),
            "xtts_speed": self.xtts_speed.value(),
            "xtts_compact_pauses": self.xtts_compact_pauses.isChecked(),
            "xtts_accept_cpml": self.xtts_accept_cpml.isChecked(),
            "loudness_match": self.loudness_match.isChecked(),
            "loudness_offset_lu": self.loudness_offset_lu.value(),
            "mixed_output": True,
            "cz_only": False,
        }

    def _validate(self, mode: str) -> bool:
        return self._validate_params(self._params(), mode, show_message=True)

    def _validate_params(self, p: dict, mode: str, *, show_message: bool = True) -> bool:
        required: list[tuple[str, str]] = []

        if mode in {"prepare", "full", "repair"}:
            if not p.get("cz_srt") and not p.get("en_vtt") and not p.get("en_srt"):
                required.append(("CZ SRT, EN VTT nebo EN SRT", ""))
            if not p.get("cz_srt") and (p.get("en_vtt") or p.get("en_srt")) and not p.get("api_key"):
                required.append(("OpenAI API key pro EN→CZ překlad", str(p.get("api_key") or "")))

        if (mode in {"prepare", "full"} and p.get("en_vtt")
                and p.get("ai_speech_structure") and not p.get("api_key")):
            required.append(("OpenAI API key pro AI členění (nebo zvolte lokální)", ""))
        if (mode in {"prepare", "full"} and p.get("cz_srt") and p.get("en_vtt")
                and p.get("alignment_method") == "ai" and not p.get("api_key")):
            required.append(("OpenAI API key pro významové párování (nebo zvolte lokální)", ""))
        if mode in {"prepare", "full"} and p.get("cz_srt") and p.get("ai_polish_translation") and not p.get("api_key"):
            required.append(("OpenAI API key pro volitelné vylepšení CZ překladu", ""))
        if mode == "repair" and not p.get("api_key"):
            required.append(("OpenAI API key pro opravu časování", ""))

        if p.get("adapt_czech_timing") and not p.get("api_key"):
            required.append(("OpenAI API key pro dabingovou adaptaci CZ textu", str(p.get("api_key") or "")))

        if mode in {"full", "render", "regenerate", "rebuild", "repair"}:
            required += [
                ("Video", str(p.get("video") or "")),
                ("Výstupní složka", str(p.get("output_dir") or "")),
                ("XTTS hlasový profil", str(p.get("xtts_profile") or "")),
            ]

        missing = [name for name, value in required if not value]
        bad_files: list[str] = []
        for name, value in [
            ("Video", str(p.get("video") or "")),
            ("Anglické SRT", str(p.get("en_srt") or "")),
            ("Descript VTT", str(p.get("en_vtt") or "")),
            ("České SRT", str(p.get("cz_srt") or "")),
        ]:
            if value and not Path(value).exists():
                bad_files.append(name)

        if missing or bad_files:
            msg = "Chybí: " + ", ".join(dict.fromkeys(missing)) if missing else ""
            if bad_files:
                msg += ("\n" if msg else "") + "Soubor nebyl nalezen: " + ", ".join(bad_files)
            if show_message:
                QMessageBox.warning(self, APP_NAME, msg)
            else:
                self._log("Fronta: " + msg.replace("\n", " | "))
            return False
        return True

    def _queue_refresh_table(self) -> None:
        self.queue_table.setRowCount(len(self.queue_jobs))
        for row, job in enumerate(self.queue_jobs):
            p = job["params"]
            values = [
                str(job.get("status") or "Čeká"),
                Path(str(p.get("video") or "")).name,
                Path(str(p.get("cz_srt") or "")).name if p.get("cz_srt") else "",
                Path(str(p.get("en_vtt") or "")).name if p.get("en_vtt") else "",
                Path(str(p.get("en_srt") or "")).name if p.get("en_srt") else "",
                str(p.get("xtts_profile") or ""),
                f"Prvních {p['segment_limit']}" if p.get("segment_limit") else "Celé video",
                str(p.get("output_dir") or ""),
            ]
            for col, value in enumerate(values):
                item = QTableWidgetItem(value)
                item.setFlags(item.flags() & ~Qt.ItemIsEditable)
                self.queue_table.setItem(row, col, item)

        running = self.queue_active
        has_jobs = bool(self.queue_jobs)
        self.queue_start_btn.setEnabled(has_jobs and not running and not (self.thread and self.thread.isRunning()))
        self.queue_stop_btn.setEnabled(running)
        self.queue_add_btn.setEnabled(not running and not (self.thread and self.thread.isRunning()))
        self.queue_remove_btn.setEnabled(not running and has_jobs)
        self.queue_clear_btn.setEnabled(not running and has_jobs)

    def _queue_add_current(self) -> None:
        if self.thread and self.thread.isRunning():
            return
        params = dict(self._params())
        if not self._validate_params(params, "full", show_message=True):
            return

        # API key is session state, not persisted job data. The current key is
        # injected again when the job starts.
        params["api_key"] = ""
        params["mixed_output"] = True
        params["cz_only"] = False
        self.queue_jobs.append({
            "params": params,
            "status": "Čeká",
            "result": None,
        })
        self._queue_refresh_table()
        self._log(f"Fronta: přidáno {Path(params['video']).name}.")

    def _queue_remove_selected(self) -> None:
        if self.queue_active:
            return
        rows = sorted({index.row() for index in self.queue_table.selectedIndexes()}, reverse=True)
        for row in rows:
            if 0 <= row < len(self.queue_jobs):
                del self.queue_jobs[row]
        self._queue_refresh_table()

    def _queue_clear(self) -> None:
        if self.queue_active:
            return
        self.queue_jobs.clear()
        self._queue_refresh_table()

    def _queue_start(self) -> None:
        if self.thread and self.thread.isRunning():
            return
        if not self.queue_jobs:
            QMessageBox.information(self, APP_NAME, "Fronta je prázdná.")
            return

        current_key = self.api_key.text().strip()
        for job in self.queue_jobs:
            job["status"] = "Čeká"
            job["result"] = None
            p = dict(job["params"])
            p["api_key"] = current_key
            if not self._validate_params(p, "full", show_message=True):
                return

        self.queue_active = True
        self.queue_stop_requested = False
        self.queue_current_index = None
        self._queue_refresh_table()
        self.tabs.setCurrentWidget(self.queue_tab)
        self._log(f"Fronta: spouštím {len(self.queue_jobs)} úloh.")
        self._queue_run_next()

    def _queue_run_next(self) -> None:
        if not self.queue_active or self.queue_stop_requested:
            self.queue_active = False
            self.queue_current_index = None
            self._queue_refresh_table()
            return

        next_index = next(
            (i for i, job in enumerate(self.queue_jobs) if job.get("status") == "Čeká"),
            None,
        )
        if next_index is None:
            self.queue_active = False
            self.queue_current_index = None
            self._queue_refresh_table()
            done_count = sum(1 for j in self.queue_jobs if j.get("status") == "Hotovo")
            error_count = sum(1 for j in self.queue_jobs if j.get("status") == "Chyba")
            self._log(f"Fronta dokončena: hotovo {done_count}, chyby {error_count}.")
            QMessageBox.information(
                self,
                APP_NAME,
                f"Fronta dokončena.\n\nHotovo: {done_count}\nChyby: {error_count}",
            )
            return

        job = self.queue_jobs[next_index]
        params = dict(job["params"])
        params["api_key"] = self.api_key.text().strip()
        if not self._validate_params(params, "full", show_message=False):
            job["status"] = "Chyba"
            self._queue_refresh_table()
            QTimer.singleShot(0, self._queue_run_next)
            return

        job["status"] = "Běží"
        self.queue_current_index = next_index
        self._queue_refresh_table()
        self._log(
            f"Fronta {next_index + 1}/{len(self.queue_jobs)}: "
            f"{Path(params['video']).name}"
        )
        self._start_worker("full", params, queue_index=next_index)

    def _queue_stop(self) -> None:
        if not self.queue_active:
            return
        self.queue_stop_requested = True
        self._log("Fronta: požadavek na zastavení po přerušení aktuální úlohy.")
        if self.worker is not None:
            self.worker.cancel()
        else:
            self.queue_active = False
            self.queue_current_index = None
            self._queue_refresh_table()

    def _refresh_profiles(self) -> None:
        current = self.xtts_profile.currentText() if hasattr(self, "xtts_profile") else ""
        wanted = current or getattr(self, "_saved_xtts_profile", "")
        profiles = self.profile_store.available()
        self.xtts_profile.blockSignals(True)
        self.xtts_profile.clear()
        self.xtts_profile.addItems(sorted(profiles))
        if wanted:
            self.xtts_profile.setCurrentText(wanted)
        self.xtts_profile.blockSignals(False)
        self._refresh_guide()

        if hasattr(self, "table") and self.table.rowCount():
            self._fill_table(self.segments)

    def _add_xtts_profile(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Vyber referenční WAV pro XTTS",
            str(Path.home()),
            "WAV audio (*.wav);;Všechny soubory (*)",
        )
        if not path:
            return
        default_name = Path(path).stem
        name, ok = QInputDialog.getText(self, "XTTS profil", "Název hlasového profilu:", text=default_name)
        if not ok or not name.strip():
            return
        name = name.strip()
        if name in self.profile_store.available():
            QMessageBox.warning(self, APP_NAME, "Tento název hlasu již existuje. Zvolte jiný.")
            return

        safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", name).strip("_") or "voice"
        voice_dir = Path(self.xtts_home.text() or default_xtts_home()) / "voices"
        voice_dir.mkdir(parents=True, exist_ok=True)
        dst = voice_dir / f"{safe}.wav"

        try:
            duration = prepare_reference_wav(path, dst)
        except Exception as exc:
            QMessageBox.critical(self, APP_NAME, f"Referenční hlas nelze použít:\n\n{exc}")
            return

        if duration < 6.0:
            QMessageBox.warning(
                self,
                APP_NAME,
                f"Reference má {duration:.1f} s. XTTS ji může použít, ale pro stabilnější klon "
                "doporučuji přibližně 6–10 s čisté řeči jednoho mluvčího.",
            )
        elif duration > 12.0:
            QMessageBox.information(
                self,
                APP_NAME,
                f"Reference má {duration:.1f} s. XTTS-v2 pro conditioning využívá přibližně "
                "prvních 10–12 s, takže delší soubor obvykle kvalitu nezlepší. "
                "Pro nejlepší výsledek zkus také čistý 6–10s úsek bez hudby, ruchů a dalších hlasů.",
            )

        self.profile_store.upsert(XttsVoiceProfile(name=name, reference_wav=str(dst)))
        self._saved_xtts_profile = name
        self._refresh_profiles()
        self.xtts_profile.setCurrentText(name)
        self._log(
            f"XTTS profil '{name}' uložen: {dst} | reference {duration:.2f} s | mono PCM 24 kHz"
        )

    def _edit_xtts_profile(self) -> None:
        name = self.xtts_profile.currentText()
        profiles = self.profile_store.available()
        profile = profiles.get(name)
        if profile is None:
            QMessageBox.information(self, APP_NAME, "Nejdřív vyberte XTTS hlasový profil.")
            return
        if profile.builtin_speaker:
            QMessageBox.information(self, APP_NAME, "Vestavěný Coqui hlas má pevný profil. Pro srovnávací test použijte výchozí nastavení.")
            return

        speed, ok = QInputDialog.getDouble(
            self, "XTTS profil", "Výchozí rychlost:", profile.speed, 0.50, 1.50, 2
        )
        if not ok:
            return
        temperature, ok = QInputDialog.getDouble(
            self, "XTTS profil", "Temperature:", profile.temperature, 0.05, 1.50, 2
        )
        if not ok:
            return
        repetition_penalty, ok = QInputDialog.getDouble(
            self, "XTTS profil", "Repetition penalty (stabilita konců/pauz):",
            profile.repetition_penalty, 1.0, 12.0, 2
        )
        if not ok:
            return
        length_penalty, ok = QInputDialog.getDouble(
            self, "XTTS profil", "Length penalty:", profile.length_penalty, -2.0, 2.0, 2
        )
        if not ok:
            return
        top_p, ok = QInputDialog.getDouble(
            self, "XTTS profil", "Top-p:", profile.top_p, 0.10, 1.00, 2
        )
        if not ok:
            return
        top_k, ok = QInputDialog.getInt(
            self, "XTTS profil", "Top-k:", profile.top_k, 1, 100, 1
        )
        if not ok:
            return

        profile.speed = speed
        profile.temperature = temperature
        profile.repetition_penalty = repetition_penalty
        profile.length_penalty = length_penalty
        profile.top_p = top_p
        profile.top_k = top_k
        self.profile_store.upsert(profile)
        self._log(
            f"XTTS profil '{name}' aktualizován: speed={speed:.2f}, "
            f"temperature={temperature:.2f}, repetition_penalty={repetition_penalty:.2f}, "
            f"length_penalty={length_penalty:.2f}, top_p={top_p:.2f}, top_k={top_k}"
        )

    def _remove_xtts_profile(self) -> None:
        name = self.xtts_profile.currentText()
        if not name:
            return
        if self.profile_store.available()[name].builtin_speaker:
            QMessageBox.information(self, APP_NAME, "Vestavěný hlas Coqui nelze odebrat.")
            return
        if QMessageBox.question(
            self,
            APP_NAME,
            f"Odebrat XTTS profil '{name}'? Referenční WAV v datové složce ponechám.",
        ) != QMessageBox.Yes:
            return
        self.profile_store.remove(name)
        self._refresh_profiles()

    def _refresh_xtts_status(self) -> None:
        self._xtts_error_active = False
        p = self._params()
        status = XttsManager(p["xtts_home"]).status()
        mapping = {
            "not_installed": "nenainstalován",
            "environment_ready": "prostředí připraveno / model chybí",
            "ready": "připraven",
        }
        self.xtts_status.setText(
            f"{mapping.get(status.state, status.state)} — {status.message}\n{status.home}"
        )

    def _install_xtts(self) -> None:
        if not self.xtts_accept_cpml.isChecked():
            QMessageBox.warning(
                self,
                APP_NAME,
                "Před stažením XTTS-v2 potvrďte souhlas s Coqui Public Model License. "
                "Model a jeho výstupy jsou podle CPML určeny pouze pro nekomerční použití.",
            )
            return
        self.xtts_status.setText("načítání / instalace…")
        self._start_utility("xtts_install")

    def _test_xtts(self) -> None:
        if not self.xtts_profile.currentText():
            QMessageBox.warning(self, APP_NAME, "Nejdřív vytvořte nebo vyberte XTTS hlasový profil.")
            return
        self._start_utility("xtts_test")

    def _assign_voices_to_speakers(self) -> None:
        """Map named Descript speakers to reference profiles in one operation."""
        current_segments = self._table_to_segments()
        speaker_names = sorted({str(s.get("speaker") or "").strip() for s in current_segments} - {""})
        if not speaker_names:
            QMessageBox.information(self, APP_NAME,
                "Ve scénáři nejsou označení mluvčí. Použijte Descript VTT s volbou Show speakers.")
            return
        names = sorted(name for name, profile in self.profile_store.available().items()
                       if profile.reference_wav and Path(profile.reference_wav).is_file()
                       and not profile.builtin_speaker)
        if not names:
            QMessageBox.warning(self, APP_NAME, "Nejsou dostupné hlasové profily s referenčním WAV.")
            return
        choice_by_speaker = {}
        for speaker in speaker_names:
            rows = [i for i, seg in enumerate(current_segments) if seg.get("speaker") == speaker]
            current = self.table.cellWidget(rows[0], 7)
            previous = current.currentData() if isinstance(current, QComboBox) else ""
            choices = ["(výchozí hlas)"] + names
            selected = choices.index(previous) if previous in choices else 0
            name, ok = QInputDialog.getItem(
                self, APP_NAME, f"Mluvčí '{speaker}': vyber hlasový profil",
                choices, selected, False)
            if not ok:
                return
            choice_by_speaker[speaker] = "" if name == "(výchozí hlas)" else name
        changed = 0
        for row, seg in enumerate(current_segments):
            if seg.get("speaker") in choice_by_speaker:
                combo = self.table.cellWidget(row, 7)
                if isinstance(combo, QComboBox):
                    index = combo.findData(choice_by_speaker[seg["speaker"]])
                    if index >= 0:
                        combo.setCurrentIndex(index)
                        changed += 1
        self._guide_draft_changed()
        self._log(f"Mluvčí: přiřazeny hlasy pro {len(choice_by_speaker)} mluvčí; {changed} replik.")

    def _table_to_segments(self) -> list[dict]:
        result: list[dict] = []
        for row, base in enumerate(self.segments):
            item = dict(base)
            item["czech_text"] = self.table.item(row, 4).text().strip() if self.table.item(row, 4) else ""
            item["delivery"] = self.table.item(row, 5).text().strip() if self.table.item(row, 5) else ""
            speaker_combo = self.table.cellWidget(row, 6)
            if isinstance(speaker_combo, QComboBox):
                item["speaker"] = speaker_combo.currentData() or ""
            combo = self.table.cellWidget(row, 7)
            if isinstance(combo, QComboBox):
                item["voice_profile"] = combo.currentData() or ""
            result.append(item)
        return result

    def _status_for_segment(self, s: dict) -> str:
        if s.get("generation_error"):
            return "CHYBA: " + str(s["generation_error"])[:160]
        if s.get("timing_warning"):
            return "VAROVÁNÍ: " + str(s["timing_warning"])[:160]
        if s.get("cache_hit"):
            return "Cache HIT"
        if s.get("audio_duration"):
            return f"OK • {s.get('tts_model_used', '')} • {float(s.get('audio_duration', 0)):.2f} s"
        return ""

    def _fill_table(self, segments: list[dict]) -> None:
        self._filling_scenario_table = True
        self.table.blockSignals(True)
        self.segments = segments
        profiles = sorted(self.profile_store.available())
        speakers = sorted({str(s.get("speaker") or "").strip() for s in segments} - {""})
        self.table.setRowCount(len(segments))
        for row, s in enumerate(segments):
            vals = [
                s["id"],
                seconds_to_ts(s["start"]),
                seconds_to_ts(s["end"]),
                f"{s['end'] - s['start']:.2f}",
                s.get("czech_text", ""),
                s.get("delivery", ""),
            ]
            for col, value in enumerate(vals):
                item = QTableWidgetItem(str(value))
                if col < 4 or col == 6:
                    item.setFlags(item.flags() & ~item.flags().ItemIsEditable)
                if col == 4 and s.get("locked_text", False):
                    item.setToolTip("Text pochází z českého SRT. Po ruční úpravě se odemkne.")
                self.table.setItem(row, col, item)

            # Column 6 contains a QComboBox only. An underlying
            # QTableWidgetItem would also paint its text through the
            # native Windows combo background, producing doubled letters.
            self.table.takeItem(row, 6)
            speaker_combo = QComboBox()
            speaker_combo.addItem("(neurčeno)", "")
            for speaker in speakers:
                speaker_combo.addItem(speaker, speaker)
            selected_speaker = str(s.get("speaker") or "")
            speaker_combo.setCurrentIndex(max(0, speaker_combo.findData(selected_speaker)))
            self.table.setCellWidget(row, 6, speaker_combo)
            speaker_combo.currentIndexChanged.connect(lambda _: self._guide_draft_changed())

            combo = QComboBox()
            combo.addItem("(výchozí)", "")
            for profile in profiles:
                combo.addItem(profile, profile)
            selected = s.get("voice_profile", "")
            idx = combo.findData(selected)
            combo.setCurrentIndex(idx if idx >= 0 else 0)
            self.table.setCellWidget(row, 7, combo)
            combo.currentIndexChanged.connect(lambda _: self._guide_draft_changed())

            status_item = QTableWidgetItem(self._status_for_segment(s))
            status_item.setFlags(status_item.flags() & ~status_item.flags().ItemIsEditable)
            self.table.setItem(row, 8, status_item)
        self.table.blockSignals(False)
        self._filling_scenario_table = False
        self._scenario_selection_changed(self.table.currentRow(), 0, -1, -1)
        self._guide_review_status_update()
        self._review_sync_segments()

    def _save_scenario(self) -> None:
        if not self.segments:
            QMessageBox.information(self, APP_NAME, "Nejdřív připravte český scénář.")
            return
        filename, _ = QFileDialog.getSaveFileName(
            self, "Uložit český scénář", str(Path(self.output.text() or ".") / "scenario.json"), "Dubber scénář (*.json)"
        )
        if not filename:
            return
        try:
            write_scenario(filename, self.video.text(), self._table_to_segments())
            self._log(f"Český scénář uložen: {filename}")
        except (OSError, ValueError, KeyError, TypeError) as exc:
            QMessageBox.warning(self, APP_NAME, f"Scénář nelze uložit: {exc}")

    def _load_scenario(self) -> None:
        filename, _ = QFileDialog.getOpenFileName(
            self, "Načíst český scénář nebo projekt", self.output.text(), "Dubber JSON (*.json)"
        )
        if not filename:
            return
        try:
            data = read_scenario(filename)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            QMessageBox.warning(self, APP_NAME, f"Scénář nelze načíst: {exc}")
            return
        self.video.setText(data["video"])
        if data.get("tts_provider") == "moss":
            idx = self.tts_provider.findData("moss")
            if idx >= 0:
                self.tts_provider.setCurrentIndex(idx)
        profile = data.get("xtts_default_profile")
        if profile:
            idx = self.xtts_profile.findText(profile)
            if idx >= 0:
                self.xtts_profile.setCurrentIndex(idx)
        # Rendering an imported Czech script must not invoke new translation
        # or timing-based text rewriting.
        self.en_srt.setText("")
        self.en_vtt.setText("")
        self.cz_srt.setText("")
        self.adapt_czech_timing.setChecked(False)
        self._fill_table(data["segments"])
        self._imported_scenario = True
        # A saved project can be opened directly, without navigating through
        # the guide. Locate its associated output using the original input.
        project_output = Path(filename).parent
        if project_output.name.casefold() == "output":
            self.output.setText(str(project_output))
            rendered = find_rendered_video(project_output.parent, data["video"])
        else:
            rendered = find_rendered_video(project_output, data["video"])
        if rendered is not None:
            self._review_open_video(str(rendered))
        else:
            self._review_clear_video()
        self.tabs.setCurrentIndex(1)
        self._log(
            f"Český scénář/projekt načten: {len(self.segments)} replik. "
            "Lze sestavit pouze z cache nebo opravit vybrané repliky."
        )

    def _cloud_context(self):
        if self.thread and self.thread.isRunning():
            raise ValueError("Nejprve dokončete probíhající úlohu.")
        if self.tts_provider.currentData() != "moss":
            raise ValueError("Vyberte hlasový engine MOSS.")
        segments = [DubbingSegment(**d) for d in self._table_to_segments()]
        limit = self.segment_limit.value()
        if limit:
            segments = segments[:limit]
        if not segments:
            raise ValueError("Nejprve připravte nebo načtěte český scénář.")
        session = MossSession(profiles=XttsProfileStore().available(),
                              default_profile=self.xtts_profile.currentText())
        return segments, session, TTSCache(), DubberPipeline._available_seconds

    def _cloud_export(self):
        try:
            if self._guide_ready and (not self._guide_review_digest or
                                      scenario_digest(self._table_to_segments()) != self._guide_review_digest):
                raise ValueError("Před exportem do Kaggle potvrďte český scénář v průvodci.")
            context = self._cloud_context()
            path, _ = QFileDialog.getSaveFileName(
                self, "Export Kaggle zakázky", str(Path(self.output.text() or ".") / "dub_job.dubjob"), "DUBBER zakázka (*.dubjob)")
            if not path:
                return
            if not path.lower().endswith(".dubjob"):
                path += ".dubjob"
            summary = export_job(path, *context)
            message = (f"Exportováno: {summary['exported']}; "
                       f"již v cache: {summary['skipped']}.")
            if summary["exported"]:
                message += "\nNahrajte pouze soubor .dubjob do soukromého Kaggle datasetu. "
                message += "Soubor .local.json ponechte vedle ZIP na počítači."
            self._log(message)
            QMessageBox.information(self, APP_NAME, message)
        except Exception as exc:
            QMessageBox.warning(self, APP_NAME, str(exc))

    def _cloud_import(self):
        try:
            context = self._cloud_context()
            job, _ = QFileDialog.getOpenFileName(
                self, "Vyberte původní zakázku", str(Path(self.output.text() or ".") / "dub_job.dubjob"), "DUBBER zakázka (*.dubjob *.zip)")
            if not job:
                return
            result, _ = QFileDialog.getOpenFileName(
                self, "Vyberte výsledek Kaggle", str(Path(job).parent), "Výsledek (*.zip *.dubresult)")
            if not result:
                return
            summary = import_result(job, result, *context)
            message = (f"Importováno: {summary['imported']}; "
                       f"přeskočeno: {summary['skipped']}; "
                       f"chybné: {summary['failed']}.\n"
                       "Pro vytvoření MP4 použijte Sestavit z cache (bez MOSS).")
            self._log(message)
            QMessageBox.information(self, APP_NAME, message)
        except Exception as exc:
            QMessageBox.warning(self, APP_NAME, str(exc))

    def _render_clicked(self) -> None:
        if not self.segments:
            QMessageBox.information(
                self,
                APP_NAME,
                "Nejdřív připravte dabingový scénář, nebo použijte „Spustit vše automaticky“.",
            )
            return
        self._start("render")

    def _regenerate_selected(self) -> None:
        row = self.table.currentRow()
        if row < 0 or row >= len(self.segments):
            QMessageBox.information(self, APP_NAME, "Vyberte v tabulce jednu repliku.")
            return
        seg = self.segments[row]
        seg_id = seg["id"]
        # Every manual retry uses a fresh deterministic variant. Keep the exact
        # Czech wording/profile and leave all other segment variants untouched.
        next_variant = int(seg.get("seed_variant", 0)) + 1
        self._log(
            f"Regeneruji pouze segment {seg_id} s novým seedem {next_variant}. "
            "Ostatní repliky zůstanou beze změny; video se nyní nesestavuje."
        )
        seg["seed_variant"] = next_variant
        self._start("regenerate", force_segment_ids={seg_id})

    def _start_utility(self, mode: str) -> None:
        if self.thread and self.thread.isRunning():
            return
        self._xtts_error_active = False
        self._save_settings()
        if mode == "xtts_install":
            self.progress.setRange(0, 0)
            self.xtts_status.setText("načítání / instalace…")
        else:
            self.progress.setRange(0, 100)
            self.progress.setValue(0)
        self._set_busy(True)
        self.tabs.setCurrentWidget(self.log_tab)
        self.thread = QThread(self)
        self.worker = Worker(mode, self._params())
        self.worker.moveToThread(self.thread)
        self.thread.started.connect(self.worker.run)
        self._connect_worker()
        self.thread.start()

    def _start(self, mode: str, force_segment_ids: set[str] | None = None) -> None:
        if self.thread and self.thread.isRunning():
            return
        # An imported Czech script is authoritative even when the user clicks
        # the large automatic button. Explicitly preparing new text clears it.
        if mode == "full" and self._imported_scenario and self.segments:
            self._log("Načtený český scénář: spouštím pouze render bez nového překladu.")
            mode = "render"
        if not self._validate(mode):
            return
        self._save_settings()

        params = self._params()
        segs = self._table_to_segments() if mode in {"render", "regenerate", "rebuild", "repair"} else None
        worker_mode = mode
        self._start_worker(
            worker_mode,
            params,
            segments=segs,
            force_segment_ids=force_segment_ids,
            queue_index=None,
        )

    def _start_worker(
        self,
        mode: str,
        params: dict,
        *,
        segments: list[dict] | None = None,
        force_segment_ids: set[str] | None = None,
        queue_index: int | None = None,
    ) -> None:
        if self.thread and self.thread.isRunning():
            return

        self.queue_current_index = queue_index
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        if mode in {"full", "render"}:
            self.xtts_status.setText("načítání při prvním použití v dávce…")

        self._set_busy(True)
        self.tabs.setCurrentWidget(self.log_tab if self._advanced_mode else self.guide_tab)
        self.thread = QThread(self)
        self.worker = Worker(
            mode,
            params,
            segments,
            "",
            force_segment_ids=force_segment_ids,
        )
        self.worker.moveToThread(self.thread)
        self.thread.started.connect(self.worker.run)
        self._connect_worker()
        self.thread.start()

    def _connect_worker(self) -> None:
        assert self.worker is not None and self.thread is not None
        self.worker.log.connect(self._log)
        self.worker.progress.connect(self.progress.setValue)
        self.worker.prepared.connect(self._on_prepared)
        self.worker.job_ready.connect(self._on_job_ready)
        self.worker.reading_progress.connect(self._on_reading_progress)
        self.worker.segments_updated.connect(self._on_segments_updated)
        self.worker.finished.connect(self._on_finished)
        self.worker.failed.connect(self._on_failed)
        self.worker.cancelled.connect(self._on_cancelled)
        self.worker.done.connect(self.thread.quit)
        self.thread.finished.connect(self._thread_done)
        self.thread.finished.connect(self.thread.deleteLater)

    def _cancel(self) -> None:
        if self.queue_active:
            self.queue_stop_requested = True
        if self.worker is not None:
            self.worker.cancel()

    @Slot(object, str)
    def _on_prepared(self, segments: object, instruction: str) -> None:
        if self.queue_current_index is None:
            self._imported_scenario = False
            self._fill_table(list(segments))
            self._log(f"Scénář připraven: {len(self.segments)} segmentů.")
            if self._guided_action == "prepare":
                self._guide_ready = True
                self._guide_input_snapshot = input_identity(self.worker.params)
                self._guide_export_after_prepare = False
        else:
            self._log(f"Fronta: scénář připraven ({len(list(segments))} segmentů).")

    @Slot(object)
    def _on_segments_updated(self, segments: object) -> None:
        if self.queue_current_index is None:
            if self._ai_revise_pending:
                from datetime import datetime as _dt
                out = Path(self.output.text())
                history = out / "scenario_history"
                try:
                    history.mkdir(parents=True, exist_ok=True)
                    previous = history / (
                        "before_ai_revision_" + _dt.now().strftime("%Y%m%d_%H%M%S_%f") + ".json"
                    )
                    write_scenario(previous, self.video.text(), self._table_to_segments())
                except (OSError, ValueError, KeyError) as exc:
                    self._ai_revise_pending = False
                    QMessageBox.warning(self, APP_NAME,
                        f"Nelze zálohovat původní scénář, proto nové texty nebyly použity: {exc}")
                    return
                self._log(f"AI revize: předchozí scénář zálohován do {previous}")
            self._fill_table(list(segments))
            if self._ai_revise_pending:
                self._guide_draft_changed()
                self._ai_revise_applied = True
                self._ai_revise_pending = False

    @Slot(object)
    def _on_finished(self, result: object) -> None:
        files = dict(result)
        utility = files.get("utility")
        if utility == "scenario_ai_revised":
            if not self._ai_revise_applied:
                self._log("AI revize neuložena – nebylo možné bezpečně zálohovat původní scénář.")
                return
            self._log("AI revize všech českých replik dokončena. Zkontrolujte texty a znovu potvrďte scénář.")
            self.tabs.setCurrentWidget(self.script_tab)
            self.progress.setValue(100)
            return
        if utility == "scenario_review_ready":
            self._guide_review_digest = ""
            self._guide_review_status_update()
            self.guide_status.setText("Scénář připraven. Zkontrolujte a potvrďte texty před Kaggle.")
            self.guide_cloud_status.setText("Kaggle: čeká na potvrzení českého scénáře")
            self.progress.setValue(100)
            return
        if utility == "reading_ready":
            self._guide_reading_ready = True
            self.guide_reading_status.setText("Čtenářské titulky: hotovo")
            self.progress.setRange(0, 100)
            self.progress.setValue(100)
            return
        if utility in {"xtts_status", "xtts_install"}:
            self.xtts_status.setText(f"{files.get('state', '')} — {files.get('message', '')}")
            self._log(f"XTTS: {files.get('message', '')}")
            return
        if utility == "segment_regenerated":
            self._log(
                f"Regenerace dokončena: {files.get('segment_ids', '')}. "
                f"Projekt uložen: {files.get('project', '')}. "
                "Pro sestavení MP4 použijte Sestavit z cache (bez MOSS)."
            )
            QMessageBox.information(
                self, APP_NAME,
                f"Replika {files.get('segment_ids', '')} byla přegenerována.\n"
                "Ostatní repliky zůstaly beze změny.\n\n"
                "Pro nové video klikněte na Sestavit z cache (bez MOSS)."
            )
            return
        if utility == "timing_repair":
            self._log(
                f"Oprava časování: změněno {files.get('changed', 0)} textů, "
                f"neopravených {files.get('unresolved', 0)}. "
                "Zkontrolujte scénář a spusťte Vytvořit hotové video. "
                "Nezměněné repliky se načtou z cache."
            )
            QMessageBox.information(
                self, APP_NAME,
                f"Připraveno {files.get('changed', 0)} kratších replik. "
                f"Neopraveno: {files.get('unresolved', 0)}. "
                "Nyní zkontrolujte texty a spusťte render."
            )
            return
        if utility == "xtts_test":
            text = (
                f"XTTS test hotov: {files.get('test_wav')} | zařízení {files.get('device')} | "
                f"{float(files.get('generation_seconds') or 0):.2f} s"
            )
            self._log(text)
            QMessageBox.information(self, APP_NAME, text)
            return

        text = "\n".join(f"{k}: {v}" for k, v in files.items())
        self._log("Výstupy:\n" + text)
        if self._guided_action == "finish":
            self.guide_status.setText("Dabing dokončen. Tři finální soubory jsou v kořeni projektu.")
            if files.get("video") and Path(files["video"]).is_file():
                try:
                    p = self._guide_params()
                    digest = scenario_digest(self._table_to_segments())
                    mark_checkpoint_digest(p, "rendered_digest", digest)
                    self._guide_rendered_digest = digest
                except (OSError, ValueError, KeyError) as exc:
                    self._log(f"Nelze zaznamenat verzi dokončeného scénáře: {exc}")

        if self.queue_current_index is not None:
            idx = self.queue_current_index
            if 0 <= idx < len(self.queue_jobs):
                self.queue_jobs[idx]["status"] = "Hotovo"
                self.queue_jobs[idx]["result"] = files
                self._queue_refresh_table()
                self._log(
                    f"Fronta {idx + 1}/{len(self.queue_jobs)} hotovo: "
                    f"{Path(self.queue_jobs[idx]['params']['video']).name}"
                )
            return

        if files.get("video") and Path(files["video"]).is_file():
            if self._review_open_video(files["video"]):
                self.tabs.setCurrentWidget(self.review_tab)
                self._log("Kontrola videa: výsledné MP4 otevřeno v přehrávači.")
        QMessageBox.information(self, APP_NAME, "Dabing je hotový.\n\n" + text)

    @Slot(str)
    def _on_failed(self, detail: str) -> None:
        self._ai_revise_pending = False
        if self.worker is not None and self.worker.mode.startswith("xtts_"):
            self._xtts_error_active = True
            self.xtts_status.setText("chyba — podrobnosti v logu")
        self._log(detail)
        if self._guided_action in {"prepare", "reading"}:
            self.guide_reading_status.setText("Čtenářské titulky: příprava nedokončena")
        if self.queue_current_index is not None:
            idx = self.queue_current_index
            if 0 <= idx < len(self.queue_jobs):
                self.queue_jobs[idx]["status"] = "Chyba"
                self.queue_jobs[idx]["error"] = detail[-1800:]
                self._queue_refresh_table()
                self._log(
                    f"Fronta {idx + 1}/{len(self.queue_jobs)}: chyba, pokračuji další položkou."
                )
            return

        QMessageBox.critical(
            self,
            APP_NAME,
            "Zpracování se nepodařilo. Podrobnosti jsou v záložce Průběh.\n\n" + detail[-1800:],
        )

    @Slot(str)
    def _on_cancelled(self, detail: str) -> None:
        self._ai_revise_pending = False
        self._log(detail)
        if self.queue_current_index is not None:
            idx = self.queue_current_index
            if 0 <= idx < len(self.queue_jobs):
                self.queue_jobs[idx]["status"] = "Přerušeno"
                self._queue_refresh_table()
            self.queue_stop_requested = True
            return

        QMessageBox.information(
            self,
            APP_NAME,
            ("AI revize byla přerušena. Původní scénář zůstává zachován; "
             "dokončené dávky jsou v checkpointu."
             if self.worker is not None and self.worker.mode == "rewrite_all"
             else "Dávka byla přerušena. Již vygenerované dialogy zůstaly v cache."),
        )

    @Slot()
    def _thread_done(self) -> None:
        was_queue = self.queue_current_index is not None
        guided_action = self._guided_action
        self._guided_action = None
        self.progress.setRange(0, 100)
        self.worker = None
        self.thread = None
        self.queue_current_index = None

        if not self._xtts_error_active:
            self._refresh_xtts_status()

        if was_queue and self.queue_active:
            if self.queue_stop_requested:
                self.queue_active = False
                self._set_busy(False)
                self._queue_refresh_table()
                self._log("Fronta zastavena.")
            else:
                # Keep the application in batch mode and start the next snapshot
                # only after the previous QThread has fully terminated.
                self._set_busy(False)
                self._queue_refresh_table()
                QTimer.singleShot(0, self._queue_run_next)
            return

        self._set_busy(False)
        self._queue_refresh_table()
        if guided_action:
            self.tabs.setCurrentWidget(self.guide_tab)
            if guided_action == "rewrite_all":
                self.tabs.setCurrentWidget(self.script_tab)
                self.guide_status.setText("AI revize hotová – zkontrolujte změny a znovu potvrďte scénář.")
                return
            if guided_action == "prepare":
                self.guide_status.setText("Překlad hotový – zkontrolujte české repliky a potvrďte scénář.")
                return
            if guided_action == "reading":
                if self._guide_reading_ready and self._guide_cloud_ready:
                    QTimer.singleShot(0, self._guide_finish)
                elif self._guide_reading_ready:
                    self.guide_status.setText("Čtenářské titulky hotové. Čekám na výsledek Kaggle.")
                    self.progress.setValue(100)
                else:
                    self.guide_reading_status.setText("Čtenářské titulky: nedokončeno; lze pokračovat přípravou.")
                    self.progress.setValue(0)

    def _set_busy(self, busy: bool) -> None:
        self._wizard_busy = busy
        for w in (
            self.prepare_btn, self.render_btn, self.rebuild_btn, self.repair_btn, self.full_btn, self.regen_btn,
            self.cloud_export_btn, self.cloud_import_btn, self.project_open_btn,
            self.guide_project_btn, self.guide_clip_btn, self.guide_prepare_btn,
            self.guide_review_btn, self.guide_approve_btn, self.guide_import_btn, self.guide_finish_btn, self.guide_voice,
            self.guide_ai_polish, self.guide_alignment, self.guide_group_short, self.guide_reprepare_btn,
            self.guide_ai_structure, self.guide_structure_preview,
            self.scenario_ai_revise_btn, self.scenario_ai_undo_btn,
            self.scenario_ai_instruction,
            self.xtts_install_btn, self.xtts_test_btn, self.xtts_check_btn,
            self.add_profile_btn, self.edit_profile_btn, self.remove_profile_btn,
        ):
            w.setEnabled(not busy)
        for field in (self.video, self.en_srt, self.en_vtt, self.cz_srt, self.tr_en, self.tr_cz, self.output, self.xtts_profile, self.tts_provider, self.table, self.load_scenario_btn):
            field.setEnabled(not busy)
        self.cancel_btn.setEnabled(busy)
        if hasattr(self, "queue_start_btn"):
            self.queue_add_btn.setEnabled(not busy and not self.queue_active)
            self.queue_remove_btn.setEnabled(not busy and not self.queue_active and bool(self.queue_jobs))
            self.queue_clear_btn.setEnabled(not busy and not self.queue_active and bool(self.queue_jobs))
            self.queue_start_btn.setEnabled(
                not busy and not self.queue_active and bool(self.queue_jobs)
            )
            self.queue_stop_btn.setEnabled(self.queue_active)
        self.status.setText("Pracuji…" if busy else "Připraveno.")
        self._wizard_refresh()

    @Slot(str)
    def _log(self, text: str) -> None:
        self.log_box.appendPlainText(text)
        first = text.splitlines()[0] if text.splitlines() else text
        self.status.setText(first[:180])

    def closeEvent(self, event) -> None:  # noqa: N802
        if not self._review_flush_note():
            QMessageBox.warning(self, APP_NAME, "Poznámky k videu se nepodařilo uložit. Aplikaci ponechávám otevřenou.")
            event.ignore()
            return
        if self._update_thread is not None:
            QMessageBox.information(self, APP_NAME, "Probíhá kontrola nebo stahování aktualizace.")
            event.ignore()
            return
        if self.thread and self.thread.isRunning():
            QMessageBox.warning(self, APP_NAME, "Probíhá zpracování. Nejprve jej přerušte nebo nechte dokončit.")
            event.ignore()
            return
        self._save_settings()
        super().closeEvent(event)
