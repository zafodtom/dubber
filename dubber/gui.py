from __future__ import annotations

import json
import os
import traceback
from dataclasses import asdict
from pathlib import Path

import keyring
from PySide6.QtCore import QObject, QThread, Signal, Slot
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout,
    QHBoxLayout, QHeaderView, QLabel, QLineEdit, QMainWindow, QMessageBox,
    QPlainTextEdit, QProgressBar, QPushButton, QTableWidget, QTableWidgetItem,
    QTabWidget, QVBoxLayout, QWidget,
)

from .models import DubbingSegment, seconds_to_ts
from .pipeline import DubberPipeline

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
    finished = Signal(object)
    failed = Signal(str)
    done = Signal()

    def __init__(self, mode: str, params: dict, segments: list[dict] | None = None, voice_instruction: str = "") -> None:
        super().__init__()
        self.mode = mode
        self.params = params
        self.segment_dicts = segments or []
        self.voice_instruction = voice_instruction

    @Slot()
    def run(self) -> None:
        try:
            p = self.params
            pipe = DubberPipeline(
                api_key=p["api_key"], text_model=p["text_model"], tts_model=p["tts_model"],
                voice=p["voice"], timing_mode=p["timing_mode"],
                verify_tts_text=p["verify_tts_text"],
                fallback_on_mismatch=p["fallback_on_mismatch"],
                fallback_tts_model=p["fallback_tts_model"],
                log=self.log.emit, progress=self.progress.emit,
            )
            if self.mode in {"prepare", "full"}:
                segments, instruction = pipe.prepare(
                    p["en_srt"], p.get("cz_srt") or None,
                    p.get("transcript_en") or None, p.get("transcript_cz") or None,
                )
                self.prepared.emit([asdict(s) for s in segments], instruction)
                if self.mode == "prepare":
                    return
            else:
                segments = [DubbingSegment(**d) for d in self.segment_dicts]
                instruction = self.voice_instruction

            result = pipe.render(
                video=p["video"], segments=segments, voice_instruction=instruction,
                output_dir=p["output_dir"], generate_cz_only=p["cz_only"],
            )
            self.finished.emit(result)
        except Exception:
            self.failed.emit(traceback.format_exc())
        finally:
            self.done.emit()


class FileRow(QWidget):
    changed = Signal()

    def __init__(self, mode: str, filt: str, optional: bool = False) -> None:
        super().__init__()
        self.mode, self.filt, self.optional = mode, filt, optional
        self.edit = QLineEdit()
        self.edit.textChanged.connect(self.changed.emit)
        btn = QPushButton("…")
        btn.setFixedWidth(36)
        btn.clicked.connect(self.browse)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.edit, 1)
        lay.addWidget(btn)

    def browse(self) -> None:
        if self.mode == "dir":
            value = QFileDialog.getExistingDirectory(self, "Vyber výstupní složku", self.edit.text() or str(Path.home()))
        else:
            value, _ = QFileDialog.getOpenFileName(self, "Vyber soubor", self.edit.text() or str(Path.home()), self.filt)
        if value:
            self.edit.setText(value)

    def text(self) -> str:
        return self.edit.text().strip()

    def setText(self, value: str) -> None:
        self.edit.setText(value or "")


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Dubber – OpenAI český dabing")
        self.resize(1180, 800)
        self.segments: list[dict] = []
        self.thread: QThread | None = None
        self.worker: Worker | None = None
        self._build_ui()
        self._load_settings()

    def _build_ui(self) -> None:
        root = QWidget()
        outer = QVBoxLayout(root)
        self.tabs = QTabWidget()
        outer.addWidget(self.tabs, 1)
        self.setCentralWidget(root)

        # INPUT TAB
        input_tab = QWidget()
        form = QFormLayout(input_tab)
        self.video = FileRow("file", "Video (*.mp4 *.mkv *.mov *.avi);;Všechny soubory (*)")
        self.en_srt = FileRow("file", "Titulky (*.srt);;Všechny soubory (*)")
        self.cz_srt = FileRow("file", "Titulky (*.srt);;Všechny soubory (*)", optional=True)
        self.tr_en = FileRow("file", "Transcript (*.docx *.txt);;Všechny soubory (*)", optional=True)
        self.tr_cz = FileRow("file", "Transcript (*.docx *.txt);;Všechny soubory (*)", optional=True)
        self.output = FileRow("dir", "", optional=False)
        form.addRow("Video *", self.video)
        form.addRow("Anglické SRT *", self.en_srt)
        form.addRow("České SRT (volitelné)", self.cz_srt)
        form.addRow("EN transcript (volitelný)", self.tr_en)
        form.addRow("CZ transcript (volitelný)", self.tr_cz)
        form.addRow("Výstupní složka *", self.output)

        self.api_key = QLineEdit()
        self.api_key.setEchoMode(QLineEdit.Password)
        self.save_key = QCheckBox("Uložit API klíč bezpečně do systémového úložiště")
        key_wrap = QWidget()
        key_lay = QVBoxLayout(key_wrap); key_lay.setContentsMargins(0, 0, 0, 0)
        key_lay.addWidget(self.api_key); key_lay.addWidget(self.save_key)
        form.addRow("OpenAI API key *", key_wrap)

        self.text_model = QComboBox(); self.text_model.setEditable(True)
        self.text_model.addItems(["gpt-5.6-luna", "gpt-5.6-terra", "gpt-5.6-sol"])

        self.tts_model = QComboBox(); self.tts_model.setEditable(True)
        self.tts_model.addItems([
            "gpt-realtime-2.1-mini",
            "gpt-realtime-2.1",
            "gpt-4o-mini-tts-2025-12-15",
        ])

        self.voice = QComboBox()
        self.voice.addItems(["marin", "cedar", "coral", "sage", "shimmer", "alloy", "ash", "ballad", "echo", "verse"])

        self.timing_mode = QComboBox()
        self.timing_mode.addItem("Adaptivní – model + jemné dorovnání", "adaptive")
        self.timing_mode.addItem("Pouze model – bez FFmpeg zrychlení", "model_only")
        self.timing_mode.addItem("Přesné – těsnější finální dorovnání", "precise")

        self.verify_tts_text = QCheckBox("Ověřit transkript vygenerovaného audia proti textu titulku")
        self.verify_tts_text.setChecked(True)

        self.fallback_on_mismatch = QCheckBox("Při odmítnutí nebo změně textu použít legacy TTS")
        self.fallback_on_mismatch.setChecked(True)
        self.fallback_tts_model = QComboBox(); self.fallback_tts_model.setEditable(True)
        self.fallback_tts_model.addItems(["gpt-4o-mini-tts-2025-12-15"])

        form.addRow("Model pro text", self.text_model)
        form.addRow("Hlasový model", self.tts_model)
        form.addRow("Hlas", self.voice)
        form.addRow("Časování TTS", self.timing_mode)
        form.addRow("Kontrola textu", self.verify_tts_text)
        form.addRow("Fallback", self.fallback_on_mismatch)
        form.addRow("Fallback TTS model", self.fallback_tts_model)
        realtime_info = QLabel(
            "Doporučeno: gpt-realtime-2.1-mini. Jedna Realtime session drží stejný hlas pro celé video; "
            "cílová délka každého titulku se posílá přímo modelu."
        )
        realtime_info.setWordWrap(True)
        form.addRow("", realtime_info)

        audio_info = QLabel("Stopa 1: původní zvuk • Stopa 2: Český dabing")
        self.cz_only = QCheckBox("Vytvořit navíc variantu pouze s českým hlasem"); self.cz_only.setChecked(True)
        form.addRow("Audio v hlavním MP4", audio_info)
        form.addRow("Další výstup", self.cz_only)
        self.tabs.addTab(input_tab, "1. Vstupy a nastavení")

        # SCRIPT TAB
        script_tab = QWidget(); script_lay = QVBoxLayout(script_tab)
        script_lay.addWidget(QLabel("Instrukce pro TTS (OpenAI je automaticky vytvoří podle obsahu videa; lze ručně upravit):"))
        self.voice_instruction = QPlainTextEdit(); self.voice_instruction.setPlaceholderText("Vznikne po přípravě textů…")
        self.voice_instruction.setMaximumHeight(150)
        script_lay.addWidget(self.voice_instruction)
        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(["ID", "Start", "Konec", "Okno [s]", "Český dabing", "Lokální intonace"])
        hdr = self.table.horizontalHeader(); hdr.setSectionResizeMode(QHeaderView.ResizeToContents); hdr.setSectionResizeMode(4, QHeaderView.Stretch); hdr.setSectionResizeMode(5, QHeaderView.Stretch)
        script_lay.addWidget(self.table, 1)
        self.tabs.addTab(script_tab, "2. Dabingový scénář")

        # LOG TAB
        log_tab = QWidget(); log_lay = QVBoxLayout(log_tab)
        self.log_box = QPlainTextEdit(); self.log_box.setReadOnly(True)
        log_lay.addWidget(self.log_box)
        self.tabs.addTab(log_tab, "3. Průběh")

        # BOTTOM CONTROLS
        controls = QHBoxLayout()
        self.prepare_btn = QPushButton("Připravit texty a styl hlasu")
        self.prepare_btn.clicked.connect(lambda: self._start("prepare"))
        self.render_btn = QPushButton("Vytvořit hotové video")
        self.render_btn.clicked.connect(self._render_clicked)
        self.full_btn = QPushButton("▶ Spustit vše automaticky")
        self.full_btn.setDefault(True); self.full_btn.clicked.connect(lambda: self._start("full"))
        controls.addWidget(self.prepare_btn); controls.addWidget(self.render_btn); controls.addStretch(1); controls.addWidget(self.full_btn)
        outer.addLayout(controls)
        self.progress = QProgressBar(); self.progress.setRange(0, 100); outer.addWidget(self.progress)
        self.status = QLabel("Připraveno."); outer.addWidget(self.status)

    def _load_settings(self) -> None:
        try:
            data = json.loads(settings_path().read_text(encoding="utf-8")) if settings_path().exists() else {}
        except Exception:
            data = {}
        self.output.setText(data.get("output", ""))
        self.text_model.setCurrentText(data.get("text_model", "gpt-5.6-luna"))
        saved_tts = data.get("tts_model", "gpt-realtime-2.1-mini")
        if saved_tts == "gpt-4o-mini-tts":
            saved_tts = "gpt-realtime-2.1-mini"
        self.tts_model.setCurrentText(saved_tts)
        self.voice.setCurrentText(data.get("voice", "marin"))
        timing = data.get("timing_mode", "adaptive")
        timing_i = self.timing_mode.findData(timing)
        self.timing_mode.setCurrentIndex(timing_i if timing_i >= 0 else 0)
        self.verify_tts_text.setChecked(bool(data.get("verify_tts_text", True)))
        self.fallback_on_mismatch.setChecked(bool(data.get("fallback_on_mismatch", True)))
        self.fallback_tts_model.setCurrentText(
            data.get("fallback_tts_model", "gpt-4o-mini-tts-2025-12-15")
        )
        self.cz_only.setChecked(bool(data.get("cz_only", True)))
        try:
            saved = keyring.get_password(KEYRING_SERVICE, KEYRING_USER)
            if saved:
                self.api_key.setText(saved); self.save_key.setChecked(True)
        except Exception:
            pass
        if not self.api_key.text() and os.getenv("OPENAI_API_KEY"):
            self.api_key.setText(os.environ["OPENAI_API_KEY"])

    def _save_settings(self) -> None:
        data = {
            "output": self.output.text(), "text_model": self.text_model.currentText().strip(),
            "tts_model": self.tts_model.currentText().strip(), "voice": self.voice.currentText(),
            "timing_mode": self.timing_mode.currentData() or "adaptive",
            "verify_tts_text": self.verify_tts_text.isChecked(),
            "fallback_on_mismatch": self.fallback_on_mismatch.isChecked(),
            "fallback_tts_model": self.fallback_tts_model.currentText().strip(),
            "cz_only": self.cz_only.isChecked(),
        }
        settings_path().write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        try:
            if self.save_key.isChecked() and self.api_key.text().strip():
                keyring.set_password(KEYRING_SERVICE, KEYRING_USER, self.api_key.text().strip())
            elif not self.save_key.isChecked():
                try: keyring.delete_password(KEYRING_SERVICE, KEYRING_USER)
                except Exception: pass
        except Exception as exc:
            self._log(f"Varování: API klíč se nepodařilo uložit do keyringu: {exc}")

    def _params(self) -> dict:
        return {
            "video": self.video.text(), "en_srt": self.en_srt.text(), "cz_srt": self.cz_srt.text(),
            "transcript_en": self.tr_en.text(), "transcript_cz": self.tr_cz.text(),
            "output_dir": self.output.text(), "api_key": self.api_key.text().strip(),
            "text_model": self.text_model.currentText().strip(), "tts_model": self.tts_model.currentText().strip(),
            "voice": self.voice.currentText(),
            "timing_mode": self.timing_mode.currentData() or "adaptive",
            "verify_tts_text": self.verify_tts_text.isChecked(),
            "fallback_on_mismatch": self.fallback_on_mismatch.isChecked(),
            "fallback_tts_model": self.fallback_tts_model.currentText().strip(),
            "cz_only": self.cz_only.isChecked(),
        }

    def _validate(self, render: bool = False) -> bool:
        p = self._params()
        required = [("OpenAI API key", p["api_key"]), ("Anglické SRT", p["en_srt"])]
        if render:
            required += [("Video", p["video"]), ("Výstupní složka", p["output_dir"])]
        missing = [name for name, value in required if not value]
        bad_files = [name for name, value in [("Video", p["video"]), ("Anglické SRT", p["en_srt"])] if value and not Path(value).exists()]
        if missing or bad_files:
            msg = "Chybí: " + ", ".join(missing) if missing else ""
            if bad_files: msg += ("\n" if msg else "") + "Soubor nebyl nalezen: " + ", ".join(bad_files)
            QMessageBox.warning(self, APP_NAME, msg); return False
        return True

    def _table_to_segments(self) -> list[dict]:
        result: list[dict] = []
        for row, base in enumerate(self.segments):
            item = dict(base)
            item["czech_text"] = self.table.item(row, 4).text().strip() if self.table.item(row, 4) else ""
            item["delivery"] = self.table.item(row, 5).text().strip() if self.table.item(row, 5) else ""
            result.append(item)
        return result

    def _fill_table(self, segments: list[dict]) -> None:
        self.segments = segments
        self.table.setRowCount(len(segments))
        for r, s in enumerate(segments):
            vals = [s["id"], seconds_to_ts(s["start"]), seconds_to_ts(s["end"]), f"{s['end'] - s['start']:.2f}", s.get("czech_text", ""), s.get("delivery", "")]
            for c, value in enumerate(vals):
                item = QTableWidgetItem(str(value))
                if c < 4 or (c == 4 and s.get("locked_text", False)):
                    item.setFlags(item.flags() & ~item.flags().ItemIsEditable)
                    if c == 4 and s.get("locked_text", False):
                        item.setToolTip("Text je převzat přesně z českého SRT a je uzamčen.")
                self.table.setItem(r, c, item)

    def _render_clicked(self) -> None:
        if not self.segments:
            QMessageBox.information(self, APP_NAME, "Nejdřív připravte dabingový scénář, nebo použijte „Spustit vše automaticky“.")
            return
        self._start("render")

    def _start(self, mode: str) -> None:
        if self.thread and self.thread.isRunning(): return
        if not self._validate(render=(mode != "prepare")): return
        self._save_settings()
        if mode == "render" and not self.voice_instruction.toPlainText().strip():
            QMessageBox.warning(self, APP_NAME, "Chybí instrukce pro hlas. Nejdřív připravte scénář."); return

        self.progress.setValue(0); self._set_busy(True)
        self.tabs.setCurrentIndex(2)
        self.thread = QThread(self)
        segs = self._table_to_segments() if mode == "render" else None
        self.worker = Worker(mode, self._params(), segs, self.voice_instruction.toPlainText().strip())
        self.worker.moveToThread(self.thread)
        self.thread.started.connect(self.worker.run)
        self.worker.log.connect(self._log); self.worker.progress.connect(self.progress.setValue)
        self.worker.prepared.connect(self._on_prepared); self.worker.finished.connect(self._on_finished)
        self.worker.failed.connect(self._on_failed); self.worker.done.connect(self._thread_done)
        self.worker.done.connect(self.thread.quit); self.thread.finished.connect(self.thread.deleteLater)
        self.thread.start()

    @Slot(object, str)
    def _on_prepared(self, segments: object, instruction: str) -> None:
        self._fill_table(list(segments)); self.voice_instruction.setPlainText(instruction)
        self._log(f"Scénář připraven: {len(self.segments)} segmentů.")

    @Slot(object)
    def _on_finished(self, result: object) -> None:
        files = dict(result)
        text = "\n".join(f"{k}: {v}" for k, v in files.items())
        self._log("Výstupy:\n" + text)
        QMessageBox.information(self, APP_NAME, "Dabing je hotový.\n\n" + text)

    @Slot(str)
    def _on_failed(self, detail: str) -> None:
        self._log(detail)
        QMessageBox.critical(self, APP_NAME, "Zpracování se nepodařilo. Podrobnosti jsou v záložce Průběh.\n\n" + detail[-1800:])

    @Slot()
    def _thread_done(self) -> None:
        self._set_busy(False); self.worker = None; self.thread = None

    def _set_busy(self, busy: bool) -> None:
        for w in (self.prepare_btn, self.render_btn, self.full_btn): w.setEnabled(not busy)
        self.status.setText("Pracuji…" if busy else "Připraveno.")

    @Slot(str)
    def _log(self, text: str) -> None:
        self.log_box.appendPlainText(text); self.status.setText(text.splitlines()[0][:160])

    def closeEvent(self, event) -> None:  # noqa: N802
        if self.thread and self.thread.isRunning():
            QMessageBox.warning(self, APP_NAME, "Probíhá zpracování. Nejdřív jej nechte dokončit.")
            event.ignore(); return
        self._save_settings(); super().closeEvent(event)
