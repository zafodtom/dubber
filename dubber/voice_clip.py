from __future__ import annotations

import os
import subprocess
import tempfile
from pathlib import Path

from PySide6.QtCore import Qt, QUrl
from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer
from PySide6.QtWidgets import (QCheckBox, QDialog, QDialogButtonBox, QDoubleSpinBox,
                               QFormLayout, QLabel, QLineEdit, QMessageBox,
                               QPushButton, QSlider, QVBoxLayout)

from .media import ffmpeg_exe, source_video_duration, wav_duration


def extract_voice_clip(video, destination, start, duration):
    dst = Path(destination)
    dst.parent.mkdir(parents=True, exist_ok=True)
    total = source_video_duration(str(video))
    if not 0 <= start < total or not 3 <= duration <= 30 or start + duration > total + .02:
        raise ValueError("Vyberte 3–30 sekund uvnitř videa.")
    proc = subprocess.run([ffmpeg_exe(), "-hide_banner", "-nostdin", "-y",
                           "-ss", str(start), "-i", str(video), "-t", str(duration),
                           "-map", "0:a:0", "-vn", "-ac", "1", "-ar", "24000",
                           "-c:a", "pcm_s16le", str(dst)],
                          capture_output=True, timeout=120,
                          creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0)
    if proc.returncode or not dst.is_file() or wav_duration(dst) < 2.95:
        dst.unlink(missing_ok=True)
        raise ValueError("Referenční úsek se nepodařilo získat.")


class VoiceClipDialog(QDialog):
    def __init__(self, video, parent=None):
        super().__init__(parent)
        self.video = video
        self.total = source_video_duration(str(video))
        if self.total < 3:
            raise ValueError("Video je příliš krátké pro hlasovou referenci.")
        self.setWindowTitle("Hlas z aktuálního videa")
        self.resize(540, 300)
        layout = QVBoxLayout(self)
        info = QLabel("Vyberte čistou řeč jednoho mluvčího bez hudby. Používejte hlas se souhlasem nebo příslušným oprávněním.")
        info.setWordWrap(True)
        layout.addWidget(info)
        form = QFormLayout()
        self.start = QDoubleSpinBox()
        self.start.setDecimals(2)
        self.start.setSingleStep(.25)
        self.start.setSuffix(" s")
        self.duration = QDoubleSpinBox()
        self.duration.setRange(3, min(30, self.total))
        self.duration.setValue(min(12, self.total))
        self.duration.setSuffix(" s")
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.name = QLineEdit(Path(video).stem)
        self.persist = QCheckBox("Uložit do knihovny hlasů pro další projekty")
        self.persist.setChecked(True)
        form.addRow("Pozice ve videu", self.slider)
        form.addRow("Začátek", self.start)
        form.addRow("Délka", self.duration)
        form.addRow("Název", self.name)
        form.addRow(self.persist)
        layout.addLayout(form)
        self.temp = tempfile.TemporaryDirectory()
        self.preview = Path(self.temp.name) / "preview.wav"
        self.player = QMediaPlayer(self)
        self.audio = QAudioOutput(self)
        self.player.setAudioOutput(self.audio)
        button = QPushButton("Přehrát vybraný úsek")
        button.clicked.connect(self._preview)
        layout.addWidget(button)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.duration.valueChanged.connect(self._limits)
        self.start.valueChanged.connect(lambda value: self.slider.setValue(round(value*100)))
        self.slider.valueChanged.connect(lambda value: self.start.setValue(value/100))
        self._limits()

    def _limits(self):
        maximum = max(0, self.total-self.duration.value())
        self.start.setRange(0, maximum)
        self.slider.setRange(0, int(maximum*100))

    def _preview(self):
        try:
            self.player.stop()
            self.player.setSource(QUrl())
            extract_voice_clip(self.video, self.preview, self.start.value(), self.duration.value())
            self.player.setSource(QUrl.fromLocalFile(str(self.preview)))
            self.player.play()
        except Exception as exc:
            QMessageBox.warning(self, self.windowTitle(), str(exc))

    def done(self, result):
        self.player.stop()
        self.player.setSource(QUrl())
        self.temp.cleanup()
        super().done(result)
