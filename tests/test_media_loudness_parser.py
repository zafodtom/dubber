from dubber import media


def test_clip_mean_volume_parses_ffmpeg_mean_volume(monkeypatch, tmp_path):
    wav = tmp_path / "voice.wav"
    wav.write_bytes(b"placeholder")

    def fake_capture(args):
        assert "volumedetect" in args
        return "", "[Parsed_volumedetect_0] mean_volume: -23.4 dB\n"

    monkeypatch.setattr(media, "_capture", fake_capture)

    assert media._clip_mean_volume_db(wav) == -23.4


def test_clip_mean_volume_returns_none_when_ffmpeg_has_no_measurement(monkeypatch, tmp_path):
    wav = tmp_path / "voice.wav"
    wav.write_bytes(b"placeholder")
    monkeypatch.setattr(media, "_capture", lambda args: ("", "FFmpeg output without a level"))

    assert media._clip_mean_volume_db(wav) is None
