# DUBBER third-party notices

DUBBER's own source code is MIT-licensed; see [LICENSE](LICENSE).

## FFmpeg

The Windows installer contains the x86_64 shared LGPL build `ffmpeg-n9.1-latest-win64-lgpl-shared-9.1.zip` from the [FFmpeg-Builds release](https://github.com/FFmpeg-Builds/FFmpeg-Builds/releases/tag/latest). The release workflow verifies its SHA-256 before packaging and installs its accompanying license and README files under `ffmpeg/licenses`.

The corresponding source code is available from the [FFmpeg source repository](https://github.com/FFmpeg/FFmpeg), release branch 9.1. The exact asset URL, asset id, and checksum are recorded in `FFMPEG_SOURCE_OFFER.txt` next to every installer and in the installed `ffmpeg/FFMPEG_SOURCE_OFFER.txt`. DUBBER uses FFmpeg as an unmodified, separate shared executable and DLL set.

## Python and Qt stack

The installer is built with Python 3.12, PySide6/Qt, PyInstaller, imageio-ffmpeg, openai, python-docx and keyring. Exact direct and transitive versions used for each build are recorded in `DEPENDENCY_VERSIONS.txt` and shipped with the installer. Their upstream license texts are retained by the respective Python distributions; the build manifest identifies each package and version for reproducibility.
