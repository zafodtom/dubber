# Windows distribution

DUBBER is distributed as an unsigned, per-user Windows x64 application.
The installer does not remove APPDATA settings, LOCALAPPDATA caches or
project directories. The cloud workflow does not require local PyTorch or
model weights.

## DUBBER license

The DUBBER application code is licensed under the MIT License. This license
does not replace or override the licenses of bundled third-party components.
See `LICENSE`, `THIRD_PARTY_NOTICES.md`, `DEPENDENCY_VERSIONS.txt` and
the `THIRD_PARTY_LICENSES` directory shipped with the application.

## FFmpeg

The Windows distribution uses the unmodified LGPL shared FFmpeg build
identified in `ffmpeg/FFMPEG_SOURCE_OFFER.txt`. The file records the exact
upstream release asset and SHA-256. The accompanying FFmpeg license files are
installed under `ffmpeg/licenses`. FFmpeg is a separate executable and shared
DLL set; it is not statically linked into DUBBER.

The corresponding source must remain available from the exact upstream source
revision/build identified by the source offer. If the distributed binary is
modified or rebuilt, the source offer and corresponding source must be updated
to match that binary.

## Qt for Python / PySide6

DUBBER uses the community PySide6 distribution. Qt for Python is offered under
LGPLv3/GPLv3 and commercial terms. The applicable license depends on the
components actually included. DUBBER distributes the Qt libraries dynamically;
the accompanying license texts and package/version inventory are included in
`THIRD_PARTY_LICENSES` and `DEPENDENCY_VERSIONS.txt`, including the LGPLv3
license text at `THIRD_PARTY_LICENSES/Qt/LGPL-3.0-only.txt`. Do not remove or
replace those files when redistributing the application.

The Qt for Python license overview and component-level notices are available at:
- https://doc.qt.io/qtforpython-6/licenses.html
- https://doc.qt.io/qt-6/licensing.html

## Other Python dependencies

The exact Python build environment, including transitive dependencies, is
recorded in `DEPENDENCY_VERSIONS.txt`. Available upstream license texts are
collected into `THIRD_PARTY_LICENSES`; its index identifies packages whose
metadata does not expose a separate license text in the installed wheel.

## Updates and signatures

The installer is unsigned. Windows SmartScreen may therefore display a warning.
Automatic updates are downloaded only from GitHub Releases and verified against
a SHA-256 digest before the installer can be offered for execution.
