# DUBBER – third-party notices

DUBBER's own source code is licensed under the MIT License; see
[`LICENSE`](LICENSE). The MIT license applies only to DUBBER-authored code.
Bundled third-party software remains subject to its own license terms.

## FFmpeg 9.1 (Windows x86-64)

The Windows installer contains the unmodified shared LGPL build
`ffmpeg-n9.1-latest-win64-lgpl-shared-9.1.zip` from the FFmpeg-Builds project.
The build workflow verifies the downloaded archive against a pinned SHA-256
before extracting it. FFmpeg is distributed as a separate executable and
shared DLLs; DUBBER does not statically link FFmpeg.

The installer includes the license/readme files shipped with the FFmpeg build
under `ffmpeg/licenses` and an exact source offer at
`ffmpeg/FFMPEG_SOURCE_OFFER.txt`. That source offer records the upstream
asset URL and digest used for the build. It must be kept with every copy of
the installer. The corresponding FFmpeg source is published by the upstream
FFmpeg project at https://github.com/FFmpeg/FFmpeg/tree/release/9.1.

The exact binary configuration is checked during CI: the audit rejects
`--enable-gpl`, verifies required filters and AAC encoding, and checks that
the source-offer and license files are present. This notice does not claim
that unrelated FFmpeg configurations or optional GPL components are included.

## Qt for Python / PySide6

DUBBER uses the community PySide6 distribution from PyPI. Qt for Python is
offered under LGPLv3/GPLv3 and commercial terms. The applicable terms are
component-specific; see the official Qt for Python licensing and third-party
component notices:

- https://doc.qt.io/qtforpython-6/licenses.html
- https://doc.qt.io/qt-6/licensing.html
- https://pypi.org/project/PySide6/

The application is packaged with Qt shared libraries (dynamic linking).
The exact PySide6, PySide6-Essentials, PySide6-Addons, shiboken6 and Qt
runtime versions used by a particular installer are recorded in
`DEPENDENCY_VERSIONS.txt`. The build also collects license texts exposed by
the installed Python wheel metadata into `THIRD_PARTY_LICENSES`. The LGPL-3.0-only
license text is also included at `THIRD_PARTY_LICENSES/Qt/LGPL-3.0-only.txt`;
consult
its `INDEX.md` for package-specific license metadata and files.

Do not remove the Qt/PySide6 license texts or the dependency inventory when
redistributing the application. This notice is a component inventory, not a
claim that every Qt module is available under the same license. Check the
license of each Qt module actually present in a redistributed build.

## Other Python dependencies and build tools

The build records exact direct and transitive Python package versions in
`DEPENDENCY_VERSIONS.txt`. The build collects license and notice files
exposed by installed distributions into `THIRD_PARTY_LICENSES`. Its index
identifies packages for which the installed wheel exposes no separate license
file; the package metadata and upstream project links should be consulted
for those entries.

PyInstaller's bootloader exception and the licenses of all bundled runtime
components remain applicable. The DUBBER application license does not relicense
the Python interpreter, PyInstaller, Qt, or any other dependency.

## Redistribution

The installer is provided without a warranty by the DUBBER project. Anyone
redistributing the installer must preserve this notice, the MIT license, the
bundled third-party license texts, dependency inventory and FFmpeg source
offer, and must independently satisfy the applicable license terms.
