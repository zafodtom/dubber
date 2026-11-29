@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    py -3 -m venv .venv
    if errorlevel 1 goto :error
)
call ".venv\Scripts\activate.bat"
python -m pip install -r requirements-dev.txt
if errorlevel 1 goto :error

echo Use .github\workflows\windows-installer.yml for the reproducible LGPL FFmpeg build.
echo The local shortcut intentionally does not bundle imageio-ffmpeg's FFmpeg binary.
pyinstaller --noconfirm --clean --windowed --name Dubber ^
  --collect-submodules imageio_ffmpeg ^
  --collect-submodules keyring.backends ^
  --add-data "dubber\xtts_worker.py;dubber" ^
  --add-data "dubber\moss_worker.py;dubber" ^
  --add-data "LICENSE;." ^
  --add-data "THIRD_PARTY_NOTICES.md;." ^
  app.py
if errorlevel 1 goto :error

echo.
echo Hotovo: dist\Dubber\Dubber.exe
pause
exit /b 0

:error
echo.
echo Build selhal.
pause
exit /b 1
