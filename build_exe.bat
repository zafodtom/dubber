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

pyinstaller --noconfirm --clean --windowed --name Dubber ^
  --collect-all imageio_ffmpeg ^
  --collect-submodules keyring.backends ^
  --collect-submodules websocket ^
  --add-data "dubber\xtts_worker.py;dubber" ^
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
