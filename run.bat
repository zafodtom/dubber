@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [Dubber] Aplikace neni nainstalovana. Spoustim instalaci...
    call install.bat
    if errorlevel 1 exit /b 1
)

call ".venv\Scripts\activate.bat"
python app.py
if errorlevel 1 (
    echo.
    echo [Dubber] Aplikace skoncila chybou.
    pause
)
