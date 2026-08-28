@echo off
setlocal
cd /d "%~dp0"

echo [Dubber] Vytvarim Python virtualni prostredi...
if not exist ".venv\Scripts\python.exe" (
    py -3 -m venv .venv
    if errorlevel 1 goto :error
)

call ".venv\Scripts\activate.bat"
python -m pip install --upgrade pip
if errorlevel 1 goto :error
python -m pip install -r requirements.txt
if errorlevel 1 goto :error

echo.
echo [Dubber] Instalace hotova. Spustte run.bat
pause
exit /b 0

:error
echo.
echo [Dubber] Instalace selhala. Zkontrolujte, zda je nainstalovan Python 3.11 nebo novejsi.
pause
exit /b 1
