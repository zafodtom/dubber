@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [Dubber] Nejprve spustte install.bat.
    exit /b 1
)

".venv\Scripts\python.exe" -m pip show pytest >nul 2>&1
if errorlevel 1 (
    echo [Dubber] Instaluji pytest...
    ".venv\Scripts\python.exe" -m pip install pytest
    if errorlevel 1 exit /b 1
)

echo [Dubber] Kontrola syntaxe...
".venv\Scripts\python.exe" -m compileall -q app.py dubber
if errorlevel 1 exit /b 1

echo [Dubber] Spoustim testy...
".venv\Scripts\python.exe" -m pytest -q
set "test_exit=%errorlevel%"

echo.
if "%test_exit%"=="0" (
    echo [Dubber] TESTY PROSLY.
) else (
    echo [Dubber] TESTY SELHALY. Poslete mi vystup chyby.
)
exit /b %test_exit%
