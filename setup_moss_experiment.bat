@echo off
setlocal
cd /d "%~dp0"

where py >nul 2>nul
if errorlevel 1 (
    echo CHYBA: Windows Python launcher 'py' nebyl nalezen.
    exit /b 1
)

if not exist ".venv-moss\Scripts\python.exe" (
    py -3.12 -m venv ".venv-moss"
    if errorlevel 1 (
        echo CHYBA: Pro MOSS experiment je potreba Python 3.12 x64.
        exit /b 1
    )
)

set "MOSS_PY=.venv-moss\Scripts\python.exe"
"%MOSS_PY%" -m pip install --upgrade pip
if errorlevel 1 exit /b 1

echo Instaluji CPU PyTorch / torchaudio do oddeleneho prostredi...
"%MOSS_PY%" -m pip install torch==2.9.1 torchaudio==2.9.1 --index-url https://download.pytorch.org/whl/cpu
if errorlevel 1 exit /b 1

echo Instaluji experimentalni MOSS dependencies...
"%MOSS_PY%" -m pip install "transformers==5.0.0" "accelerate>=1.2" torchcodec soundfile librosa sentencepiece einops safetensors
if errorlevel 1 exit /b 1

echo.
echo MOSS experimentalni prostredi pripraveno.
echo Model se stahne az pri skutecnem spusteni bez --dry-run.
exit /b 0
