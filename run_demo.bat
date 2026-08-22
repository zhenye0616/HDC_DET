@echo off
setlocal EnableExtensions
title HDC-Det Drone + Tank Detection Demo
cd /d "%~dp0"

if not defined LOCALAPPDATA set "LOCALAPPDATA=%USERPROFILE%\AppData\Local"
set "HDC_RUNTIME_HOME=%LOCALAPPDATA%\HDC-Det"
set "RUNTIME_TOOLS=%HDC_RUNTIME_HOME%\tools"
set "UV_EXE=%RUNTIME_TOOLS%\uv\uv.exe"
set "UV_PYTHON_INSTALL_DIR=%HDC_RUNTIME_HOME%\python"
set "UV_PROJECT_ENVIRONMENT=%HDC_RUNTIME_HOME%\venv"
set "UV_CACHE_DIR=%HDC_RUNTIME_HOME%\uv-cache"
set "HF_HOME=%HDC_RUNTIME_HOME%\huggingface"
set "HF_HUB_DISABLE_TELEMETRY=1"
set "PYTHONPATH=%CD%\src"
set "HDC_PART_POINTS=1"

echo ============================================
echo  HDC-Det drone + tank detection demo
echo ============================================
echo Runtime and model cache: %HDC_RUNTIME_HOME%
echo.

rem --- inference banks ship separately from the lean code archive ---
if not exist "%CD%\data\bank.npz" goto bank_error
if not exist "%CD%\data\bank.manifest.csv" goto bank_error
if not exist "%CD%\data\video_rule.json" goto bank_error
if not exist "%CD%\data\banks\t72_v1.npz" goto bank_error
if not exist "%CD%\data\banks\t72_v1.manifest.csv" goto bank_error
if not exist "%CD%\data\banks\t72_v1.rule.json" goto bank_error
if not exist "%CD%\data\annotations\t72_v1.points.json" goto bank_error

rem --- uv is installed locally; no admin access or existing Python needed ---
if not exist "%UV_EXE%" (
    echo [1/4] Installing the local runtime manager...
    if not exist "%RUNTIME_TOOLS%\uv" mkdir "%RUNTIME_TOOLS%\uv"
    powershell -NoProfile -ExecutionPolicy Bypass -Command "$ErrorActionPreference='Stop'; $env:UV_UNMANAGED_INSTALL='%RUNTIME_TOOLS%\uv'; irm https://astral.sh/uv/install.ps1 | iex"
    if errorlevel 1 goto uv_error
)
if not exist "%UV_EXE%" goto uv_error

echo [2/4] Preparing Python 3.12 and runtime dependencies...
echo       First launch downloads PyTorch and can take several minutes.
"%UV_EXE%" sync --frozen --no-dev --python 3.12
if errorlevel 1 goto dependency_error

echo [3/4] Preparing drone and tank models in the external cache...
echo       First launch downloads SAM2.1 tiny and pinned OWLv2 weights.
"%UV_EXE%" run --no-sync python -c "from huggingface_hub import hf_hub_download, snapshot_download; hf_hub_download('facebook/sam2.1-hiera-tiny', filename='sam2.1_hiera_tiny.pt'); snapshot_download('google/owlv2-base-patch16-ensemble', revision='cfd3195ba4ea9592eec887ded089f4c08eff231d', allow_patterns=['*.json', '*.txt', '*.safetensors'])"
if errorlevel 1 goto model_error

echo [4/4] Starting the detection server...
start "HDC-Det server" cmd /k ""%UV_EXE%" run --no-sync python -m hdc_det.server"

echo Waiting for the server to come up...
for /l %%i in (1,1,180) do (
    powershell -NoProfile -Command "try { Invoke-WebRequest -UseBasicParsing -TimeoutSec 2 http://127.0.0.1:7799/api/state | Out-Null; exit 0 } catch { exit 1 }" >nul 2>nul
    if not errorlevel 1 goto ready
    timeout /t 1 /nobreak >nul
)
echo [!] Server did not respond after 180s - check the "HDC-Det server" window.
pause
exit /b 1

:ready
start "" http://127.0.0.1:7799/
echo.
echo Demo console opened in your browser.
echo Keep the "HDC-Det server" window open; close it to stop the demo.
timeout /t 8 >nul
exit /b 0

:bank_error
echo [!] The separate HDC bank bundle is not installed.
echo.
echo     Extract HDC_Det_runtime_banks_*.zip into the same parent folder
echo     as the code zip. Both archives contain the same HDC_Det_runtime
echo     top-level directory and should be merged.
echo.
echo     Expected drone bank: %CD%\data\bank.npz
echo     Expected tank bank:  %CD%\data\banks\t72_v1.npz
echo.
echo     No Python packages or model weights were downloaded.
pause
exit /b 1

:uv_error
echo [!] Could not install the local runtime manager.
echo     Check the internet connection, then run this file again.
pause
exit /b 1

:dependency_error
echo [!] Runtime dependency installation failed.
echo     Check the internet connection and free disk space, then run again.
pause
exit /b 1

:model_error
echo [!] A model download failed.
echo     Check the internet connection, then run this file again.
pause
exit /b 1
