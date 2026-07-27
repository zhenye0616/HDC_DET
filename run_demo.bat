@echo off
setlocal EnableExtensions
title HDC-Det Drone Detection Demo
cd /d "%~dp0"

set "RUNTIME_TOOLS=%CD%\.runtime-tools"
set "UV_EXE=%RUNTIME_TOOLS%\uv\uv.exe"
set "UV_PYTHON_INSTALL_DIR=%RUNTIME_TOOLS%\python"
set "UV_PROJECT_ENVIRONMENT=%CD%\.venv"
set "PYTHONPATH=%CD%\src"

echo ============================================
echo  HDC-Det drone detection demo
echo ============================================
echo.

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

echo [3/4] Preparing the SAM2.1 tiny model...
"%UV_EXE%" run --no-sync python -c "from huggingface_hub import hf_hub_download; hf_hub_download('facebook/sam2.1-hiera-tiny', filename='sam2.1_hiera_tiny.pt')"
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
echo [!] The SAM2 model download failed.
echo     Check the internet connection, then run this file again.
pause
exit /b 1
