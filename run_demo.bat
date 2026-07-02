@echo off
setlocal EnableExtensions
title HDC-Det Drone Detection Demo
cd /d "%~dp0"

echo ============================================
echo  HDC-Det drone detection demo
echo ============================================
echo.

rem --- git is required to fetch the SAM2 package on first install ---
where git >nul 2>nul
if errorlevel 1 (
    echo [!] Git not found. Install it from https://git-scm.com/download/win
    echo     It is required to download the SAM2 package on first run.
    pause
    exit /b 1
)

rem --- uv provisions Python 3.12 and every package from uv.lock ---
where uv >nul 2>nul
if errorlevel 1 (
    echo Installing the uv package manager...
    powershell -NoProfile -ExecutionPolicy Bypass -Command "irm https://astral.sh/uv/install.ps1 | iex"
    set "PATH=%USERPROFILE%\.local\bin;%PATH%"
    where uv >nul 2>nul
    if errorlevel 1 (
        echo [!] uv install failed. Install it manually: https://docs.astral.sh/uv/
        pause
        exit /b 1
    )
)

echo Installing dependencies. The first run downloads several GB
echo ^(PyTorch + SAM2^) and can take a while - later runs are instant.
uv sync --frozen
if errorlevel 1 (
    echo [!] Dependency install failed - see the messages above.
    pause
    exit /b 1
)

echo Starting the detection server...
start "HDC-Det server" cmd /k uv run python server.py

echo Waiting for the server to come up ^(first run also downloads
echo the SAM2 checkpoint from Hugging Face^)...
for /l %%i in (1,1,180) do (
    curl -s -o nul http://127.0.0.1:7799/api/state 2>nul && goto ready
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
