#!/bin/bash
# Double-click launcher for the HDC-Det demo (macOS).
set -e
cd "$(dirname "$0")"

echo "============================================"
echo " HDC-Det drone + tank detection demo"
echo "============================================"

if ! command -v uv >/dev/null 2>&1; then
    echo "Installing the uv package manager..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
fi

echo "Installing dependencies (first run downloads several GB - later runs are instant)..."
uv sync --frozen

echo "Starting the detection server..."
export HDC_PART_POINTS=1
uv run python -m hdc_det.server &
SERVER_PID=$!
trap 'kill "$SERVER_PID" 2>/dev/null' EXIT

echo "Waiting for the server to come up (first run also downloads the SAM2 checkpoint)..."
for _ in $(seq 1 180); do
    if curl -s -o /dev/null http://127.0.0.1:7799/api/state; then
        break
    fi
    sleep 1
done

open "http://127.0.0.1:7799/"
echo
echo "Demo console opened in your browser."
echo "Close this window (or press Ctrl+C) to stop the server."
wait "$SERVER_PID"
