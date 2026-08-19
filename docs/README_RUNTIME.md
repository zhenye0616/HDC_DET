# HDC_Det Runtime Package

This archive contains the runtime server, browser console, HDC bank, and
rendered silhouette assets needed for motion-guided SAM2 + HDC matching.

It intentionally excludes local virtual environments, tests, docs, generated
job outputs, demo videos, screenshots, and model weight/checkpoint files.
SAM2 weights can be downloaded again by the SAM2 package/Hugging Face loader.

## Run

Easiest: double-click the launcher for your platform. It installs `uv` if
needed, installs every package from `uv.lock`, starts the server, and opens
the console in your browser.

- Windows: `run_demo.bat` (needs Git installed for the SAM2 package)
- macOS: `run_demo.command`

Or manually:

```bash
uv sync --frozen
uv run python server.py
```

Then open:

```text
http://127.0.0.1:7799
```

## Optional Model Configuration

By default the runtime uses:

```text
HDC_SAM2_HF_MODEL=facebook/sam2.1-hiera-tiny
```

To use local SAM2 files instead, set both:

```bash
export HDC_SAM2_CHECKPOINT=/path/to/checkpoint.pt
export HDC_SAM2_MODEL_CFG=/path/to/model_cfg.yaml
```

