# Ensures the repo root is importable when running bare `pytest`
# (uv run python -m pytest also works without this).
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
