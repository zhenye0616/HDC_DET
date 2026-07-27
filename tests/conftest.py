# The hdc_det package is importable via the editable install (uv sync).
# CLI scripts and offline tools are plain files in scripts/ and tools/;
# tests import them by adding those directories to sys.path.
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _d in ("scripts", "tools", "src"):
    _p = os.path.join(_ROOT, _d)
    if _p not in sys.path:
        sys.path.insert(0, _p)
