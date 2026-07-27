"""Repo-layout path resolution shared by the runtime, scripts, and tools.

The project root is the directory containing pyproject.toml, found by
walking up from this file. HDC_DET_ROOT overrides it (used by deployments
that relocate the data directory).
"""
import os


def _find_root():
    env = os.environ.get("HDC_DET_ROOT")
    if env:
        return os.path.abspath(env)
    d = os.path.dirname(os.path.abspath(__file__))
    for _ in range(6):
        if os.path.exists(os.path.join(d, "pyproject.toml")):
            return d
        parent = os.path.dirname(d)
        if parent == d:
            break
        d = parent
    return os.getcwd()


ROOT = _find_root()
DATA_DIR = os.path.join(ROOT, "data")
BANK_PATH = os.path.join(DATA_DIR, "bank.npz")
VIDEO_RULE_PATH = os.path.join(DATA_DIR, "video_rule.json")
RENDERS_DIR = os.path.join(DATA_DIR, "renders")
CALIBRATION_DIR = os.path.join(DATA_DIR, "calibration")
CONSOLE_DIR = os.path.join(ROOT, "console")
ASSETS_DIR = os.path.join(ROOT, "assets")
DEMO_SCENES_DIR = os.path.join(ASSETS_DIR, "demo_scenes")
