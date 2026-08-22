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
BANKS_DIR = os.path.join(DATA_DIR, "banks")
DEFAULT_BANK_PATH = os.path.join(DATA_DIR, "bank.npz")


def resolve_bank_path(selector=None):
    """Resolve a bank selector to a .npz path (HDC_BANK contract).

    None/empty -> the default live bank. An absolute or ~ path is used
    as-is; a value containing a path separator is ROOT-relative; a bare
    name selects data/banks/<name>.npz (.npz appended when missing).
    """
    if not selector:
        return DEFAULT_BANK_PATH
    p = os.path.expanduser(selector)
    if os.path.isabs(p):
        return os.path.abspath(p)
    if os.sep in p or (os.altsep and os.altsep in p):
        return os.path.abspath(os.path.join(ROOT, p))
    if not p.endswith(".npz"):
        p += ".npz"
    return os.path.join(BANKS_DIR, p)


def video_rule_path_for_bank(bank_path):
    """The locked rule bound to a bank: the default bank keeps
    data/video_rule.json; any other bank uses a <bank>.rule.json sibling
    (missing file -> load_runtime_rule's safe not-locked fallback)."""
    bank_path = os.path.abspath(bank_path)
    if bank_path == os.path.abspath(DEFAULT_BANK_PATH):
        return os.path.join(DATA_DIR, "video_rule.json")
    base, _ = os.path.splitext(bank_path)
    return base + ".rule.json"


BANK_PATH = resolve_bank_path(os.environ.get("HDC_BANK"))
VIDEO_RULE_PATH = video_rule_path_for_bank(BANK_PATH)
RENDERS_DIR = os.path.join(DATA_DIR, "renders")
CALIBRATION_DIR = os.path.join(DATA_DIR, "calibration")
CONSOLE_DIR = os.path.join(ROOT, "console")
ASSETS_DIR = os.path.join(ROOT, "assets")
DEMO_SCENES_DIR = os.path.join(ASSETS_DIR, "demo_scenes")
