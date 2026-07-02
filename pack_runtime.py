"""Build the runtime-only distribution zip.

Usage:  uv run python pack_runtime.py

Stages the live server, its full local-import closure, the HDC bank,
render/console assets, env pins (pyproject.toml + uv.lock), and the
double-click launchers under HDC_Det_runtime/ and writes
HDC_Det_runtime_<date>.zip next to this file.

The python file set is computed from the import graph (seeds: server,
track_video), so a module imported anywhere - including inside a
function, like roi_zoom - cannot be left out of the archive.
"""
import ast
import datetime
import os
import zipfile

PREFIX = "HDC_Det_runtime"
SEEDS = ("server", "track_video")
DATA_FILES = ("pyproject.toml", "uv.lock", ".python-version",
              "README_RUNTIME.md", "run_demo.bat", "run_demo.command",
              "bank.npz")
DATA_DIRS = ("renders", "console")
JUNK_NAMES = {".DS_Store", "__pycache__"}
JUNK_SUFFIXES = (".pyc", ".mp4", ".zip")


class PackError(Exception):
    pass


def _local_imports(path, local_modules):
    with open(path) as f:
        tree = ast.parse(f.read(), filename=path)
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            names = [node.module]
        else:
            continue
        for name in names:
            top = name.split(".")[0]
            if top in local_modules:
                found.add(top)
    return found


def module_closure(root, seeds=SEEDS):
    """All local modules reachable from `seeds` via import statements."""
    local_modules = {os.path.splitext(f)[0] for f in os.listdir(root)
                     if f.endswith(".py")}
    missing = [s for s in seeds if s not in local_modules]
    if missing:
        raise PackError(f"seed module(s) not found in {root}: {missing}")
    closure, frontier = set(), list(seeds)
    while frontier:
        mod = frontier.pop()
        if mod in closure:
            continue
        closure.add(mod)
        deps = _local_imports(os.path.join(root, mod + ".py"), local_modules)
        frontier.extend(deps - closure)
    return closure


def _is_junk(name):
    return name in JUNK_NAMES or name.endswith(JUNK_SUFFIXES)


def collect_files(root):
    """(absolute path, archive name) pairs for the runtime package."""
    files = []
    for mod in sorted(module_closure(root)):
        files.append((os.path.join(root, mod + ".py"), f"{PREFIX}/{mod}.py"))
    for name in DATA_FILES:
        path = os.path.join(root, name)
        if not os.path.exists(path):
            raise PackError(f"required runtime file missing: {name}")
        files.append((path, f"{PREFIX}/{name}"))
    for d in DATA_DIRS:
        top = os.path.join(root, d)
        if not os.path.isdir(top):
            raise PackError(f"required runtime directory missing: {d}")
        for dirpath, dirnames, filenames in os.walk(top):
            dirnames[:] = [n for n in dirnames if not _is_junk(n)]
            for fn in sorted(filenames):
                if _is_junk(fn):
                    continue
                path = os.path.join(dirpath, fn)
                rel = os.path.relpath(path, root)
                files.append((path, f"{PREFIX}/{rel}"))
    return files


def build_zip(files, out_path):
    with zipfile.ZipFile(out_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for path, arcname in files:
            if arcname.endswith(".command"):
                # Force the exec bit regardless of source-file mode so the
                # macOS launcher stays double-clickable after extraction.
                zi = zipfile.ZipInfo.from_file(path, arcname)
                zi.compress_type = zipfile.ZIP_DEFLATED
                zi.external_attr |= 0o755 << 16
                with open(path, "rb") as f:
                    zf.writestr(zi, f.read())
            else:
                zf.write(path, arcname)


def main():
    root = os.path.dirname(os.path.abspath(__file__))
    files = collect_files(root)
    out = os.path.join(
        root, f"{PREFIX}_{datetime.date.today().isoformat()}.zip")
    build_zip(files, out)
    size_mb = os.path.getsize(out) / 1e6
    py_count = sum(1 for _, a in files if a.endswith(".py"))
    print(f"{out}")
    print(f"  {len(files)} files ({py_count} python modules), {size_mb:.0f} MB")


if __name__ == "__main__":
    main()
