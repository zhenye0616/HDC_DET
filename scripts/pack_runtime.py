"""Build the minimal, one-click Windows runtime zip.

Usage:  uv run python scripts/pack_runtime.py

Stages the live server, its full local-import closure, the HDC bank and rule,
the console files it actually references, a vendored SAM2 Python package, and
one double-click launcher. It deliberately excludes docs, footage, source
renders, tests, developer tools, and the offline CLI.

The zip mirrors the runtime repo layout (src/hdc_det + data + console), so the
launcher and paths.py work identically after extraction. The hdc_det
file set is computed from the server import graph, including function-level
imports. The locked SAM2 package is copied from the build environment so the
advisor machine does not need Git or a source build.
"""
import ast
import datetime
import importlib.metadata
import importlib.util
import os
import zipfile

PREFIX = "HDC_Det_runtime"
PKG_REL = os.path.join("src", "hdc_det")
SEED_FILES = (os.path.join("src", "hdc_det", "server.py"),)
# package files shipped regardless of the import walk
PKG_ALWAYS = ("__init__.py",)
STATIC_FILES = (
    (os.path.join("runtime", "pyproject.toml"), "pyproject.toml"),
    (os.path.join("runtime", "uv.lock"), "uv.lock"),
    (".python-version", ".python-version"),
    ("run_demo.bat", "run_demo.bat"),
    (os.path.join("data", "bank.npz"), os.path.join("data", "bank.npz")),
    (
        os.path.join("data", "video_rule.json"),
        os.path.join("data", "video_rule.json"),
    ),
    (
        os.path.join("console", "Drone Detection Console.dc.html"),
        os.path.join("console", "Drone Detection Console.dc.html"),
    ),
    (
        os.path.join("console", "support.js"),
        os.path.join("console", "support.js"),
    ),
)
STATIC_DIRS = (
    (os.path.join("console", "assets", "sil"),
     os.path.join("console", "assets", "sil")),
)
JUNK_NAMES = {".DS_Store", "__pycache__"}
JUNK_SUFFIXES = (".pyc", ".mp4", ".zip")


class PackError(Exception):
    pass


def _pkg_imports(path):
    """hdc_det submodule names imported anywhere in the file at `path`."""
    with open(path) as f:
        tree = ast.parse(f.read(), filename=path)
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                parts = a.name.split(".")
                if parts[0] == "hdc_det" and len(parts) > 1:
                    found.add(parts[1])
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            parts = node.module.split(".")
            if parts[0] != "hdc_det":
                continue
            if len(parts) > 1:
                found.add(parts[1])
            else:
                # `from hdc_det import x, y` - the names ARE submodules
                found.update(a.name for a in node.names)
    return found


def module_closure(root, seed_files=SEED_FILES):
    """All hdc_det modules reachable from `seed_files` via import statements."""
    pkg_dir = os.path.join(root, PKG_REL)
    local_modules = {os.path.splitext(f)[0] for f in os.listdir(pkg_dir)
                     if f.endswith(".py")}
    missing = [s for s in seed_files
               if not os.path.exists(os.path.join(root, s))]
    if missing:
        raise PackError(f"seed file(s) not found in {root}: {missing}")

    closure, frontier = set(), []
    for seed in seed_files:
        frontier.extend(_pkg_imports(os.path.join(root, seed)))
        stem = os.path.splitext(os.path.basename(seed))[0]
        if stem in local_modules:
            closure.add(stem)
    while frontier:
        mod = frontier.pop()
        if mod in closure:
            continue
        if mod not in local_modules:
            raise PackError(f"imported hdc_det module has no file: {mod}")
        closure.add(mod)
        deps = _pkg_imports(os.path.join(root, PKG_REL, mod + ".py"))
        frontier.extend(deps - closure)
    return closure


def _is_junk(name):
    return name in JUNK_NAMES or name.endswith(JUNK_SUFFIXES)


def _vendored_sam2_files():
    """Installed SAM2 package + required licenses as archive file pairs."""
    spec = importlib.util.find_spec("sam2")
    if spec is None or spec.origin is None:
        raise PackError("SAM2 is not installed in the build environment")
    package_dir = os.path.dirname(spec.origin)
    files = []
    for dirpath, dirnames, filenames in os.walk(package_dir):
        dirnames[:] = [name for name in dirnames if not _is_junk(name)]
        for filename in sorted(filenames):
            if _is_junk(filename):
                continue
            path = os.path.join(dirpath, filename)
            rel = os.path.relpath(path, package_dir)
            archive = os.path.join(PREFIX, "src", "sam2", rel)
            files.append((path, archive))

    try:
        distribution = importlib.metadata.distribution("SAM-2")
    except importlib.metadata.PackageNotFoundError as exc:
        raise PackError("SAM2 distribution metadata is unavailable") from exc
    licenses = []
    for entry in distribution.files or ():
        rel = str(entry).replace("\\", "/")
        if "/licenses/" not in rel:
            continue
        path = os.fspath(distribution.locate_file(entry))
        name = os.path.basename(path)
        archive = os.path.join(PREFIX, "THIRD_PARTY_LICENSES", name)
        licenses.append((path, archive))
    if not licenses:
        raise PackError("SAM2 license files are unavailable")
    return files + licenses


def collect_files(root):
    """(absolute path, archive name) pairs for the runtime package."""
    files = []
    for mod in sorted(module_closure(root)):
        rel = os.path.join(PKG_REL, mod + ".py")
        files.append((os.path.join(root, rel), f"{PREFIX}/{rel}"))
    for name in PKG_ALWAYS:
        rel = os.path.join(PKG_REL, name)
        files.append((os.path.join(root, rel), f"{PREFIX}/{rel}"))
    for source_rel, archive_rel in STATIC_FILES:
        path = os.path.join(root, source_rel)
        if not os.path.exists(path):
            raise PackError(f"required runtime file missing: {source_rel}")
        files.append((path, os.path.join(PREFIX, archive_rel)))
    for source_rel, archive_rel in STATIC_DIRS:
        top = os.path.join(root, source_rel)
        if not os.path.isdir(top):
            raise PackError(f"required runtime directory missing: {source_rel}")
        for dirpath, dirnames, filenames in os.walk(top):
            dirnames[:] = [n for n in dirnames if not _is_junk(n)]
            for fn in sorted(filenames):
                if _is_junk(fn):
                    continue
                path = os.path.join(dirpath, fn)
                rel = os.path.relpath(path, top)
                archive = os.path.join(PREFIX, archive_rel, rel)
                files.append((path, archive))
    files.extend(_vendored_sam2_files())
    return files


def build_zip(files, out_path):
    with zipfile.ZipFile(out_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for path, arcname in files:
            zf.write(path, arcname)


def main():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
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
