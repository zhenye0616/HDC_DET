"""Build split, one-click Windows runtime archives.

Usage:  uv run python scripts/pack_runtime.py
        uv run python scripts/pack_runtime.py --profile banks
        uv run python scripts/pack_runtime.py --profile full

The default ``code`` profile stages the live server, its full local-import
closure, the console files it actually references, a vendored SAM2 Python
package, and one double-click launcher. It deliberately contains no HDC bank,
rule, manifest, or memory thumbnail. The separate ``banks`` profile contains
those inference assets under the same top-level directory, so extracting both
archives into one parent recreates the complete runtime. ``full`` remains an
optional verification/convenience profile.

The zip mirrors the runtime repo layout (src/hdc_det + data + console), so the
launcher and paths.py work identically after extraction. The hdc_det
file set is computed from the server import graph, including function-level
imports. The locked SAM2 package is copied from the build environment so the
advisor machine does not need Git or a source build.
"""
import argparse
import ast
import base64
import csv
import datetime
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import importlib.metadata
import importlib.util
import io
import json
import os
import re
import tempfile
import zipfile

import numpy as np

PREFIX = "HDC_Det_runtime"
PKG_REL = os.path.join("src", "hdc_det")
SEED_FILES = (os.path.join("src", "hdc_det", "server.py"),)
DEFAULT_BANK_MANIFEST = os.path.join("data", "bank.manifest.csv")
TANK_BANK_MANIFEST = os.path.join("data", "banks", "t72_v1.manifest.csv")
# package files shipped regardless of the import walk
PKG_ALWAYS = ("__init__.py",)
CODE_STATIC_FILES = (
    (os.path.join("runtime", "pyproject.toml"), "pyproject.toml"),
    (os.path.join("runtime", "uv.lock"), "uv.lock"),
    (os.path.join("docs", "README_RUNTIME.md"), "README.md"),
    (".python-version", ".python-version"),
    ("run_demo.bat", "run_demo.bat"),
    (
        os.path.join("console", "Drone Detection Console.dc.html"),
        os.path.join("console", "Drone Detection Console.dc.html"),
    ),
    (
        os.path.join("console", "support.js"),
        os.path.join("console", "support.js"),
    ),
)
BANK_STATIC_FILES = (
    (os.path.join("data", "bank.npz"), os.path.join("data", "bank.npz")),
    (
        os.path.join("data", "video_rule.json"),
        os.path.join("data", "video_rule.json"),
    ),
    (
        os.path.join("data", "banks", "t72_v1.npz"),
        os.path.join("data", "banks", "t72_v1.npz"),
    ),
    (
        os.path.join("data", "banks", "t72_v1.rule.json"),
        os.path.join("data", "banks", "t72_v1.rule.json"),
    ),
    (
        os.path.join("data", "annotations", "t72_v1.points.json"),
        os.path.join("data", "annotations", "t72_v1.points.json"),
    ),
)
BANK_MANIFESTS = (DEFAULT_BANK_MANIFEST, TANK_BANK_MANIFEST)
CODE_STATIC_DIRS = (
    (
        os.path.join("console", "assets", "vendor"),
        os.path.join("console", "assets", "vendor"),
    ),
)
JUNK_NAMES = {".DS_Store", "__pycache__"}
JUNK_SUFFIXES = (".pyc", ".mp4", ".zip")
MODEL_WEIGHT_SUFFIXES = (
    ".bin", ".ckpt", ".gguf", ".onnx", ".pt", ".pth", ".safetensors"
)
NON_RUNTIME_PAYLOAD_SUFFIXES = (
    ".7z", ".avi", ".mov", ".mp4", ".mkv", ".tar", ".tar.gz",
    ".tgz", ".webm", ".zip",
)
# The two HDC banks are required runtime data and are each below 48 MiB.
# Everything else is small. These caps turn "lean" into a build invariant so
# a copied checkpoint, clip, or corpus cannot silently inflate a release.
MAX_RUNTIME_MEMBER_BYTES = 48 * 1024 * 1024
MAX_RUNTIME_UNCOMPRESSED_BYTES = 100 * 1024 * 1024
MAX_RUNTIME_ARCHIVE_BYTES = 96 * 1024 * 1024
MAX_CODE_ARCHIVE_BYTES = 2 * 1024 * 1024
RELEASE_MANIFEST_SCHEMA = 1
_ZIP_TIMESTAMP = (1980, 1, 1, 0, 0, 0)


class PackError(Exception):
    pass


@dataclass(frozen=True)
class GeneratedFile:
    """Bytes generated during packaging instead of copied from the checkout."""

    content: bytes


@dataclass(frozen=True)
class ArchiveResult:
    """Identity and output paths for one validated runtime archive."""

    path: str
    checksum_path: str
    size: int
    sha256: str
    contents_sha256: str
    release_manifest: str
    reused: bool


def _payload_size(source):
    if isinstance(source, GeneratedFile):
        return len(source.content)
    return os.path.getsize(source)


def _validate_runtime_file_set(files):
    """Reject path escapes, duplicate members, weights, and size regressions."""
    seen = set()
    total = 0
    prefix = PREFIX + "/"
    for source, raw_archive in files:
        archive = raw_archive.replace("\\", "/")
        normalized = os.path.normpath(archive).replace("\\", "/")
        if archive != normalized or not archive.startswith(prefix):
            raise PackError(f"unsafe runtime archive path: {raw_archive}")
        if archive in seen:
            raise PackError(f"duplicate runtime archive member: {archive}")
        seen.add(archive)

        lower = archive.lower()
        if lower.endswith(MODEL_WEIGHT_SUFFIXES):
            raise PackError(f"model weight/checkpoint cannot be packaged: {archive}")
        if lower.endswith(NON_RUNTIME_PAYLOAD_SUFFIXES):
            raise PackError(f"non-runtime payload cannot be packaged: {archive}")

        size = _payload_size(source)
        if size > MAX_RUNTIME_MEMBER_BYTES:
            raise PackError(
                f"runtime member exceeds {MAX_RUNTIME_MEMBER_BYTES // (1024 * 1024)} "
                f"MiB cap: {archive} ({size} bytes)"
            )
        total += size
    if total > MAX_RUNTIME_UNCOMPRESSED_BYTES:
        raise PackError(
            "runtime payload exceeds "
            f"{MAX_RUNTIME_UNCOMPRESSED_BYTES // (1024 * 1024)} MiB cap: "
            f"{total} bytes"
        )
    return total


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


def _validate_console_boot_assets(root):
    """Fail packaging if generated support.js drifts back to CDN React."""
    support_path = os.path.join(root, "console", "support.js")
    html_path = os.path.join(root, "console", "Drone Detection Console.dc.html")
    try:
        with open(support_path, encoding="utf-8") as handle:
            support = handle.read()
        with open(html_path, encoding="utf-8") as handle:
            html = handle.read()
    except OSError as exc:
        raise PackError(f"console boot file unavailable: {exc.filename}") from exc

    pairs = (
        ("REACT_URL", "REACT_SRI"),
        ("REACT_DOM_URL", "REACT_DOM_SRI"),
    )
    for url_name, sri_name in pairs:
        url_match = re.search(
            rf'var {url_name} = "([^"]+)";', support)
        sri_match = re.search(
            rf'var {sri_name} = "sha384-([^"]+)";', support)
        if url_match is None or sri_match is None:
            raise PackError(f"console support is missing {url_name}/{sri_name}")
        url = url_match.group(1)
        if not url.startswith("/assets/vendor/"):
            raise PackError(f"console boot dependency is not local: {url}")
        asset = os.path.join(
            root, "console", "assets", *url.removeprefix("/assets/").split("/"))
        try:
            with open(asset, "rb") as handle:
                digest = base64.b64encode(
                    hashlib.sha384(handle.read()).digest()).decode()
        except OSError as exc:
            raise PackError(f"console boot asset unavailable: {asset}") from exc
        if digest != sri_match.group(1):
            raise PackError(f"console boot asset integrity mismatch: {asset}")

    # Babel is still a lazy helper in the generated runtime. This console does
    # not use x-import, so it is not fetched during boot. Fail if that changes.
    if "<x-import" in html:
        raise PackError("offline console cannot use network-backed x-import")


def _bank_manifest_rows(root, manifest_rel=DEFAULT_BANK_MANIFEST):
    """Unique, index-ordered rows from the default bank's sidecar."""
    path = os.path.join(root, manifest_rel)
    if not os.path.isfile(path):
        raise PackError(f"required runtime file missing: {manifest_rel}")
    csv.field_size_limit(1 << 25)
    rows = []
    seen = set()
    with open(path, newline="", encoding="utf-8-sig") as handle:
        for raw in csv.DictReader(handle):
            try:
                index = int(raw.get("index", ""))
            except ValueError:
                continue
            if index in seen:
                continue
            seen.add(index)
            try:
                pose = (
                    float(raw.get("yaw_deg") or 0.0),
                    float(raw.get("pitch_deg") or 0.0),
                    float(raw.get("roll_deg") or 0.0),
                )
            except ValueError:
                pose = (0.0, 0.0, 0.0)
            rows.append({
                "index": index,
                "family": raw.get("family", ""),
                "mask_path": raw.get("mask_path", ""),
                "pose": pose,
            })
    rows.sort(key=lambda row: row["index"])
    if not rows:
        raise PackError("default bank manifest has no usable rows")
    return rows


def _manifest_source_path(root, recorded_path):
    """Resolve a build-machine absolute manifest path inside this checkout."""
    if os.path.isfile(recorded_path):
        source = os.path.abspath(recorded_path)
    else:
        normalized = recorded_path.replace("\\", "/")
        if normalized.startswith("data/"):
            relative = normalized
        elif "/data/" in normalized:
            relative = "data/" + normalized.rsplit("/data/", 1)[1]
        else:
            raise PackError(f"bank mask is outside the runtime tree: {recorded_path}")
        source = os.path.abspath(os.path.join(root, *relative.split("/")))
    root_abs = os.path.abspath(root)
    try:
        inside_root = os.path.commonpath((root_abs, source)) == root_abs
    except ValueError:
        inside_root = False
    if not inside_root or not os.path.isfile(source):
        raise PackError(f"required bank console mask missing: {recorded_path}")
    return source


def _is_absolute_recorded_path(value):
    """Whether a manifest value exposes a POSIX, UNC, or drive-root path."""
    normalized = str(value).replace("\\", "/")
    return (
        normalized.startswith("/")
        or normalized.startswith("//")
        or re.match(r"^[A-Za-z]:/", normalized) is not None
    )


def _sanitize_provenance_path(root, value):
    """Keep useful provenance without exposing a build-machine root path."""
    if not value:
        return value
    normalized = str(value).replace("\\", "/")
    if not _is_absolute_recorded_path(normalized):
        return normalized

    root_normalized = os.path.abspath(root).replace("\\", "/").rstrip("/")
    if normalized == root_normalized:
        return "."
    if normalized.startswith(root_normalized + "/"):
        return normalized[len(root_normalized) + 1:]
    # Old manifests can outlive their checkout. Preserve a relocatable runtime
    # path when its data/ suffix is still present, even on a different OS.
    if "/data/" in normalized:
        return "data/" + normalized.rsplit("/data/", 1)[1]
    # External build scratch paths are provenance only. Their basename remains
    # useful alongside the recorded hashes, while the private root is not.
    return normalized.rstrip("/").rsplit("/", 1)[-1]


def _sanitize_alias_paths(root, raw_json):
    if not raw_json:
        return raw_json
    try:
        aliases = json.loads(raw_json)
    except (TypeError, ValueError) as exc:
        raise PackError("bank manifest aliases_json is invalid") from exc

    def sanitize(value, key=""):
        if isinstance(value, dict):
            return {name: sanitize(item, name)
                    for name, item in value.items()}
        if isinstance(value, list):
            return [sanitize(item, key) for item in value]
        if isinstance(value, str) and (
                key.endswith("_path") or key.endswith("_dir")
                or _is_absolute_recorded_path(value)):
            return _sanitize_provenance_path(root, value)
        return value

    return json.dumps(
        sanitize(aliases), sort_keys=True, separators=(",", ":"),
        ensure_ascii=False,
    )


def _sanitized_bank_manifest(root, manifest_rel):
    """A relocatable CSV sidecar with no workstation or scratch paths."""
    source_path = os.path.join(root, manifest_rel)
    if not os.path.isfile(source_path):
        raise PackError(f"required runtime file missing: {manifest_rel}")
    output = io.StringIO(newline="")
    with open(source_path, newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise PackError(f"bank manifest has no header: {manifest_rel}")
        writer = csv.DictWriter(
            output, fieldnames=reader.fieldnames, lineterminator="\n")
        writer.writeheader()
        for raw in reader:
            row = dict(raw)
            for field, value in row.items():
                if field == "aliases_json":
                    row[field] = _sanitize_alias_paths(root, value)
                elif (field.endswith("_path") or field.endswith("_dir")
                      or _is_absolute_recorded_path(value)):
                    row[field] = _sanitize_provenance_path(root, value)

            # This is the path the packaged console actually dereferences.
            # Resolve it while the original checkout is available, preserving
            # the full data/... suffix and the source filename.
            recorded_mask = raw.get("mask_path", "")
            mask_source = _manifest_source_path(root, recorded_mask)
            row["mask_path"] = os.path.relpath(
                mask_source, os.path.abspath(root)).replace("\\", "/")

            for field, value in row.items():
                if field == "aliases_json":
                    continue
                if _is_absolute_recorded_path(value):
                    raise PackError(
                        f"absolute path remains in packaged {manifest_rel}: "
                        f"{field}")
            writer.writerow(row)
    return GeneratedFile(output.getvalue().encode("utf-8"))


def _validate_manifest_bank_coverage(root, manifest_rel, rows):
    """Fail packaging unless the sidecar maps every possible winner index."""
    suffix = ".manifest.csv"
    if not manifest_rel.endswith(suffix):
        raise PackError(f"unexpected bank manifest name: {manifest_rel}")
    bank_rel = manifest_rel[:-len(suffix)] + ".npz"
    bank_path = os.path.join(root, bank_rel)
    if not os.path.isfile(bank_path):
        raise PackError(f"required runtime file missing: {bank_rel}")
    try:
        with np.load(bank_path, allow_pickle=False) as bank:
            key = "poses" if "poses" in bank.files else "M"
            memory_count = int(bank[key].shape[0])
    except (KeyError, OSError, ValueError) as exc:
        raise PackError(f"bank memory count is unavailable: {bank_rel}") from exc

    actual = {int(row["index"]) for row in rows}
    expected = set(range(memory_count))
    if actual != expected:
        missing = len(expected - actual)
        extra = len(actual - expected)
        raise PackError(
            f"{manifest_rel} does not cover bank memories: "
            f"expected {memory_count} indices, missing {missing}, extra {extra}")


def _console_bank_mask_files(root, manifest_rel=DEFAULT_BANK_MANIFEST):
    """Compact, relocatable masks covering every retained bank memory.

    An inference winner can be any manifest row, not just one of the console's
    old browse/pose samples.  Generate one maximum-256px silhouette for every
    unique recorded mask and archive it at the same ``data/...`` path that the
    relocated manifest resolver already understands.  Rows sharing a source
    share one generated asset.  This is both complete and materially smaller
    than copying all full-resolution source masks.
    """
    return list(_console_bank_mask_files_cached(
        os.path.abspath(root), manifest_rel))


@lru_cache(maxsize=4)
def _console_bank_mask_files_cached(root, manifest_rel):
    from hdc_det.bank_registry import silhouette_thumb_png

    rows = _bank_manifest_rows(root, manifest_rel)
    _validate_manifest_bank_coverage(root, manifest_rel, rows)
    files = {}
    for row in rows:
        source = _manifest_source_path(root, row["mask_path"])
        relative = os.path.relpath(source, root)
        archive = os.path.join(PREFIX, relative)
        if archive in files:
            continue
        png = silhouette_thumb_png(source)
        if png is None:
            raise PackError(
                f"required bank console mask is unusable: {row['mask_path']}")
        files[archive] = GeneratedFile(png)
    return tuple((payload, archive)
                 for archive, payload in sorted(files.items()))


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


def _append_static_files(root, files, static_files, static_dirs=()):
    """Append checked individual files and directory trees to ``files``."""
    for source_rel, archive_rel in static_files:
        path = os.path.join(root, source_rel)
        if not os.path.exists(path):
            raise PackError(f"required runtime file missing: {source_rel}")
        files.append((path, os.path.join(PREFIX, archive_rel)))
    for source_rel, archive_rel in static_dirs:
        top = os.path.join(root, source_rel)
        if not os.path.isdir(top):
            raise PackError(f"required runtime directory missing: {source_rel}")
        for dirpath, dirnames, filenames in os.walk(top):
            dirnames[:] = [n for n in dirnames if not _is_junk(n)]
            for filename in sorted(filenames):
                if _is_junk(filename):
                    continue
                path = os.path.join(dirpath, filename)
                rel = os.path.relpath(path, top)
                archive = os.path.join(PREFIX, archive_rel, rel)
                files.append((path, archive))


def collect_code_files(root):
    """Code/UI/launcher pairs with no bank or bank-derived data."""
    _validate_console_boot_assets(root)
    files = []
    for mod in sorted(module_closure(root)):
        rel = os.path.join(PKG_REL, mod + ".py")
        files.append((os.path.join(root, rel), f"{PREFIX}/{rel}"))
    for name in PKG_ALWAYS:
        rel = os.path.join(PKG_REL, name)
        files.append((os.path.join(root, rel), f"{PREFIX}/{rel}"))
    _append_static_files(
        root, files, CODE_STATIC_FILES, CODE_STATIC_DIRS
    )
    files.extend(_vendored_sam2_files())
    _validate_runtime_file_set(files)
    return files


def collect_bank_files(root):
    """Bank/rule/manifest/thumbnail pairs with no executable code."""
    files = []
    _append_static_files(root, files, BANK_STATIC_FILES)
    for manifest in BANK_MANIFESTS:
        files.append((
            _sanitized_bank_manifest(root, manifest),
            os.path.join(PREFIX, manifest),
        ))
    # A source silhouette can be referenced by both shipped banks.  Emit each
    # archive member once and fail closed if two manifests somehow generate
    # different bytes for the same relocated path.
    generated_masks = {}
    for manifest in BANK_MANIFESTS:
        for payload, archive in _console_bank_mask_files(root, manifest):
            previous = generated_masks.get(archive)
            if previous is not None and previous != payload:
                raise PackError(f"conflicting generated bank mask: {archive}")
            generated_masks[archive] = payload
    collisions = {archive for _, archive in files} & set(generated_masks)
    if collisions:
        raise PackError(
            f"generated bank mask collides with runtime file: "
            f"{sorted(collisions)[0]}")
    files.extend((payload, archive)
                 for archive, payload in sorted(generated_masks.items()))
    _validate_runtime_file_set(files)
    return files


def collect_files(root):
    """Complete runtime pairs; union of the split code and bank profiles."""
    files = collect_code_files(root) + collect_bank_files(root)
    _validate_runtime_file_set(files)
    return files


def _sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _materialize_release(files, profile):
    """Snapshot inputs and generate deterministic per-member release data."""
    if re.fullmatch(r"[a-z0-9][a-z0-9_-]*", profile) is None:
        raise PackError(f"unsafe runtime profile name: {profile}")
    materialized = []
    records = []
    for source, raw_archive in sorted(files, key=lambda item: item[1]):
        archive = raw_archive.replace("\\", "/")
        if isinstance(source, GeneratedFile):
            payload = source.content
        else:
            try:
                with open(source, "rb") as handle:
                    payload = handle.read()
            except OSError as exc:
                raise PackError(f"runtime source unavailable: {source}") from exc
        materialized.append((GeneratedFile(payload), archive))
        records.append({
            "path": archive,
            "bytes": len(payload),
            "sha256": hashlib.sha256(payload).hexdigest(),
        })
    payload_bytes = _validate_runtime_file_set(materialized)
    record_bytes = json.dumps(
        records, sort_keys=True, separators=(",", ":"),
    ).encode("utf-8")
    contents_sha256 = hashlib.sha256(record_bytes).hexdigest()
    # Split archives are independently publishable, so a shared release ID
    # would need launcher/release-protocol coupling outside this packer's scope.
    # The complete payload digest is the stable identity for each artifact.
    release = {
        "schema_version": RELEASE_MANIFEST_SCHEMA,
        "profile": profile,
        "archive_root": PREFIX,
        "payload_member_count": len(records),
        "payload_uncompressed_bytes": payload_bytes,
        "payload_contents_sha256": contents_sha256,
        "payload_members": records,
    }
    release_payload = (
        json.dumps(release, sort_keys=True, separators=(",", ":")) + "\n"
    ).encode("utf-8")
    release_archive = (
        f"{PREFIX}/RELEASES/{profile}-{contents_sha256[:16]}.json"
    )
    if release_archive in {archive for _, archive in materialized}:
        raise PackError(f"release manifest collides with payload: {release_archive}")
    if payload_bytes + len(release_payload) > MAX_RUNTIME_UNCOMPRESSED_BYTES:
        raise PackError(
            "runtime payload plus release manifest exceeds "
            f"{MAX_RUNTIME_UNCOMPRESSED_BYTES // (1024 * 1024)} MiB cap"
        )
    return (
        materialized,
        GeneratedFile(release_payload),
        release_archive,
        contents_sha256,
    )


def _write_zip_member(archive, name, payload):
    """Write one reproducible member (no source mtime or host permissions)."""
    info = zipfile.ZipInfo(name, date_time=_ZIP_TIMESTAMP)
    info.compress_type = zipfile.ZIP_DEFLATED
    info.create_system = 3
    info.external_attr = 0o100644 << 16
    archive.writestr(
        info, payload, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)


def _atomic_write_bytes(path, payload):
    directory = os.path.dirname(path)
    descriptor, temporary = tempfile.mkstemp(
        dir=directory, prefix=f".{os.path.basename(path)}.", suffix=".tmp")
    try:
        with os.fdopen(descriptor, "wb") as handle:
            descriptor = -1
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        temporary = ""
    finally:
        if descriptor >= 0:
            os.close(descriptor)
        if temporary:
            try:
                os.unlink(temporary)
            except FileNotFoundError:
                pass


def build_zip(files, out_path, *, max_archive_bytes=MAX_RUNTIME_ARCHIVE_BYTES,
              profile="custom", overwrite=False):
    """Build, validate, and atomically publish a reproducible runtime ZIP.

    An identical same-name artifact is reused. A different artifact is never
    replaced unless ``overwrite=True`` is explicit. All validation happens on
    a temporary file in the destination directory before atomic replacement.
    """
    files = list(files)
    _validate_runtime_file_set(files)
    materialized, release, release_name, contents_sha256 = (
        _materialize_release(files, profile)
    )
    output = os.path.abspath(os.fspath(out_path))
    directory = os.path.dirname(output)
    if not os.path.isdir(directory):
        raise PackError(f"runtime output directory is unavailable: {directory}")

    descriptor, temporary = tempfile.mkstemp(
        dir=directory,
        prefix=f".{os.path.basename(output)}.",
        suffix=".tmp",
    )
    os.close(descriptor)
    reused = False
    try:
        with zipfile.ZipFile(
                temporary, "w", compression=zipfile.ZIP_DEFLATED,
                compresslevel=9) as archive:
            for source, name in materialized:
                _write_zip_member(archive, name, source.content)
            _write_zip_member(archive, release_name, release.content)

        archive_size = os.path.getsize(temporary)
        if archive_size > max_archive_bytes:
            raise PackError(
                "runtime archive exceeds "
                f"{max_archive_bytes // (1024 * 1024)} MiB cap: "
                f"{archive_size} bytes"
            )
        expected_names = [name for _, name in materialized] + [release_name]
        try:
            with zipfile.ZipFile(temporary, "r") as archive:
                names = archive.namelist()
                if names != expected_names:
                    raise PackError("runtime archive member list changed on write")
                broken = archive.testzip()
        except zipfile.BadZipFile as exc:
            raise PackError("runtime archive failed ZIP validation") from exc
        if broken is not None:
            raise PackError(f"runtime archive has a corrupt member: {broken}")

        archive_sha256 = _sha256_file(temporary)
        if os.path.exists(output):
            existing_sha256 = _sha256_file(output)
            if existing_sha256 == archive_sha256:
                os.unlink(temporary)
                temporary = ""
                reused = True
            elif not overwrite:
                raise PackError(
                    "refusing to overwrite a different same-name runtime "
                    f"archive: {output} (pass --overwrite to replace it)"
                )
        if not reused:
            os.replace(temporary, output)
            temporary = ""

        checksum_path = output + ".sha256"
        checksum_line = (
            f"{archive_sha256}  {os.path.basename(output)}\n"
        ).encode("ascii")
        _atomic_write_bytes(checksum_path, checksum_line)
        return ArchiveResult(
            path=output,
            checksum_path=checksum_path,
            size=archive_size,
            sha256=archive_sha256,
            contents_sha256=contents_sha256,
            release_manifest=release_name,
            reused=reused,
        )
    finally:
        if temporary:
            try:
                os.unlink(temporary)
            except FileNotFoundError:
                pass


def main():
    parser = argparse.ArgumentParser(
        description="Build split HDC-Det Windows runtime archives."
    )
    parser.add_argument(
        "--profile",
        choices=("code", "banks", "full"),
        default="code",
        help="archive contents (default: code only)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="atomically replace a different same-day archive",
    )
    args = parser.parse_args()
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    collectors = {
        "code": collect_code_files,
        "banks": collect_bank_files,
        "full": collect_files,
    }
    files = collectors[args.profile](root)
    out = os.path.join(
        root,
        f"{PREFIX}_{args.profile}_{datetime.date.today().isoformat()}.zip",
    )
    archive_cap = (
        MAX_CODE_ARCHIVE_BYTES
        if args.profile == "code"
        else MAX_RUNTIME_ARCHIVE_BYTES
    )
    result = build_zip(
        files,
        out,
        max_archive_bytes=archive_cap,
        profile=args.profile,
        overwrite=args.overwrite,
    )
    size_mb = result.size / 1e6
    payload_mb = _validate_runtime_file_set(files) / 1e6
    py_count = sum(1 for _, a in files if a.endswith(".py"))
    print(f"{out}")
    print(
        f"  profile={args.profile}: {len(files)} files "
        f"({py_count} python modules), "
        f"{payload_mb:.0f} MB payload -> {size_mb:.0f} MB zip"
    )
    print(f"  sha256={result.sha256}")
    print(f"  checksum={result.checksum_path}")
    print(f"  release_manifest={result.release_manifest}")
    if result.reused:
        print("  identical archive already existed; reused")
    if args.profile == "code":
        print("  HDC banks/memory assets: 0 (install the banks archive separately)")
    elif args.profile == "banks":
        print("  executable code/model weights: 0")
    print("  model weights/checkpoints: 0")


if __name__ == "__main__":
    main()
