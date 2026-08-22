"""Geometry signatures for detecting copied or re-exported mesh lineages.

The signatures deliberately ignore translation, rotation, uniform scale, vertex
index order, face order, and duplicated vertex records.  They are not a proof
that two independently authored meshes are different; they are a strong reason
to treat matching meshes as the same lineage.

This module has no Blender dependency so its invariants can be unit tested.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import stat
from typing import Iterable, Sequence
from urllib.parse import unquote, urlsplit
import zipfile


Point = tuple[float, float, float]
Triangle = tuple[int, int, int]


@dataclass(frozen=True)
class GeometrySignatures:
    unique_vertex_count: int
    triangle_count: int
    rms_radius: float
    radial_coarse_sha256: str
    radial_fine_sha256: str
    triangle_edges_coarse_sha256: str
    triangle_edges_fine_sha256: str

    def as_dict(self) -> dict[str, int | float | str]:
        return {
            "unique_vertex_count": self.unique_vertex_count,
            "triangle_count": self.triangle_count,
            "rms_radius": self.rms_radius,
            "radial_coarse_sha256": self.radial_coarse_sha256,
            "radial_fine_sha256": self.radial_fine_sha256,
            "triangle_edges_coarse_sha256": (
                self.triangle_edges_coarse_sha256
            ),
            "triangle_edges_fine_sha256": self.triangle_edges_fine_sha256,
        }


def _point(value: Sequence[float]) -> Point:
    if len(value) != 3:
        raise ValueError("mesh points must have exactly three coordinates")
    result = (float(value[0]), float(value[1]), float(value[2]))
    if not all(math.isfinite(coordinate) for coordinate in result):
        raise ValueError("mesh points must contain only finite coordinates")
    return result


def _distance(a: Point, b: Point) -> float:
    return math.sqrt(
        (a[0] - b[0]) ** 2
        + (a[1] - b[1]) ** 2
        + (a[2] - b[2]) ** 2
    )


def deduplicate_points(
    vertices: Iterable[Sequence[float]],
) -> tuple[list[Point], list[int]]:
    """Return exactly unique points and an old-index to new-index map.

    Mesh formats such as STL repeat the same coordinate for every triangle.
    Deduplicating before computing the centroid prevents serialization details
    from changing the lineage signature.  Deliberately avoiding approximate
    clustering prevents a translation or rotation from moving near-coincident
    points across an arbitrary spatial-hash boundary.
    """

    points = [_point(value) for value in vertices]
    if not points:
        raise ValueError("mesh contains no vertices")

    unique: list[Point] = []
    remap: list[int] = []
    by_point: dict[Point, int] = {}
    for point in points:
        index = by_point.get(point)
        if index is None:
            index = len(unique)
            by_point[point] = index
            unique.append(point)
        remap.append(index)
    return unique, remap


def _hash_rows(label: str, rows: Iterable[tuple[int, ...]]) -> str:
    digest = hashlib.sha256()
    digest.update((label + "\n").encode("ascii"))
    for row in sorted(rows):
        digest.update(",".join(str(value) for value in row).encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def _quantize(value: float, resolution: int) -> int:
    return int(round(value * resolution))


def geometry_signatures(
    vertices: Iterable[Sequence[float]],
    triangles: Iterable[Sequence[int]],
) -> tuple[GeometrySignatures, list[Point], list[Triangle]]:
    """Compute complementary transform-invariant mesh fingerprints.

    The radial signature survives face reordering and many re-triangulations.
    The triangle-edge signature is stronger and survives ordinary re-export,
    but changes if the surface is triangulated differently.  Coarse and fine
    variants distinguish harmless serialization noise from exact agreement.
    """

    raw_vertices = [_point(value) for value in vertices]
    original_triangles: list[Triangle] = []
    for value in triangles:
        if len(value) != 3:
            raise ValueError("faces must be triangulated before fingerprinting")
        original = tuple(int(index) for index in value)
        if any(index < 0 or index >= len(raw_vertices) for index in original):
            raise ValueError("triangle references an out-of-range vertex")
        original_triangles.append(original)
    if not original_triangles:
        raise ValueError("mesh contains no triangles")

    # Loose vertices do not affect the rendered surface and must not perturb a
    # surface-lineage signature.  Retain only records referenced by triangles.
    referenced = sorted({index for face in original_triangles for index in face})
    old_to_referenced = {old: new for new, old in enumerate(referenced)}
    referenced_vertices = [raw_vertices[index] for index in referenced]
    unique, referenced_to_unique = deduplicate_points(referenced_vertices)
    remapped_triangles = [tuple(
        referenced_to_unique[old_to_referenced[index]] for index in face
    ) for face in original_triangles]

    centroid = tuple(
        sum(point[axis] for point in unique) / len(unique)
        for axis in range(3)
    )
    radii = [_distance(point, centroid) for point in unique]
    rms_radius = math.sqrt(sum(radius * radius for radius in radii) / len(radii))
    if not math.isfinite(rms_radius) or rms_radius <= 0:
        raise ValueError("mesh has zero or invalid RMS radius")

    radial_rows: dict[int, list[tuple[int]]] = {10_000: [], 1_000_000: []}
    edge_rows: dict[int, list[tuple[int, int, int]]] = {
        10_000: [],
        1_000_000: [],
    }
    for resolution in radial_rows:
        radial_rows[resolution] = [
            (_quantize(radius / rms_radius, resolution),)
            for radius in radii
        ]

    for triangle in remapped_triangles:
        a, b, c = (unique[index] for index in triangle)
        normalized_edges = sorted((
            _distance(a, b) / rms_radius,
            _distance(b, c) / rms_radius,
            _distance(c, a) / rms_radius,
        ))
        for resolution in edge_rows:
            edge_rows[resolution].append(tuple(
                _quantize(edge, resolution) for edge in normalized_edges
            ))

    signatures = GeometrySignatures(
        unique_vertex_count=len(unique),
        triangle_count=len(remapped_triangles),
        rms_radius=rms_radius,
        radial_coarse_sha256=_hash_rows(
            "radial-rms-q1e4-v1", radial_rows[10_000]
        ),
        radial_fine_sha256=_hash_rows(
            "radial-rms-q1e6-v1", radial_rows[1_000_000]
        ),
        triangle_edges_coarse_sha256=_hash_rows(
            "triangle-edges-rms-q1e4-v1", edge_rows[10_000]
        ),
        triangle_edges_fine_sha256=_hash_rows(
            "triangle-edges-rms-q1e6-v1", edge_rows[1_000_000]
        ),
    )
    return signatures, unique, remapped_triangles


def compare_signature_dicts(
    left: dict[str, object],
    right: dict[str, object],
) -> dict[str, object]:
    """Classify whether two audit signature dictionaries share a lineage."""

    fields = (
        "radial_coarse_sha256",
        "radial_fine_sha256",
        "triangle_edges_coarse_sha256",
        "triangle_edges_fine_sha256",
    )
    for label, value in (("left", left), ("right", right)):
        for count_field in ("unique_vertex_count", "triangle_count"):
            count = value.get(count_field)
            if not isinstance(count, int) or isinstance(count, bool) or count <= 0:
                raise ValueError(
                    f"{label} signature has invalid {count_field}"
                )
        for hash_field in fields:
            digest = value.get(hash_field)
            if (
                not isinstance(digest, str)
                or len(digest) != 64
                or any(character not in "0123456789abcdef" for character in digest)
            ):
                raise ValueError(
                    f"{label} signature has invalid {hash_field}"
                )

    matches = {
        field: bool(left.get(field)) and left.get(field) == right.get(field)
        for field in fields
    }
    counts_match = (
        left.get("unique_vertex_count") == right.get("unique_vertex_count")
        and left.get("triangle_count") == right.get("triangle_count")
    )
    fine_geometry_match = (
        matches["radial_fine_sha256"]
        and matches["triangle_edges_fine_sha256"]
        and counts_match
    )
    coarse_geometry_match = (
        matches["radial_coarse_sha256"]
        and matches["triangle_edges_coarse_sha256"]
        and counts_match
    )
    if fine_geometry_match:
        classification = "strong_same_geometry_lineage_signal"
        reason = (
            "fine radial and triangle-edge fingerprints plus topology "
            "counts match"
        )
    elif coarse_geometry_match:
        classification = "probable_same_geometry_lineage"
        reason = (
            "coarse radial and triangle-edge fingerprints plus topology "
            "counts match"
        )
    elif matches["radial_fine_sha256"] and counts_match:
        classification = "probable_same_vertex_lineage"
        reason = "fine radial fingerprint and topology counts match"
    elif matches["radial_coarse_sha256"] and counts_match:
        classification = "possible_same_vertex_lineage"
        reason = "coarse radial fingerprint and topology counts match"
    elif (
        matches["triangle_edges_fine_sha256"]
        or matches["triangle_edges_coarse_sha256"]
    ):
        classification = "ambiguous_triangle_metric_collision"
        reason = (
            "triangle-edge multiset matches without matching radial evidence"
        )
    else:
        classification = "no_lineage_collision_detected"
        reason = "transform-invariant fingerprints differ"
    return {
        "classification": classification,
        "reason": reason,
        "counts_match": counts_match,
        "fingerprint_matches": matches,
        "independence_proven": False,
    }


def bind_model_to_zip_archive(
    archive_path: str | Path,
    model_path: str | Path,
) -> dict[str, object]:
    """Verify that exact model bytes occur in a structurally safe ZIP.

    This checks archive-to-model membership only.  It cannot prove that the ZIP
    was downloaded from the publisher, so callers must report origin as a
    separate manual provenance decision.
    """

    archive = Path(archive_path)
    model = Path(model_path)
    if not zipfile.is_zipfile(archive):
        raise ValueError(f"supplied archive is not a ZIP file: {archive}")
    model_size = model.stat().st_size
    model_digest = _sha256_path(model)
    matches: list[str] = []
    with zipfile.ZipFile(archive) as handle:
        members = _safe_zip_members(handle)
        file_count = 0
        for member in members:
            if member.is_dir():
                continue
            file_count += 1
            if member.file_size != model_size:
                continue
            if _sha256_zip_member(handle, member) == model_digest:
                matches.append(member.filename)
    if not matches:
        raise ValueError(
            "exact model bytes are not a member of the supplied archive"
        )
    return {
        "format": "zip",
        "member_count": len(members),
        "file_member_count": file_count,
        "exact_model_member_paths": sorted(matches),
        "model_member_of_supplied_archive": True,
        "publisher_archive_origin_verified": False,
    }


def _sha256_path(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _sha256_zip_member(
    handle: zipfile.ZipFile,
    member: zipfile.ZipInfo,
) -> str:
    digest = hashlib.sha256()
    with handle.open(member) as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _safe_zip_members(handle: zipfile.ZipFile) -> list[zipfile.ZipInfo]:
    members = handle.infolist()
    if len(members) > 10_000:
        raise ValueError("archive contains more than 10,000 members")
    total_uncompressed = sum(member.file_size for member in members)
    if total_uncompressed > 8 * 1024**3:
        raise ValueError("archive declares more than 8 GiB uncompressed")
    names = [member.filename for member in members]
    if len(names) != len(set(names)):
        raise ValueError("archive contains duplicate member names")
    for member in members:
        path = PurePosixPath(member.filename)
        if path.is_absolute() or ".." in path.parts:
            raise ValueError(
                f"archive contains an unsafe member path: {member.filename}"
            )
        mode = member.external_attr >> 16
        if stat.S_ISLNK(mode):
            raise ValueError(
                f"archive contains a symbolic link: {member.filename}"
            )
        if member.flag_bits & 0x1:
            raise ValueError(
                f"archive contains an encrypted member: {member.filename}"
            )
    return members


def _strict_json_object(path: Path) -> dict:
    def reject_duplicates(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate JSON key {key!r} in {path}")
            result[key] = value
        return result

    value = json.loads(path.read_text(), object_pairs_hook=reject_duplicates)
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object in {path}")
    return value


def _external_gltf_uri(value: object) -> PurePosixPath | None:
    if not isinstance(value, str) or not value:
        raise ValueError("glTF external URI must be a non-empty string")
    if value.startswith("data:"):
        return None
    parsed = urlsplit(value)
    if parsed.scheme or parsed.netloc or parsed.query or parsed.fragment:
        raise ValueError(f"remote or qualified glTF URI is refused: {value}")
    decoded = unquote(parsed.path)
    path = PurePosixPath(decoded)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"unsafe glTF dependency URI: {value}")
    return path


def bind_gltf_dependencies_to_zip(
    archive_path: str | Path,
    asset_root: str | Path,
    model_path: str | Path,
) -> list[dict[str, object]]:
    """Bind every external glTF buffer/image to exact safe archive bytes."""

    archive = Path(archive_path).resolve()
    root = Path(asset_root).resolve()
    model = Path(model_path).resolve()
    try:
        model_relative = model.relative_to(root)
    except ValueError as exc:
        raise ValueError("glTF model is outside --asset-root") from exc
    model_member_name = PurePosixPath(model_relative.as_posix())
    document = _strict_json_object(model)
    uri_paths: set[PurePosixPath] = set()
    for collection_name in ("buffers", "images"):
        collection = document.get(collection_name, [])
        if not isinstance(collection, list):
            raise ValueError(f"glTF {collection_name} must be a list")
        for row in collection:
            if not isinstance(row, dict):
                raise ValueError(f"glTF {collection_name} entries must be objects")
            if "uri" not in row:
                continue
            uri = _external_gltf_uri(row["uri"])
            if uri is not None:
                uri_paths.add(uri)

    bindings: list[dict[str, object]] = []
    with zipfile.ZipFile(archive) as handle:
        members = _safe_zip_members(handle)
        by_name = {member.filename: member for member in members}
        model_member = by_name.get(model_member_name.as_posix())
        if model_member is None or model_member.is_dir():
            raise ValueError(
                "glTF model path does not match a file member in the archive"
            )
        if _sha256_zip_member(handle, model_member) != _sha256_path(model):
            raise ValueError("local glTF JSON differs from its archive member")
        base = model_member_name.parent
        for relative_uri in sorted(uri_paths, key=lambda value: value.as_posix()):
            member_path = base / relative_uri
            if ".." in member_path.parts:
                raise ValueError(f"unsafe glTF dependency path: {relative_uri}")
            member_name = member_path.as_posix()
            member = by_name.get(member_name)
            if member is None or member.is_dir():
                raise ValueError(
                    f"glTF dependency is not a file member of archive: {member_name}"
                )
            local_path = (root / Path(*member_path.parts)).resolve()
            try:
                local_path.relative_to(root)
            except ValueError as exc:
                raise ValueError("glTF dependency escapes --asset-root") from exc
            if not local_path.is_file():
                raise ValueError(f"local glTF dependency is missing: {local_path}")
            local_digest = _sha256_path(local_path)
            if _sha256_zip_member(handle, member) != local_digest:
                raise ValueError(
                    f"local glTF dependency differs from archive: {member_name}"
                )
            bindings.append({
                "uri": relative_uri.as_posix(),
                "archive_member": member_name,
                "local_path": str(local_path),
                "sha256": local_digest,
                "size_bytes": local_path.stat().st_size,
            })
    return bindings
