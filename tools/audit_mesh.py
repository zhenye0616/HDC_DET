"""Headless Blender audit for untrusted positive-memory geometry.

Usage:
  blender --background --python tools/audit_mesh.py -- \
      --model extracted/scene.gltf --archive download.zip --out audit.json \
      --asset-root extracted \
      --asset-id sketchfab_example --source-url https://example.invalid/model \
      --api-metadata api_model.json --expected-uid 012345... \
      --declared-license CC-BY-4.0 \
      --expected-license-url https://creativecommons.org/licenses/by/4.0/ \
      [--compare-audit accepted_mesh.json]

The result is an evidence report, not an automatic approval.  In particular,
"no lineage collision detected" does not prove independent authorship.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from urllib.parse import urlsplit, urlunsplit

import bpy
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hdc_det.mesh_lineage import (  # noqa: E402
    bind_gltf_dependencies_to_zip,
    bind_model_to_zip_archive,
    compare_signature_dicts,
    geometry_signatures,
)
from hdc_det.output_safety import assert_safe_output_path  # noqa: E402


SCHEMA_VERSION = 2
REFERENCE_SPAN_M = 2.50
REFERENCE_LENGTH_M = 3.35
LINEAGE_SIGNAL_CLASSES = frozenset({
    "exact_model_file_match",
    "strong_same_geometry_lineage_signal",
    "probable_same_geometry_lineage",
    "probable_same_vertex_lineage",
    "possible_same_vertex_lineage",
})


def parse_args() -> argparse.Namespace:
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--archive")
    parser.add_argument("--asset-root")
    parser.add_argument("--out", required=True)
    parser.add_argument("--asset-id", required=True)
    parser.add_argument("--source-url", required=True)
    parser.add_argument("--api-metadata", required=True)
    parser.add_argument("--expected-uid", required=True)
    parser.add_argument("--declared-license", required=True)
    parser.add_argument("--expected-license-url", required=True)
    parser.add_argument(
        "--metadata-role",
        choices=("publisher_record", "lineage_reference"),
        default="publisher_record",
    )
    parser.add_argument("--compare-audit", action="append", default=[])
    parser.add_argument(
        "--max-model-bytes", type=int, default=1024 * 1024 * 1024
    )
    parser.add_argument("--max-objects", type=int, default=1_000)
    parser.add_argument("--max-vertices", type=int, default=2_000_000)
    parser.add_argument("--max-triangles", type=int, default=4_000_000)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="replace an existing audit report (protected paths stay refused)",
    )
    parser.add_argument("--reference-span-m", type=float, default=REFERENCE_SPAN_M)
    parser.add_argument(
        "--reference-length-m", type=float, default=REFERENCE_LENGTH_M
    )
    parser.add_argument(
        "--ratio-relative-tolerance", type=float, default=0.08
    )
    args = parser.parse_args(argv)
    validate_args(args, parser)
    return args


def validate_args(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    for label in ("model", "api_metadata"):
        if not Path(getattr(args, label)).is_file():
            parser.error(f"--{label.replace('_', '-')} does not exist")
    if args.archive and not Path(args.archive).is_file():
        parser.error("--archive does not exist")
    if args.asset_root and not Path(args.asset_root).is_dir():
        parser.error("--asset-root does not exist or is not a directory")
    if Path(args.model).suffix.lower() == ".gltf":
        if not args.archive or not args.asset_root:
            parser.error(".gltf requires both --archive and --asset-root")
    if not args.asset_id.strip() or not args.source_url.strip():
        parser.error("asset and source identities must be non-empty")
    if not args.expected_uid.strip() or not args.declared_license.strip():
        parser.error("UID and license identities must be non-empty")
    if not args.expected_license_url.strip():
        parser.error("expected license URL must be non-empty")
    for path in args.compare_audit:
        if not Path(path).is_file():
            parser.error(f"comparison audit does not exist: {path}")
    numeric = (
        args.reference_span_m,
        args.reference_length_m,
        args.ratio_relative_tolerance,
    )
    if not all(math.isfinite(value) and value > 0 for value in numeric):
        parser.error("reference dimensions and tolerance must be positive")
    limits = (
        args.max_model_bytes,
        args.max_objects,
        args.max_vertices,
        args.max_triangles,
    )
    if not all(isinstance(value, int) and value > 0 for value in limits):
        parser.error("resource limits must be positive integers")
    if Path(args.model).stat().st_size > args.max_model_bytes:
        parser.error("model exceeds --max-model-bytes")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def strict_load_json(path: Path) -> dict:
    def reject_duplicate_keys(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate JSON key {key!r} in {path}")
            result[key] = value
        return result

    value = json.loads(path.read_text(), object_pairs_hook=reject_duplicate_keys)
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object in {path}")
    return value


def normalized_url(value: str) -> str:
    parsed = urlsplit(value.strip())
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"invalid HTTP(S) URL: {value!r}")
    path = parsed.path.rstrip("/") + "/"
    return urlunsplit(("https", parsed.netloc.lower(), path, "", ""))


def license_id_from_url(value: str) -> str | None:
    parsed = urlsplit(normalized_url(value))
    parts = [part for part in parsed.path.split("/") if part]
    if parsed.netloc == "creativecommons.org" and len(parts) == 3:
        if parts[0] == "licenses":
            return f"CC-{parts[1].upper()}-{parts[2]}"
        if parts[0] == "publicdomain" and parts[1] == "zero":
            return f"CC0-{parts[2]}"
    return None


def source_url_contains_uid(value: str, uid: str) -> bool:
    parsed = urlsplit(value.strip())
    host = parsed.netloc.lower().split(":", 1)[0]
    return (
        host in {"sketchfab.com", "www.sketchfab.com"}
        and uid.lower() in parsed.path.lower().split("/")[-1]
    )


def clear_scene() -> None:
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete()
    for block in (bpy.data.meshes, bpy.data.materials, bpy.data.images):
        for item in list(block):
            if item.users == 0:
                block.remove(item)


def import_model(path: Path) -> list[bpy.types.Object]:
    extension = path.suffix.lower()
    if extension in (".glb", ".gltf"):
        bpy.ops.import_scene.gltf(filepath=str(path))
    elif extension == ".obj":
        bpy.ops.wm.obj_import(filepath=str(path))
    elif extension == ".fbx":
        bpy.ops.import_scene.fbx(filepath=str(path))
    elif extension == ".stl":
        bpy.ops.wm.stl_import(filepath=str(path))
    elif extension == ".ply":
        bpy.ops.wm.ply_import(filepath=str(path))
    else:
        raise ValueError(f"unsupported model format: {extension}")
    meshes = [obj for obj in bpy.context.scene.objects if obj.type == "MESH"]
    if not meshes:
        raise RuntimeError("model import produced no mesh objects")
    return meshes


def evaluated_triangle_soup(
    meshes: list[bpy.types.Object],
) -> tuple[list[tuple[float, float, float]], list[tuple[int, int, int]], dict]:
    depsgraph = bpy.context.evaluated_depsgraph_get()
    vertices: list[tuple[float, float, float]] = []
    triangles: list[tuple[int, int, int]] = []
    object_rows: list[dict] = []
    polygon_count = 0
    for obj in sorted(meshes, key=lambda value: value.name):
        evaluated = obj.evaluated_get(depsgraph)
        mesh = evaluated.to_mesh()
        try:
            mesh.calc_loop_triangles()
            offset = len(vertices)
            world = evaluated.matrix_world
            vertices.extend(tuple(world @ vertex.co) for vertex in mesh.vertices)
            triangles.extend(
                tuple(offset + index for index in triangle.vertices)
                for triangle in mesh.loop_triangles
            )
            polygon_count += len(mesh.polygons)
            object_rows.append({
                "name": obj.name,
                "vertices": len(mesh.vertices),
                "polygons": len(mesh.polygons),
                "triangles": len(mesh.loop_triangles),
            })
        finally:
            evaluated.to_mesh_clear()
    return vertices, triangles, {
        "mesh_object_count": len(meshes),
        "input_vertex_records": len(vertices),
        "polygon_count": polygon_count,
        "triangulated_face_count": len(triangles),
        "objects": object_rows,
    }


def principal_extents(
    points: list[tuple[float, float, float]],
    triangles: list[tuple[int, int, int]],
) -> dict:
    matrix = np.asarray(points, dtype=np.float64)
    total_area = 0.0
    first_moment = np.zeros(3, dtype=np.float64)
    second_moment = np.zeros((3, 3), dtype=np.float64)
    for triangle in triangles:
        vertices = matrix[np.asarray(triangle)]
        area = 0.5 * float(np.linalg.norm(np.cross(
            vertices[1] - vertices[0], vertices[2] - vertices[0]
        )))
        if not math.isfinite(area) or area <= 0:
            continue
        summed = vertices.sum(axis=0)
        vertex_outer_sum = sum(np.outer(vertex, vertex) for vertex in vertices)
        triangle_second = (vertex_outer_sum + np.outer(summed, summed)) / 12.0
        total_area += area
        first_moment += area * summed / 3.0
        second_moment += area * triangle_second
    if not math.isfinite(total_area) or total_area <= 0:
        raise RuntimeError("mesh has no non-degenerate surface area")
    centroid = first_moment / total_area
    covariance = second_moment / total_area - np.outer(centroid, centroid)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    order = np.argsort(eigenvalues)[::-1]
    projected = (matrix - centroid) @ eigenvectors[:, order]
    extents = np.ptp(projected, axis=0)
    extents = np.sort(extents)[::-1]
    largest, middle, smallest = (float(value) for value in extents)
    if not math.isfinite(largest) or largest <= 0:
        raise RuntimeError("principal-axis bounds are invalid")
    return {
        "principal_extents_model_units_desc": [largest, middle, smallest],
        "middle_to_largest_ratio": middle / largest,
        "smallest_to_largest_ratio": smallest / largest,
        "method": "surface_area_weighted_PCA_then_vertex_bounds_v2",
        "orientation_is_not_physical_axis_label": True,
    }


def topology_stats(
    unique_count: int,
    triangles: list[tuple[int, int, int]],
) -> dict:
    parents = list(range(unique_count))

    def find(value: int) -> int:
        while parents[value] != value:
            parents[value] = parents[parents[value]]
            value = parents[value]
        return value

    def union(left: int, right: int) -> None:
        left_root, right_root = find(left), find(right)
        if left_root != right_root:
            parents[right_root] = left_root

    edge_use: Counter[tuple[int, int]] = Counter()
    degenerate = 0
    for triangle in triangles:
        if len(set(triangle)) < 3:
            degenerate += 1
        a, b, c = triangle
        union(a, b)
        union(b, c)
        union(c, a)
        edge_use.update((tuple(sorted(edge)) for edge in ((a, b), (b, c), (c, a))))
    component_sizes = Counter(find(index) for index in range(unique_count))
    return {
        "connected_component_count": len(component_sizes),
        "largest_component_vertex_fraction": (
            max(component_sizes.values()) / unique_count
        ),
        "unique_edge_count": len(edge_use),
        "boundary_edge_count": sum(value == 1 for value in edge_use.values()),
        "nonmanifold_edge_count": sum(value > 2 for value in edge_use.values()),
        "degenerate_triangle_count": degenerate,
        "watertight_triangle_topology": bool(edge_use) and all(
            value == 2 for value in edge_use.values()
        ),
    }


def api_binding(
    metadata_path: Path,
    expected_uid: str,
    expected_license_url: str,
    declared_license: str,
    source_url: str,
) -> dict:
    metadata = strict_load_json(metadata_path)
    actual_uid = str(metadata.get("uid", ""))
    if actual_uid != expected_uid:
        raise ValueError(
            f"API metadata UID mismatch: expected {expected_uid}, got {actual_uid}"
        )
    license_row = metadata.get("license") or {}
    actual_license_url = str(license_row.get("url", ""))
    actual_normalized = (
        normalized_url(actual_license_url) if actual_license_url else None
    )
    license_matches = actual_normalized == normalized_url(expected_license_url)
    canonical_license_id = license_id_from_url(actual_license_url) if actual_license_url else None
    declared_license_matches = (
        canonical_license_id is not None
        and declared_license.strip().upper() == canonical_license_id
    )
    source_uid_matches = source_url_contains_uid(source_url, actual_uid)
    return {
        "metadata_path": str(metadata_path),
        "metadata_sha256": sha256_file(metadata_path),
        "uid": actual_uid,
        "name": metadata.get("name"),
        "author_username": (metadata.get("user") or {}).get("username"),
        "is_downloadable": metadata.get("isDownloadable"),
        "license_label": license_row.get("label"),
        "license_url": actual_license_url,
        "expected_license_url": expected_license_url,
        "license_url_matches": license_matches,
        "canonical_license_id": canonical_license_id,
        "declared_license_id": declared_license,
        "declared_license_id_matches": declared_license_matches,
        "source_url": source_url,
        "source_url_contains_metadata_uid": source_uid_matches,
        "metadata_viewer_url": metadata.get("viewerUrl"),
        "api_vertex_count": metadata.get("vertexCount"),
        "api_face_count": metadata.get("faceCount"),
    }


def main() -> None:
    args = parse_args()
    model_path = Path(args.model).resolve()
    metadata_path = Path(args.api_metadata).resolve()
    protected_inputs = [model_path, metadata_path]
    if args.archive:
        protected_inputs.append(Path(args.archive).resolve())
    protected_inputs.extend(Path(path).resolve() for path in args.compare_audit)
    out_path = assert_safe_output_path(
        args.out,
        role="mesh audit",
        repository_root=ROOT,
        protected_artifacts=protected_inputs,
    )
    if out_path.exists() and not args.overwrite:
        raise FileExistsError(
            f"refusing to replace existing mesh audit {out_path}; "
            "pass --overwrite explicitly"
        )
    dependency_bindings = []
    external_dependencies_archive_bound = model_path.suffix.lower() != ".gltf"
    if model_path.suffix.lower() == ".gltf":
        dependency_bindings = bind_gltf_dependencies_to_zip(
            Path(args.archive).resolve(),
            Path(args.asset_root).resolve(),
            model_path,
        )
        external_dependencies_archive_bound = True
        assert_safe_output_path(
            out_path,
            role="mesh audit",
            repository_root=ROOT,
            protected_artifacts=[
                *protected_inputs,
                *(row["local_path"] for row in dependency_bindings),
            ],
        )
    clear_scene()
    meshes = import_model(model_path)
    if len(meshes) > args.max_objects:
        raise RuntimeError("imported mesh exceeds --max-objects")
    imported_vertex_records = sum(len(obj.data.vertices) for obj in meshes)
    if imported_vertex_records > args.max_vertices:
        raise RuntimeError("imported mesh exceeds --max-vertices")
    vertices, triangles, import_stats = evaluated_triangle_soup(meshes)
    if len(vertices) > args.max_vertices:
        raise RuntimeError("evaluated mesh exceeds --max-vertices")
    if len(triangles) > args.max_triangles:
        raise RuntimeError("evaluated mesh exceeds --max-triangles")
    signatures, unique, remapped_triangles = geometry_signatures(
        vertices, triangles
    )
    extents = principal_extents(unique, remapped_triangles)
    reference_ratio = args.reference_span_m / args.reference_length_m
    observed_ratio = extents["middle_to_largest_ratio"]
    ratio_error = abs(observed_ratio - reference_ratio) / reference_ratio
    model_sha256 = sha256_file(model_path)

    comparisons = []
    for comparison_path_text in args.compare_audit:
        comparison_path = Path(comparison_path_text).resolve()
        comparison = strict_load_json(comparison_path)
        if comparison.get("schema_version") != SCHEMA_VERSION:
            raise ValueError(
                f"comparison audit schema mismatch in {comparison_path}"
            )
        comparison_signatures = comparison.get("geometry_signatures")
        if not isinstance(comparison_signatures, dict):
            raise ValueError(
                f"comparison audit lacks geometry_signatures: {comparison_path}"
            )
        comparison_result = compare_signature_dicts(
            signatures.as_dict(), comparison_signatures
        )
        comparison_model = comparison.get("model")
        if not isinstance(comparison_model, dict):
            raise ValueError(
                f"comparison audit lacks model identity: {comparison_path}"
            )
        comparison_model_sha = comparison_model.get("sha256")
        if (
            not isinstance(comparison_model_sha, str)
            or len(comparison_model_sha) != 64
        ):
            raise ValueError(
                f"comparison audit has invalid model SHA-256: {comparison_path}"
            )
        exact_file_match = comparison_model_sha == model_sha256
        if exact_file_match:
            comparison_result = {
                **comparison_result,
                "classification": "exact_model_file_match",
                "reason": "model file SHA-256 matches exactly",
            }
        comparisons.append({
            "audit_path": str(comparison_path),
            "audit_sha256": sha256_file(comparison_path),
            "asset_id": comparison.get("asset_id"),
            "compared_model_sha256": comparison_model_sha,
            "exact_model_file_match": exact_file_match,
            **comparison_result,
        })

    archive = None
    if args.archive:
        archive_path = Path(args.archive).resolve()
        archive = {
            "path": str(archive_path),
            "sha256": sha256_file(archive_path),
            "size_bytes": archive_path.stat().st_size,
            **bind_model_to_zip_archive(archive_path, model_path),
        }
    api = api_binding(
        metadata_path,
        args.expected_uid,
        args.expected_license_url,
        args.declared_license,
        args.source_url,
    )
    api_face_count = api.get("api_face_count")
    api_vertex_count = api.get("api_vertex_count")
    face_count_matches = (
        isinstance(api_face_count, int)
        and import_stats["triangulated_face_count"] == api_face_count
    )
    vertex_count_matches = (
        isinstance(api_vertex_count, int)
        and import_stats["input_vertex_records"] == api_vertex_count
    )
    report = {
        "schema_version": SCHEMA_VERSION,
        "asset_id": args.asset_id,
        "source_url": args.source_url,
        "declared_license": args.declared_license,
        "archive": archive,
        "model": {
            "path": str(model_path),
            "sha256": model_sha256,
            "size_bytes": model_path.stat().st_size,
            "extension": model_path.suffix.lower(),
            "external_dependencies": dependency_bindings,
            "all_external_geometry_dependencies_archive_bound": (
                external_dependencies_archive_bound
            ),
        },
        "api_binding": {
            **api,
            "metadata_role": args.metadata_role,
            "triangulated_face_count_matches_api": face_count_matches,
            "import_vertex_count_matches_api": vertex_count_matches,
            "count_mismatch_is_not_automatic_identity_failure": True,
        },
        "import_stats": import_stats,
        "geometry_signatures": signatures.as_dict(),
        "topology": topology_stats(len(unique), remapped_triangles),
        "dimension_screen": {
            **extents,
            "reference_span_m": args.reference_span_m,
            "reference_length_m": args.reference_length_m,
            "reference_span_to_length_ratio": reference_ratio,
            "relative_ratio_error": ratio_error,
            "relative_error_tolerance": args.ratio_relative_tolerance,
            "passes_ratio_screen": ratio_error <= args.ratio_relative_tolerance,
            "screen_is_not_identity_confirmation": True,
        },
        "lineage_comparisons": comparisons,
        "audit_interpretation": {
            "model_member_of_supplied_archive": bool(
                archive and archive["model_member_of_supplied_archive"]
            ),
            "publisher_archive_origin_verified": False,
            "license_metadata_bound": bool(
                api["license_url_matches"]
                and api["declared_license_id_matches"]
            ),
            "metadata_is_publisher_record": (
                args.metadata_role == "publisher_record"
            ),
            "publisher_metadata_identity_bound": bool(
                args.metadata_role == "publisher_record"
                and api["source_url_contains_metadata_uid"]
            ),
            "geometry_screen_passed": ratio_error <= args.ratio_relative_tolerance,
            "lineage_collision_detected": any(
                row["classification"] in LINEAGE_SIGNAL_CLASSES
                for row in comparisons
            ),
            "ambiguous_metric_collision_detected": any(
                row["classification"] == "ambiguous_triangle_metric_collision"
                for row in comparisons
            ),
            "independent_authorship_proven": False,
            "eligible_for_bank": False,
            "manual_review_required": True,
        },
        "blender_version": bpy.app.version_string,
        "resource_limits": {
            "max_model_bytes": args.max_model_bytes,
            "max_objects": args.max_objects,
            "max_vertices": args.max_vertices,
            "max_triangles": args.max_triangles,
            "process_memory_limit_enforced": False,
            "external_wall_clock_timeout_required": True,
        },
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = out_path.with_name(out_path.name + ".tmp")
    temporary.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, out_path)
    print(json.dumps({
        "asset_id": args.asset_id,
        "out": str(out_path),
        "passes_ratio_screen": report["dimension_screen"]["passes_ratio_screen"],
        "lineage_collision_detected": report["audit_interpretation"]["lineage_collision_detected"],
    }, sort_keys=True))


if __name__ == "__main__":
    main()
