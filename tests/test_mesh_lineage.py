import math
import zipfile

import pytest

from hdc_det.mesh_lineage import (
    bind_gltf_dependencies_to_zip,
    bind_model_to_zip_archive,
    compare_signature_dicts,
    geometry_signatures,
)


VERTICES = [
    (0.0, 0.0, 0.0),
    (2.0, 0.0, 0.0),
    (0.0, 1.0, 0.0),
    (0.0, 0.0, 0.5),
]
TRIANGLES = [(0, 1, 2), (0, 3, 1), (0, 2, 3), (1, 3, 2)]


def _transform(point):
    x, y, z = point
    angle = 0.731
    rotated = (
        math.cos(angle) * x - math.sin(angle) * y,
        math.sin(angle) * x + math.cos(angle) * y,
        z,
    )
    return tuple(7.25 * value + shift for value, shift in zip(
        rotated, (101.0, -42.0, 8.0), strict=True
    ))


def test_signatures_ignore_transform_reindex_and_duplicate_records():
    original, _, _ = geometry_signatures(VERTICES, TRIANGLES)
    order = [2, 0, 3, 1]
    transformed = [_transform(VERTICES[index]) for index in order]
    old_to_new = {old: new for new, old in enumerate(order)}
    reindexed = [
        tuple(old_to_new[index] for index in triangle)
        for triangle in reversed(TRIANGLES)
    ]
    transformed.append(transformed[0])
    duplicate_index = len(transformed) - 1
    first = reindexed[0]
    reindexed[0] = tuple(
        duplicate_index if index == old_to_new[2] else index for index in first
    )

    copy, _, _ = geometry_signatures(transformed, reindexed)

    assert copy.unique_vertex_count == original.unique_vertex_count
    assert copy.triangle_edges_coarse_sha256 == (
        original.triangle_edges_coarse_sha256
    )
    assert copy.radial_coarse_sha256 == original.radial_coarse_sha256
    comparison = compare_signature_dicts(original.as_dict(), copy.as_dict())
    assert comparison["classification"] in {
        "strong_same_geometry_lineage_signal",
        "probable_same_geometry_lineage",
    }
    assert comparison["independence_proven"] is False


def test_modified_geometry_does_not_collide():
    original, _, _ = geometry_signatures(VERTICES, TRIANGLES)
    modified_vertices = [*VERTICES]
    modified_vertices[1] = (2.4, 0.0, 0.0)
    modified, _, _ = geometry_signatures(modified_vertices, TRIANGLES)

    comparison = compare_signature_dicts(
        original.as_dict(), modified.as_dict()
    )

    assert comparison["classification"] == "no_lineage_collision_detected"
    assert comparison["independence_proven"] is False


def test_retriangulation_preserves_radial_but_not_triangle_signature():
    quadrilateral = [(0, 0, 0), (2, 0, 0), (1.5, 1, 0), (0, 1, 0)]
    diagonal_a, _, _ = geometry_signatures(
        quadrilateral, [(0, 1, 2), (0, 2, 3)]
    )
    diagonal_b, _, _ = geometry_signatures(
        quadrilateral, [(0, 1, 3), (1, 2, 3)]
    )

    assert diagonal_a.radial_fine_sha256 == diagonal_b.radial_fine_sha256
    assert diagonal_a.triangle_edges_fine_sha256 != (
        diagonal_b.triangle_edges_fine_sha256
    )
    comparison = compare_signature_dicts(
        diagonal_a.as_dict(), diagonal_b.as_dict()
    )
    assert comparison["classification"] == "probable_same_vertex_lineage"


def test_triangle_metric_collision_is_not_called_same_lineage():
    # Two disconnected copies of the same scalene triangle can be assembled at
    # different separations.  Their triangle-edge multisets match, but the
    # complete geometries do not.
    one = [(-2 / 3, -1 / 3, 0), (4 / 3, -1 / 3, 0), (-2 / 3, 2 / 3, 0)]

    def placed(center, rotate=False):
        result = []
        for x, y, z in one:
            if rotate:
                x, y = -y, x
            result.append((x + center, y, z))
        return result

    aligned = placed(-5) + placed(5)
    twisted = placed(-5) + placed(5, rotate=True)
    faces = [(0, 1, 2), (3, 4, 5)]
    aligned_signature, _, _ = geometry_signatures(aligned, faces)
    twisted_signature, _, _ = geometry_signatures(twisted, faces)

    comparison = compare_signature_dicts(
        aligned_signature.as_dict(), twisted_signature.as_dict()
    )

    assert comparison["fingerprint_matches"][
        "triangle_edges_fine_sha256"
    ] is True
    assert comparison["fingerprint_matches"]["radial_fine_sha256"] is False
    assert comparison["classification"] == "ambiguous_triangle_metric_collision"


def test_loose_vertices_do_not_change_surface_signature():
    original, _, _ = geometry_signatures(VERTICES, TRIANGLES)
    with_loose, _, _ = geometry_signatures(
        [*VERTICES, (999, -200, 17)], TRIANGLES
    )
    assert with_loose.as_dict() == original.as_dict()


def test_malformed_comparison_signature_fails_closed():
    original, _, _ = geometry_signatures(VERTICES, TRIANGLES)
    malformed = original.as_dict()
    malformed.pop("radial_fine_sha256")
    with pytest.raises(ValueError, match="radial_fine_sha256"):
        compare_signature_dicts(original.as_dict(), malformed)


def test_zip_binding_requires_exact_member_and_rejects_unsafe_paths(tmp_path):
    model = tmp_path / "model.obj"
    model.write_bytes(b"v 0 0 0\n")
    archive = tmp_path / "official.zip"
    with zipfile.ZipFile(archive, "w") as handle:
        handle.writestr("model/model.obj", model.read_bytes())
        handle.writestr("textures/readme.txt", b"texture")

    binding = bind_model_to_zip_archive(archive, model)

    assert binding["exact_model_member_paths"] == ["model/model.obj"]
    assert binding["model_member_of_supplied_archive"] is True
    assert binding["publisher_archive_origin_verified"] is False

    unsafe = tmp_path / "unsafe.zip"
    with zipfile.ZipFile(unsafe, "w") as handle:
        handle.writestr("../model.obj", model.read_bytes())
    with pytest.raises(ValueError, match="unsafe member path"):
        bind_model_to_zip_archive(unsafe, model)


def test_gltf_external_dependencies_must_match_safe_archive_members(tmp_path):
    root = tmp_path / "extracted"
    root.mkdir()
    model = root / "scene.gltf"
    binary = root / "scene.bin"
    texture = root / "texture.png"
    binary.write_bytes(b"geometry bytes")
    texture.write_bytes(b"image bytes")
    model.write_text(
        '{"buffers":[{"uri":"scene.bin"}],'
        '"images":[{"uri":"texture.png"}]}'
    )
    archive = tmp_path / "official.zip"
    with zipfile.ZipFile(archive, "w") as handle:
        handle.write(model, "scene.gltf")
        handle.write(binary, "scene.bin")
        handle.write(texture, "texture.png")

    bindings = bind_gltf_dependencies_to_zip(archive, root, model)

    assert {row["archive_member"] for row in bindings} == {
        "scene.bin",
        "texture.png",
    }
    binary.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="differs from archive"):
        bind_gltf_dependencies_to_zip(archive, root, model)


def test_gltf_dependency_traversal_is_refused(tmp_path):
    root = tmp_path / "extracted"
    root.mkdir()
    model = root / "scene.gltf"
    model.write_text('{"buffers":[{"uri":"../outside.bin"}]}')
    archive = tmp_path / "official.zip"
    with zipfile.ZipFile(archive, "w") as handle:
        handle.write(model, "scene.gltf")

    with pytest.raises(ValueError, match="unsafe glTF dependency URI"):
        bind_gltf_dependencies_to_zip(archive, root, model)
