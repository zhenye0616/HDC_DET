"""Deterministic staging helpers for labeled negative video corpora.

The functions in this module deliberately stop before the frozen evaluation
corpus and the live memory bank.  They turn source videos plus frame-level
boxes into a small, provenance-preserving review queue.  Selection uses only
source metadata, temporal position, and bounding-box geometry; a bank score is
never consulted.

Halmstad's MATLAB files contain ``groundTruth`` MCOS objects.  They are read
with the small, independently maintained :mod:`mcos_decoder` package rather
than with ``scipy.io.loadmat`` (which cannot decode these objects).
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Iterable, Sequence

import numpy as np


HALMSTAD_LOCAL_SOURCE_GROUP = "halmstad_airplane_local_undocumented"
HALMSTAD_SK678387_SOURCE_GROUP = "halmstad_airplane_youtube_SK678387"
HALMSTAD_SOURCE_GROUP_RULE_VERSION = "halmstad_airplane_fail_closed_v1"

_HALMSTAD_NAME = re.compile(r"^(IR|V)_AIRPLANE_(\d{3})\.mp4$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_GIT_COMMIT = re.compile(r"^[0-9a-f]{40}$")

ACQUISITION_MANIFEST_NAME = "acquisition_manifest.json"
ACQUISITION_MANIFEST_SCHEMA_VERSION = 1
ACQUISITION_FILE_ROLES = frozenset(
    {"video", "label", "license", "documentation"}
)


@dataclass(frozen=True)
class AcquisitionFile:
    """One byte-pinned file in a staged source snapshot."""

    relative_path: str
    sha256: str
    role: str


@dataclass(frozen=True)
class PinnedAcquisition:
    """Verified identity and file inventory for one source snapshot."""

    manifest_path: Path
    manifest_sha256: str
    dataset: str
    source_url: str
    source_commit: str
    license_id: str
    license_url: str
    files: tuple[AcquisitionFile, ...]

    def files_with_role(self, role: str) -> tuple[AcquisitionFile, ...]:
        return tuple(item for item in self.files if item.role == role)

    def file(self, relative_path: str) -> AcquisitionFile:
        for item in self.files:
            if item.relative_path == relative_path:
                return item
        raise KeyError(relative_path)


@dataclass(frozen=True)
class SourceSequence:
    """One paired video and MATLAB-label source."""

    video_path: Path
    label_path: Path
    sensor: str
    source_group: str
    source_group_rule: str
    frame_width: int
    frame_height: int
    frame_count: int
    boxes: tuple[tuple[float, float, float, float] | None, ...]

    @property
    def video_name(self) -> str:
        return self.video_path.name


@dataclass(frozen=True)
class FrameCandidate:
    """A source frame eligible for deterministic review-queue selection."""

    video_path: Path
    label_path: Path
    video_name: str
    sensor: str
    source_group: str
    source_group_rule: str
    frame_index: int
    frame_count: int
    frame_width: int
    frame_height: int
    bbox_xywh: tuple[float, float, float, float]

    @property
    def stable_id(self) -> str:
        return f"{self.video_path.stem}__f{self.frame_index:06d}"

    @property
    def bbox_longest_side(self) -> float:
        return max(self.bbox_xywh[2], self.bbox_xywh[3])

    @property
    def bbox_aspect_ratio(self) -> float:
        width, height = self.bbox_xywh[2], self.bbox_xywh[3]
        return width / max(height, 1e-9)

    @property
    def temporal_fraction(self) -> float:
        return self.frame_index / max(self.frame_count - 1, 1)


def sha256_file(path: Path | str, *, chunk_size: int = 1024 * 1024) -> str:
    """Return the lowercase SHA-256 digest of ``path``."""

    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def assert_safe_staging_output(path: Path | str) -> Path:
    """Reject an output path that could write into a frozen corpus.

    A ``freeze.json`` at the output path or any ancestor marks the entire
    subtree immutable.  An existing output directory is also rejected when it
    contains a nested frozen corpus, because replacing the parent would remove
    that corpus even though the marker is below the requested path.
    """

    resolved = Path(path).resolve()
    for candidate in (resolved, *resolved.parents):
        marker = candidate / "freeze.json"
        if marker.is_file():
            raise RuntimeError(
                f"refusing staging output {resolved}: frozen corpus marker "
                f"found at {marker}"
            )
    if resolved.is_dir():
        nested = next(resolved.rglob("freeze.json"), None)
        if nested is not None and nested.is_file():
            raise RuntimeError(
                f"refusing staging output {resolved}: it contains frozen "
                f"corpus marker {nested}"
            )
    return resolved


def load_pinned_acquisition(source_dir: Path | str) -> PinnedAcquisition:
    """Load and byte-verify the required source acquisition manifest.

    Schema v1 intentionally describes a flat source snapshot.  Every regular
    root-level file other than the manifest must be listed, and every listed
    file is hashed before any frame selection or model inference.  Derived
    subdirectories are outside the acquisition snapshot and are ignored.
    """

    source = Path(source_dir).resolve()
    manifest_path = source / ACQUISITION_MANIFEST_NAME
    if not manifest_path.is_file():
        raise RuntimeError(
            f"missing required pinned acquisition manifest: {manifest_path}"
        )
    if manifest_path.is_symlink():
        raise ValueError(f"acquisition manifest cannot be a symlink: {manifest_path}")
    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid acquisition manifest {manifest_path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"acquisition manifest must be a JSON object: {manifest_path}")
    if payload.get("schema_version") != ACQUISITION_MANIFEST_SCHEMA_VERSION:
        raise ValueError(
            f"unsupported acquisition manifest schema in {manifest_path}: "
            f"{payload.get('schema_version')!r}"
        )

    required_text = (
        "dataset",
        "source_url",
        "source_commit",
        "license",
        "license_url",
    )
    values: dict[str, str] = {}
    for field in required_text:
        value = payload.get(field)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"acquisition manifest has invalid {field!r}")
        values[field] = value.strip()
    if _GIT_COMMIT.fullmatch(values["source_commit"]) is None:
        raise ValueError("acquisition source_commit must be a lowercase 40-hex Git SHA")
    if values["source_commit"] not in values["source_url"]:
        raise ValueError("acquisition source_url must contain the pinned source_commit")

    raw_files = payload.get("files")
    if not isinstance(raw_files, list) or not raw_files:
        raise ValueError("acquisition manifest files must be a non-empty list")
    files: list[AcquisitionFile] = []
    seen: set[str] = set()
    for index, raw in enumerate(raw_files):
        if not isinstance(raw, dict):
            raise ValueError(f"acquisition file {index} must be an object")
        relative_path = raw.get("path")
        digest = raw.get("sha256")
        role = raw.get("role")
        if not isinstance(relative_path, str) or not relative_path:
            raise ValueError(f"acquisition file {index} has invalid path")
        relative = Path(relative_path)
        if (
            relative.is_absolute()
            or len(relative.parts) != 1
            or relative.name in {"", ".", "..", ACQUISITION_MANIFEST_NAME}
        ):
            raise ValueError(
                f"acquisition file path must be one safe root-level name: "
                f"{relative_path!r}"
            )
        if relative_path in seen:
            raise ValueError(f"duplicate acquisition file path: {relative_path}")
        if not isinstance(digest, str) or _SHA256.fullmatch(digest) is None:
            raise ValueError(f"invalid SHA-256 for acquisition file {relative_path}")
        if role not in ACQUISITION_FILE_ROLES:
            raise ValueError(
                f"invalid role for acquisition file {relative_path}: {role!r}"
            )
        seen.add(relative_path)
        files.append(
            AcquisitionFile(relative_path=relative_path, sha256=digest, role=role)
        )

    actual_root_files = {
        item.name
        for item in source.iterdir()
        if item.is_file() and item.name != ACQUISITION_MANIFEST_NAME
    }
    listed_files = {item.relative_path for item in files}
    if actual_root_files != listed_files:
        missing = sorted(listed_files - actual_root_files)
        unexpected = sorted(actual_root_files - listed_files)
        raise ValueError(
            "acquisition file inventory mismatch: "
            f"missing={missing}, unexpected={unexpected}"
        )

    for item in files:
        source_path = source / item.relative_path
        if source_path.is_symlink():
            raise ValueError(f"acquisition file cannot be a symlink: {item.relative_path}")
        actual = sha256_file(source_path)
        if actual != item.sha256:
            raise ValueError(
                f"acquisition hash mismatch for {item.relative_path}: "
                f"expected {item.sha256}, got {actual}"
            )

    videos = {item.relative_path for item in files if item.role == "video"}
    labels = {item.relative_path for item in files if item.role == "label"}
    if not videos or not labels:
        raise ValueError("acquisition manifest must include video and label files")
    expected_labels = {
        f"{Path(video).stem}_LABELS.mat" for video in videos
    }
    if labels != expected_labels:
        raise ValueError(
            "acquisition video/label inventory is not exactly paired: "
            f"missing={sorted(expected_labels - labels)}, "
            f"unexpected={sorted(labels - expected_labels)}"
        )
    if len([item for item in files if item.role == "license"]) != 1:
        raise ValueError("acquisition manifest must contain exactly one license file")

    return PinnedAcquisition(
        manifest_path=manifest_path,
        manifest_sha256=sha256_file(manifest_path),
        dataset=values["dataset"],
        source_url=values["source_url"],
        source_commit=values["source_commit"],
        license_id=values["license"],
        license_url=values["license_url"],
        files=tuple(files),
    )


def halmstad_source_group(video_name: str) -> tuple[str, str]:
    """Return a fail-closed source group and the rule that assigned it.

    The Halmstad workbook identifies visible airplane clips 038--048 as
    originating from the same YouTube user.  This first tranche contains 038.
    All other staged airplane clips have a blank event/source field, so they
    intentionally share one conservative group instead of being treated as
    independent clips.
    """

    match = _HALMSTAD_NAME.fullmatch(Path(video_name).name)
    if match is None:
        raise ValueError(f"not a Halmstad AIRPLANE video name: {video_name}")
    sensor_code, number_text = match.groups()
    number = int(number_text)
    if sensor_code == "V" and 38 <= number <= 48:
        return (
            HALMSTAD_SK678387_SOURCE_GROUP,
            f"{HALMSTAD_SOURCE_GROUP_RULE_VERSION}:workbook_youtube_user",
        )
    return (
        HALMSTAD_LOCAL_SOURCE_GROUP,
        f"{HALMSTAD_SOURCE_GROUP_RULE_VERSION}:blank_provenance_coalesced",
    )


def load_halmstad_boxes(
    label_path: Path | str,
) -> tuple[tuple[float, float, float, float] | None, ...]:
    """Decode one Halmstad MATLAB ``groundTruth`` file.

    A focused error message is used because installing a generic MAT reader
    does not solve MCOS-object decoding.
    """

    try:
        from mcos_decoder import load_groundtruth
    except ImportError as exc:  # pragma: no cover - environment-specific
        raise RuntimeError(
            "Halmstad labels require mcos-decoder>=0.1.0; install the project "
            "dependencies before staging"
        ) from exc

    decoded = load_groundtruth(str(label_path))
    boxes: list[tuple[float, float, float, float] | None] = []
    for index, raw in enumerate(decoded):
        if raw is None:
            boxes.append(None)
            continue
        if len(raw) != 4:
            raise ValueError(
                f"invalid bbox at frame {index} in {label_path}: {raw!r}"
            )
        box = tuple(float(value) for value in raw)
        if not all(math.isfinite(value) for value in box):
            raise ValueError(
                f"non-finite bbox at frame {index} in {label_path}: {raw!r}"
            )
        if box[2] <= 0 or box[3] <= 0:
            raise ValueError(
                f"non-positive bbox at frame {index} in {label_path}: {raw!r}"
            )
        boxes.append(box)
    return tuple(boxes)


def bbox_xywh_to_xyxy(
    bbox_xywh: Sequence[float],
    *,
    image_width: int,
    image_height: int,
) -> tuple[float, float, float, float]:
    """Convert and clip an ``x, y, width, height`` box to ``x1,y1,x2,y2``."""

    if len(bbox_xywh) != 4:
        raise ValueError("bbox_xywh must contain four values")
    x, y, width, height = (float(value) for value in bbox_xywh)
    if width <= 0 or height <= 0:
        raise ValueError("bbox width and height must be positive")
    x1 = min(max(x, 0.0), float(image_width))
    y1 = min(max(y, 0.0), float(image_height))
    x2 = min(max(x + width, 0.0), float(image_width))
    y2 = min(max(y + height, 0.0), float(image_height))
    if x2 <= x1 or y2 <= y1:
        raise ValueError("bbox is outside the image after clipping")
    return (x1, y1, x2, y2)


def candidate_frame_indices(
    boxes: Sequence[tuple[float, float, float, float] | None],
    *,
    temporal_quantiles: Sequence[float] = (0.1, 0.3, 0.5, 0.7, 0.9),
) -> tuple[int, ...]:
    """Return a compact deterministic set of temporal and geometry extrema."""

    valid = [(index, box) for index, box in enumerate(boxes) if box is not None]
    if not valid:
        return ()
    indices: set[int] = set()
    valid_indices = np.asarray([item[0] for item in valid], dtype=np.int64)
    for quantile in temporal_quantiles:
        if not 0.0 <= float(quantile) <= 1.0:
            raise ValueError("temporal quantiles must be between zero and one")
        position = int(round(float(quantile) * (len(valid_indices) - 1)))
        indices.add(int(valid_indices[position]))

    def longest(item: tuple[int, tuple[float, float, float, float] | None]) -> float:
        assert item[1] is not None
        return max(item[1][2], item[1][3])

    def aspect(item: tuple[int, tuple[float, float, float, float] | None]) -> float:
        assert item[1] is not None
        return item[1][2] / max(item[1][3], 1e-9)

    for key in (longest, aspect):
        indices.add(min(valid, key=lambda item: (key(item), item[0]))[0])
        indices.add(max(valid, key=lambda item: (key(item), -item[0]))[0])
    return tuple(sorted(indices))


def candidates_from_sequence(sequence: SourceSequence) -> tuple[FrameCandidate, ...]:
    """Build the compact candidate pool for one sequence."""

    result: list[FrameCandidate] = []
    for frame_index in candidate_frame_indices(sequence.boxes):
        box = sequence.boxes[frame_index]
        if box is None:  # candidate_frame_indices only yields valid boxes
            continue
        result.append(
            FrameCandidate(
                video_path=sequence.video_path,
                label_path=sequence.label_path,
                video_name=sequence.video_name,
                sensor=sequence.sensor,
                source_group=sequence.source_group,
                source_group_rule=sequence.source_group_rule,
                frame_index=frame_index,
                frame_count=sequence.frame_count,
                frame_width=sequence.frame_width,
                frame_height=sequence.frame_height,
                bbox_xywh=box,
            )
        )
    return tuple(result)


def _normalized_features(candidates: Sequence[FrameCandidate]) -> np.ndarray:
    raw = np.asarray(
        [
            [
                math.log2(max(candidate.bbox_longest_side, 1e-9)),
                math.log2(max(candidate.bbox_aspect_ratio, 1e-9)),
                1.0 if candidate.sensor == "ir" else 0.0,
                candidate.temporal_fraction,
            ]
            for candidate in candidates
        ],
        dtype=np.float64,
    )
    minima = raw.min(axis=0)
    spans = raw.max(axis=0) - minima
    spans[spans == 0.0] = 1.0
    normalized = (raw - minima) / spans
    # Sensor modality is a true domain distinction.  Temporal position is only
    # a weak tie-breaker after scale and aspect-ratio (a pose proxy).
    normalized[:, 2] *= 1.25
    normalized[:, 3] *= 0.20
    return normalized


def select_diverse_candidates(
    candidates: Iterable[FrameCandidate],
    *,
    max_per_source_group: int = 8,
    max_per_video: int = 1,
    min_longest_side: float = 16.0,
) -> tuple[FrameCandidate, ...]:
    """Select a stable scale/aspect/modality-diverse review subset.

    Selection is performed independently inside each source group.  A
    deterministic farthest-point traversal covers bbox scale, bbox aspect
    ratio (a coarse pose proxy), sensor modality, and temporal position.  The
    seed is the largest box because box-prompt segmentation needs native shape
    information.  No bank similarity or class score is accepted as input.
    """

    if max_per_source_group < 1 or max_per_video < 1:
        raise ValueError("selection caps must be positive")
    pool = sorted(
        (
            candidate
            for candidate in candidates
            if candidate.bbox_longest_side >= float(min_longest_side)
        ),
        key=lambda candidate: candidate.stable_id,
    )
    by_group: dict[str, list[FrameCandidate]] = {}
    for candidate in pool:
        if not candidate.source_group:
            raise ValueError(f"candidate {candidate.stable_id} has no source_group")
        by_group.setdefault(candidate.source_group, []).append(candidate)

    selected_all: list[FrameCandidate] = []
    for source_group in sorted(by_group):
        group = by_group[source_group]
        features = _normalized_features(group)
        selected_indices: list[int] = []
        per_video: dict[str, int] = {}

        seed_index = max(
            range(len(group)),
            key=lambda index: (
                group[index].bbox_longest_side,
                -group[index].frame_index,
                group[index].stable_id,
            ),
        )
        selected_indices.append(seed_index)
        per_video[group[seed_index].video_name] = 1

        while len(selected_indices) < max_per_source_group:
            best_index: int | None = None
            best_key: tuple[float, float, str] | None = None
            for index, candidate in enumerate(group):
                if index in selected_indices:
                    continue
                if per_video.get(candidate.video_name, 0) >= max_per_video:
                    continue
                distance = min(
                    float(np.linalg.norm(features[index] - features[other]))
                    for other in selected_indices
                )
                key = (distance, candidate.bbox_longest_side, candidate.stable_id)
                if best_key is None or key > best_key:
                    best_key = key
                    best_index = index
            if best_index is None:
                break
            selected_indices.append(best_index)
            name = group[best_index].video_name
            per_video[name] = per_video.get(name, 0) + 1

        selected_all.extend(group[index] for index in selected_indices)

    return tuple(
        sorted(selected_all, key=lambda candidate: (candidate.source_group, candidate.stable_id))
    )


__all__ = [
    "ACQUISITION_FILE_ROLES",
    "ACQUISITION_MANIFEST_NAME",
    "ACQUISITION_MANIFEST_SCHEMA_VERSION",
    "AcquisitionFile",
    "FrameCandidate",
    "HALMSTAD_LOCAL_SOURCE_GROUP",
    "HALMSTAD_SK678387_SOURCE_GROUP",
    "HALMSTAD_SOURCE_GROUP_RULE_VERSION",
    "PinnedAcquisition",
    "SourceSequence",
    "assert_safe_staging_output",
    "bbox_xywh_to_xyxy",
    "candidate_frame_indices",
    "candidates_from_sequence",
    "halmstad_source_group",
    "load_pinned_acquisition",
    "load_halmstad_boxes",
    "select_diverse_candidates",
    "sha256_file",
]
