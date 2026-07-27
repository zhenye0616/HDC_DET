"""Metadata-aware consensus scoring for silhouette memory matches.

The historical bank score is the maximum similarity over all memories.  That
is useful as a retrieval diagnostic, but one accidental high match is enough
to produce it.  This module adds a deliberately separate evidence layer:

* adjacent poses from the winning model must also score well; and
* independently audited geometry lineages must agree near the winning pose.

The public match thresholds are intentionally not used here.  A consensus
score stays on the input similarity scale and must be calibrated on a frozen,
source-held-out corpus before it can drive a verdict.

``lineage_id`` means an independently audited geometry lineage, not merely a
different filename or upload.  The scorer does not infer independence from a
``mesh_id``.  Missing or inadequate metadata therefore produces
``consensus_score=None`` instead of silently falling back to max-over-bank.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np


MODEL_KEYS = ("model_id", "mesh_id")
SOURCE_KEYS = ("source_id", "source_group", "source")
LINEAGE_KEYS = ("lineage_id", "geometry_lineage", "mesh_lineage")


@dataclass(frozen=True)
class ConsensusConfig:
    """Configuration for metadata-aware support aggregation.

    ``isolated_spike_gap`` is only a diagnostic flag.  It is not a detection
    threshold and does not produce a match/reject verdict.
    """

    top_k: int = 12
    pose_radius_deg: float = 35.0
    pose_support_k: int = 5
    min_pose_support: int = 3
    min_lineages: int = 2
    pose_duplicate_tolerance_deg: float = 1e-3
    isolated_spike_gap: float = 0.10

    def __post_init__(self) -> None:
        if self.top_k <= 0:
            raise ValueError("top_k must be positive")
        if self.pose_support_k <= 0:
            raise ValueError("pose_support_k must be positive")
        if self.min_pose_support <= 1:
            raise ValueError("min_pose_support must include at least two poses")
        if self.pose_support_k < self.min_pose_support:
            raise ValueError("pose_support_k must be >= min_pose_support")
        if self.min_lineages <= 1:
            raise ValueError("min_lineages must be at least two")
        for name in (
            "pose_radius_deg",
            "pose_duplicate_tolerance_deg",
            "isolated_spike_gap",
        ):
            value = float(getattr(self, name))
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and non-negative")
        if self.pose_radius_deg > 180:
            raise ValueError("pose_radius_deg cannot exceed 180 degrees")


@dataclass(frozen=True)
class SupportDiagnostics:
    """One consensus component and the memories that contributed to it."""

    available: bool
    score: float | None
    indices: tuple[int, ...]
    scores: tuple[float, ...]
    labels: tuple[str, ...]
    required_count: int
    reason: str | None = None

    @property
    def support_count(self) -> int:
        return len(self.indices)

    def as_dict(self) -> dict[str, Any]:
        return {
            "available": self.available,
            "score": self.score,
            "indices": list(self.indices),
            "scores": list(self.scores),
            "labels": list(self.labels),
            "support_count": self.support_count,
            "required_count": self.required_count,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class ConsensusResult:
    """Consensus output with the legacy max retained as a diagnostic."""

    consensus_score: float | None
    max_score: float
    max_index: int
    max_pose: tuple[float, float, float] | None
    winner_model: str | None
    winner_source: str | None
    winner_lineage: str | None
    topk_indices: tuple[int, ...]
    topk_scores: tuple[float, ...]
    topk_mean_score: float
    topk_unique_models: tuple[str, ...]
    topk_unique_sources: tuple[str, ...]
    topk_unique_lineages: tuple[str, ...]
    pose_support: SupportDiagnostics
    lineage_support: SupportDiagnostics
    model_key: str | None
    source_key: str | None
    lineage_key: str | None
    consensus_gap: float | None
    isolated_spike: bool | None
    unavailable_reasons: tuple[str, ...]

    @property
    def available(self) -> bool:
        return self.consensus_score is not None

    def as_dict(self) -> dict[str, Any]:
        """Return JSON-safe diagnostics without numpy scalar types."""

        return {
            "available": self.available,
            "consensus_score": self.consensus_score,
            "max_score": self.max_score,
            "max_index": self.max_index,
            "max_pose": None if self.max_pose is None else list(self.max_pose),
            "winner_model": self.winner_model,
            "winner_source": self.winner_source,
            "winner_lineage": self.winner_lineage,
            "topk_indices": list(self.topk_indices),
            "topk_scores": list(self.topk_scores),
            "topk_mean_score": self.topk_mean_score,
            "topk_unique_models": list(self.topk_unique_models),
            "topk_unique_sources": list(self.topk_unique_sources),
            "topk_unique_lineages": list(self.topk_unique_lineages),
            "pose_support": self.pose_support.as_dict(),
            "lineage_support": self.lineage_support.as_dict(),
            "metadata_keys": {
                "model": self.model_key,
                "source": self.source_key,
                "lineage": self.lineage_key,
            },
            "consensus_gap": self.consensus_gap,
            "isolated_spike": self.isolated_spike,
            "unavailable_reasons": list(self.unavailable_reasons),
        }


def _clean_identifier(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        value = value.decode("utf-8", errors="replace")
    text = str(value).strip()
    return "" if text.lower() in {"", "none", "null", "nan"} else text


def _metadata_column(
    metadata: Mapping[str, Any],
    keys: tuple[str, ...],
    count: int,
) -> tuple[np.ndarray | None, str | None]:
    for key in keys:
        if key not in metadata:
            continue
        values = np.asarray(metadata[key])
        if values.ndim != 1 or len(values) != count:
            raise ValueError(f"metadata {key!r} must have one value per memory")
        return np.asarray(
            [_clean_identifier(value) for value in values], dtype=np.str_
        ), key
    return None, None


def _rotation_matrices(poses: np.ndarray) -> np.ndarray:
    """Blender sweep poses -> rotation matrices.

    Bank poses are stored as ``(yaw, pitch, roll)`` while ``render_sweep.py``
    applies Blender XYZ Euler angles as ``(pitch, roll, yaw)``.  Constructing
    the full rotation makes pole aliases compare correctly; for example,
    ``(0, -90, 0)`` and ``(180, 90, 180)`` are the same orientation.
    """

    radians = np.deg2rad(poses)
    yaw = radians[:, 0]
    pitch = radians[:, 1]
    roll = radians[:, 2]
    cy, sy = np.cos(yaw), np.sin(yaw)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cr, sr = np.cos(roll), np.sin(roll)

    # R = Rz(yaw) @ Ry(roll) @ Rx(pitch), vectorized by row.
    matrices = np.empty((len(poses), 3, 3), dtype=np.float64)
    matrices[:, 0, 0] = cy * cr
    matrices[:, 0, 1] = cy * sr * sp - sy * cp
    matrices[:, 0, 2] = cy * sr * cp + sy * sp
    matrices[:, 1, 0] = sy * cr
    matrices[:, 1, 1] = sy * sr * sp + cy * cp
    matrices[:, 1, 2] = sy * sr * cp - cy * sp
    matrices[:, 2, 0] = -sr
    matrices[:, 2, 1] = cr * sp
    matrices[:, 2, 2] = cr * cp
    return matrices


def pose_distances_deg(
    poses: np.ndarray,
    anchor_pose: np.ndarray | tuple[float, float, float],
) -> np.ndarray:
    """Geodesic orientation distance from every pose to ``anchor_pose``.

    Non-finite pose rows are treated as unavailable and receive ``inf``.
    """

    pose_array = np.asarray(poses, dtype=np.float64)
    anchor = np.asarray(anchor_pose, dtype=np.float64)
    if pose_array.ndim != 2 or pose_array.shape[1] != 3:
        raise ValueError("poses must have shape (n_memories, 3)")
    if anchor.shape != (3,) or not np.isfinite(anchor).all():
        raise ValueError("anchor_pose must contain three finite angles")

    valid = np.isfinite(pose_array).all(axis=1)
    distances = np.full(len(pose_array), np.inf, dtype=np.float64)
    if not valid.any():
        return distances
    rotations = _rotation_matrices(pose_array[valid])
    anchor_rotation = _rotation_matrices(anchor[None, :])[0]
    # trace(A.T @ B) equals the Frobenius inner product sum(A * B).
    traces = np.einsum("ij,nij->n", anchor_rotation, rotations)
    cosines = np.clip((traces - 1.0) / 2.0, -1.0, 1.0)
    distances[valid] = np.rad2deg(np.arccos(cosines))
    return distances


def _empty_support(required_count: int, reason: str) -> SupportDiagnostics:
    return SupportDiagnostics(
        available=False,
        score=None,
        indices=(),
        scores=(),
        labels=(),
        required_count=required_count,
        reason=reason,
    )


def _unique_nonempty(values: np.ndarray | None, indices: np.ndarray) -> tuple[str, ...]:
    if values is None:
        return ()
    return tuple(sorted({str(values[i]) for i in indices if values[i]}))


def _pose_support(
    similarities: np.ndarray,
    poses: np.ndarray | None,
    models: np.ndarray | None,
    winner: int,
    config: ConsensusConfig,
) -> tuple[SupportDiagnostics, np.ndarray | None]:
    if poses is None:
        return _empty_support(config.min_pose_support, "pose metadata is missing"), None
    if not np.isfinite(poses[winner]).all():
        return _empty_support(
            config.min_pose_support, "winning memory has no finite pose"
        ), None
    if models is None:
        return _empty_support(
            config.min_pose_support, "model metadata is missing"
        ), None
    winner_model = str(models[winner])
    if not winner_model:
        return _empty_support(
            config.min_pose_support, "winning memory has no model identifier"
        ), None

    distances = pose_distances_deg(poses, poses[winner])
    candidate_mask = (
        (models == winner_model)
        & np.isfinite(distances)
        & (distances <= config.pose_radius_deg + 1e-9)
    )
    candidates = np.flatnonzero(candidate_mask)
    ranked = candidates[np.argsort(-similarities[candidates], kind="stable")]

    # The global winner is always the anchor.  Greedily retain high-scoring
    # but genuinely distinct orientations so duplicate render aliases cannot
    # manufacture neighborhood evidence.
    selected: list[int] = [winner]
    for raw_index in ranked:
        index = int(raw_index)
        if index == winner:
            continue
        distances_to_selected = pose_distances_deg(poses[selected], poses[index])
        if np.any(distances_to_selected <= config.pose_duplicate_tolerance_deg):
            continue
        selected.append(index)
        if len(selected) >= config.pose_support_k:
            break

    indices = tuple(selected)
    scores = tuple(float(similarities[index]) for index in indices)
    labels = tuple(
        ",".join(f"{angle:g}" for angle in poses[index]) for index in indices
    )
    if len(indices) < config.min_pose_support:
        return SupportDiagnostics(
            available=False,
            score=None,
            indices=indices,
            scores=scores,
            labels=labels,
            required_count=config.min_pose_support,
            reason=(
                f"only {len(indices)} distinct nearby poses for model "
                f"{winner_model!r}"
            ),
        ), distances
    return SupportDiagnostics(
        available=True,
        score=float(np.mean(scores, dtype=np.float64)),
        indices=indices,
        scores=scores,
        labels=labels,
        required_count=config.min_pose_support,
    ), distances


def _lineage_support(
    similarities: np.ndarray,
    poses: np.ndarray | None,
    lineages: np.ndarray | None,
    winner: int,
    config: ConsensusConfig,
    distances: np.ndarray | None,
) -> SupportDiagnostics:
    if poses is None:
        return _empty_support(config.min_lineages, "pose metadata is missing")
    if not np.isfinite(poses[winner]).all():
        return _empty_support(
            config.min_lineages, "winning memory has no finite pose"
        )
    if lineages is None:
        return _empty_support(
            config.min_lineages,
            "audited geometry-lineage metadata is missing",
        )
    winner_lineage = str(lineages[winner])
    if not winner_lineage:
        return _empty_support(
            config.min_lineages,
            "winning memory has no audited geometry lineage",
        )
    if distances is None:
        distances = pose_distances_deg(poses, poses[winner])

    nearby = (
        np.isfinite(distances)
        & (distances <= config.pose_radius_deg + 1e-9)
        & (lineages != "")
    )
    present = sorted({str(value) for value in lineages[nearby] if value})
    best_by_lineage: list[tuple[str, int]] = []
    for lineage in present:
        candidates = np.flatnonzero(nearby & (lineages == lineage))
        best = int(candidates[np.argmax(similarities[candidates])])
        best_by_lineage.append((lineage, best))

    # Put the anchor lineage first for readable diagnostics; remaining groups
    # are ordered by their own best score, not by number of memories.
    best_by_lineage.sort(
        key=lambda pair: (
            pair[0] != winner_lineage,
            -float(similarities[pair[1]]),
            pair[0],
        )
    )
    labels = tuple(lineage for lineage, _ in best_by_lineage)
    indices = tuple(index for _, index in best_by_lineage)
    scores = tuple(float(similarities[index]) for index in indices)
    if len(indices) < config.min_lineages:
        if indices:
            noun = "lineage" if len(indices) == 1 else "lineages"
            reason = (
                f"only {len(indices)} audited geometry {noun} near the "
                "winning pose"
            )
        else:
            reason = "no audited geometry lineage near the winning pose"
        return SupportDiagnostics(
            available=False,
            score=None,
            indices=indices,
            scores=scores,
            labels=labels,
            required_count=config.min_lineages,
            reason=reason,
        )
    return SupportDiagnostics(
        available=True,
        score=float(np.mean(scores, dtype=np.float64)),
        indices=indices,
        scores=scores,
        labels=labels,
        required_count=config.min_lineages,
    )


def score_consensus(
    similarities: np.ndarray,
    *,
    poses: np.ndarray | None = None,
    metadata: Mapping[str, Any] | None = None,
    config: ConsensusConfig | None = None,
) -> ConsensusResult:
    """Aggregate coherent memory support without applying match thresholds.

    Parameters
    ----------
    similarities:
        One finite score per memory.  The consensus score remains on this
        scale, so callers may supply exact-kernel or legacy RFF similarities.
    poses:
        Optional ``(n, 3)`` yaw/pitch/roll array.  Individual unknown poses may
        be represented by non-finite rows and will not vote.
    metadata:
        Per-memory one-dimensional arrays.  Model identifiers are read from
        ``model_id`` or ``mesh_id``; sources from ``source_id``,
        ``source_group``, or ``source``; and audited geometry lineages from
        ``lineage_id``, ``geometry_lineage``, or ``mesh_lineage``.

    Returns
    -------
    ConsensusResult
        ``consensus_score`` is the conservative minimum of adjacent-pose and
        cross-lineage mean support.  It is ``None`` unless both components
        have sufficient evidence.  ``max_score`` always retains the exact
        historical max-over-bank diagnostic.
    """

    scores = np.asarray(similarities, dtype=np.float64)
    if scores.ndim != 1 or len(scores) == 0:
        raise ValueError("similarities must be a non-empty one-dimensional array")
    if not np.isfinite(scores).all():
        raise ValueError("similarities must contain only finite values")
    count = len(scores)
    cfg = ConsensusConfig() if config is None else config
    if not isinstance(cfg, ConsensusConfig):
        raise TypeError("config must be a ConsensusConfig")

    pose_array: np.ndarray | None
    if poses is None:
        pose_array = None
    else:
        pose_array = np.asarray(poses, dtype=np.float64)
        if pose_array.shape != (count, 3):
            raise ValueError("poses must have shape (n_memories, 3)")

    if metadata is None:
        metadata = {}
    if not isinstance(metadata, Mapping):
        raise TypeError("metadata must be a mapping of per-memory arrays")
    models, model_key = _metadata_column(metadata, MODEL_KEYS, count)
    sources, source_key = _metadata_column(metadata, SOURCE_KEYS, count)
    lineages, lineage_key = _metadata_column(metadata, LINEAGE_KEYS, count)

    winner = int(np.argmax(scores))
    top_count = min(cfg.top_k, count)
    ranked = np.argsort(-scores, kind="stable")[:top_count]
    top_indices = tuple(int(index) for index in ranked)
    top_scores = tuple(float(scores[index]) for index in ranked)

    pose_support, distances = _pose_support(
        scores, pose_array, models, winner, cfg
    )
    lineage_support = _lineage_support(
        scores, pose_array, lineages, winner, cfg, distances
    )

    unavailable_reasons = tuple(
        reason
        for reason in (pose_support.reason, lineage_support.reason)
        if reason is not None
    )
    if pose_support.available and lineage_support.available:
        # Both means include the global winner.  Taking the weaker component
        # preserves the original score scale while preventing one evidence
        # family from compensating for a brittle spike in the other.
        consensus_score = float(min(pose_support.score, lineage_support.score))
        consensus_gap = float(scores[winner] - consensus_score)
        isolated_spike: bool | None = bool(
            consensus_gap >= cfg.isolated_spike_gap
        )
    else:
        consensus_score = None
        consensus_gap = None
        isolated_spike = None

    max_pose = (
        None
        if pose_array is None or not np.isfinite(pose_array[winner]).all()
        else tuple(float(value) for value in pose_array[winner])
    )
    return ConsensusResult(
        consensus_score=consensus_score,
        max_score=float(scores[winner]),
        max_index=winner,
        max_pose=max_pose,
        winner_model=(None if models is None or not models[winner]
                      else str(models[winner])),
        winner_source=(None if sources is None or not sources[winner]
                       else str(sources[winner])),
        winner_lineage=(None if lineages is None or not lineages[winner]
                        else str(lineages[winner])),
        topk_indices=top_indices,
        topk_scores=top_scores,
        topk_mean_score=float(np.mean(top_scores, dtype=np.float64)),
        topk_unique_models=_unique_nonempty(models, ranked),
        topk_unique_sources=_unique_nonempty(sources, ranked),
        topk_unique_lineages=_unique_nonempty(lineages, ranked),
        pose_support=pose_support,
        lineage_support=lineage_support,
        model_key=model_key,
        source_key=source_key,
        lineage_key=lineage_key,
        consensus_gap=consensus_gap,
        isolated_spike=isolated_spike,
        unavailable_reasons=unavailable_reasons,
    )
