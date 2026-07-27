"""Source-separated video-level decisions for the practical Shahed-family MVP.

This module deliberately sits above per-mask bank scoring.  It never changes a
frozen corpus and it never changes a bank score.  Instead it:

* applies an explicit, external family-tolerant label view;
* groups ordered mask observations into clips;
* confirms a clip only when enough observations exceed a locked threshold
  inside a short sliding window; and
* tunes that threshold/persistence rule on declared calibration source groups
  without consulting held-out groups.

The same :func:`temporal_decision` function is used by the runtime server, so
the research report and the video-job decision have one implementation.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


SCHEMA_VERSION = 1
VALID_LABELS = frozenset(("pos", "confuser"))
MATCH_VERDICTS = frozenset(("MATCH_STRICT", "MATCH_LOOSE"))


class VideoGoalError(ValueError):
    """Raised when a video-goal evaluation is ambiguous or unbound."""


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _text(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text or text.lower() in {"none", "null", "nan"}:
        return None
    return text


def _truthy(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "y", "on"}


def _frame_key(query: Mapping[str, Any], ordinal: int) -> tuple[int, int]:
    for field in ("frame", "row"):
        value = _text(query.get(field))
        if value is None:
            continue
        try:
            return int(float(value)), ordinal
        except ValueError:
            continue
    return ordinal, ordinal


@dataclass(frozen=True)
class TemporalRule:
    threshold: float
    window_observations: int
    min_hits: int

    def __post_init__(self) -> None:
        if not math.isfinite(float(self.threshold)):
            raise VideoGoalError("temporal threshold must be finite")
        if int(self.window_observations) < 1:
            raise VideoGoalError("window_observations must be positive")
        if int(self.min_hits) < 1:
            raise VideoGoalError("min_hits must be positive")
        if int(self.min_hits) > int(self.window_observations):
            raise VideoGoalError("min_hits cannot exceed window_observations")


def temporal_decision(
    observations: Sequence[Mapping[str, Any]], rule: TemporalRule
) -> dict[str, Any]:
    """Confirm a sequence when ``min_hits`` occur in one sliding window.

    Missing or non-finite scores are ordinary misses.  A short sequence is
    still evaluated when it contains at least ``min_hits`` observations; the
    caller decides whether the clip has enough observations for a primary
    video-level claim.
    """

    hits: list[bool] = []
    scores: list[float | None] = []
    for observation in observations:
        raw = observation.get("score")
        try:
            score = None if raw is None else float(raw)
        except (TypeError, ValueError):
            score = None
        if score is not None and not math.isfinite(score):
            score = None
        scores.append(score)
        hits.append(score is not None and score >= rule.threshold)

    n = len(hits)
    effective_window = min(rule.window_observations, n)
    confirmed = False
    first_window: dict[str, int] | None = None
    best_window: dict[str, int] | None = None
    pooled_score: float | None = None
    max_hits = 0
    if n >= rule.min_hits:
        for start in range(0, n - effective_window + 1):
            window_scores = [
                score
                for score in scores[start : start + effective_window]
                if score is not None
            ]
            count = sum(hits[start : start + effective_window])
            max_hits = max(max_hits, count)
            if len(window_scores) >= rule.min_hits:
                kth_score = sorted(window_scores, reverse=True)[rule.min_hits - 1]
                if pooled_score is None or kth_score > pooled_score:
                    pooled_score = kth_score
                    best_window = {
                        "start_observation": start,
                        "end_observation": start + effective_window - 1,
                        "support_rank": rule.min_hits,
                    }
            if not confirmed and count >= rule.min_hits:
                confirmed = True
                first_window = {
                    "start_observation": start,
                    "end_observation": start + effective_window - 1,
                    "hits": count,
                }

    finite_scores = [score for score in scores if score is not None]
    return {
        "confirmed": confirmed,
        "observation_count": n,
        "scored_observation_count": len(finite_scores),
        "hit_count": sum(hits),
        "hit_observation_indices": [
            index for index, hit in enumerate(hits) if hit
        ],
        "max_hits_in_window": max_hits,
        "pooled_score": pooled_score,
        "verdict": "MATCH_FAMILY" if confirmed else "NO_STABLE_MATCH",
        "first_confirmation_window": first_window,
        "best_window": best_window,
        "max_score": max(finite_scores) if finite_scores else None,
        "mean_score": (
            sum(finite_scores) / len(finite_scores) if finite_scores else None
        ),
        "rule": asdict(rule),
    }


def tracked_identity_decision(
    observations: Sequence[Mapping[str, Any]], rule: TemporalRule
) -> dict[str, Any]:
    """Latch an HDC identity while SAM keeps the same object track alive.

    Confirmation requires ``rule.min_hits`` *consecutive* per-frame HDC
    matches at ``rule.threshold``.  After that point, a weak HDC recheck does
    not erase the identity: every later observation with the same SAM object
    id and a live mask remains confirmed.  A missing mask is reported as
    track loss, not as an identity rejection; if the same SAM object id
    resumes, its latched identity resumes with it.

    This is deliberately separate from :func:`temporal_decision`, which is
    the source-held-out clip qualification rule and retains its quality gates.
    """

    required = int(rule.min_hits)
    streak = 0
    max_streak = 0
    streak_track_id: Any = None
    confirmed_track_id: Any = None
    confirmation_index: int | None = None
    confirmation_source_index: int | None = None
    tracked_indices: list[int] = []
    hit_indices: list[int] = []
    confirmed_indices: list[int] = []
    recheck_miss_indices: list[int] = []
    track_lost_indices: list[int] = []

    for index, observation in enumerate(observations):
        bbox = observation.get("bbox")
        explicit_alive = observation.get("track_alive")
        if explicit_alive is None:
            alive = (
                isinstance(bbox, (list, tuple))
                and len(bbox) == 4
                and float(bbox[2]) > 0
                and float(bbox[3]) > 0
            )
        else:
            alive = bool(explicit_alive)
        track_id = observation.get("track_id", 1)
        if alive:
            tracked_indices.append(index)

        raw_score = observation.get("score")
        try:
            score = None if raw_score is None else float(raw_score)
        except (TypeError, ValueError):
            score = None
        hit = (
            alive
            and score is not None
            and math.isfinite(score)
            and score >= float(rule.threshold)
            and observation.get("verdict") in MATCH_VERDICTS
        )
        if hit:
            hit_indices.append(index)

        if hit:
            if track_id == streak_track_id:
                streak += 1
            else:
                streak_track_id = track_id
                streak = 1
            max_streak = max(max_streak, streak)
        else:
            streak = 0
            streak_track_id = None

        if confirmation_index is None and streak >= required:
            confirmed_track_id = track_id
            confirmation_index = index
            raw_source_index = observation.get("index", index)
            try:
                confirmation_source_index = int(raw_source_index)
            except (TypeError, ValueError):
                confirmation_source_index = index

        if confirmation_index is not None and index >= confirmation_index:
            if alive and track_id == confirmed_track_id:
                confirmed_indices.append(index)
                if not hit:
                    recheck_miss_indices.append(index)
            elif not alive:
                track_lost_indices.append(index)

    current_confirmed = bool(
        confirmed_indices and confirmed_indices[-1] == len(observations) - 1
    )
    return {
        "confirmed": confirmation_index is not None,
        "latched": confirmation_index is not None,
        "currently_confirmed": current_confirmed,
        "verdict": (
            "TRACK_CONFIRMED"
            if confirmation_index is not None
            else "TRACK_UNCONFIRMED"
        ),
        "threshold": float(rule.threshold),
        "required_consecutive_hits": required,
        "max_consecutive_hits": max_streak,
        "track_id": confirmed_track_id,
        "confirmation_observation_index": confirmation_index,
        "confirmation_source_index": confirmation_source_index,
        "tracked_observation_indices": tracked_indices,
        "hit_observation_indices": hit_indices,
        "confirmed_observation_indices": confirmed_indices,
        "post_confirmation_recheck_miss_indices": recheck_miss_indices,
        "post_confirmation_track_lost_indices": track_lost_indices,
        "continuity_source": "sam2_object_id",
    }


def load_label_overrides(path: str | Path) -> dict[str, dict[str, str]]:
    """Load an auditable ``clip_id,label,reason`` family-label view."""

    overrides: dict[str, dict[str, str]] = {}
    with open(path, newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        missing = {"clip_id", "label", "reason"} - set(reader.fieldnames or [])
        if missing:
            raise VideoGoalError(
                "family label overrides missing columns: "
                + ", ".join(sorted(missing))
            )
        for line_no, row in enumerate(reader, start=2):
            clip_id = _text(row.get("clip_id"))
            if clip_id is None or clip_id.startswith("#"):
                continue
            label = (_text(row.get("label")) or "").lower()
            reason = _text(row.get("reason"))
            if label not in VALID_LABELS:
                raise VideoGoalError(
                    f"invalid family label {label!r} on line {line_no}"
                )
            if reason is None:
                raise VideoGoalError(
                    f"family label override {clip_id!r} has no reason"
                )
            prior = overrides.get(clip_id)
            if prior is not None and prior["label"] != label:
                raise VideoGoalError(
                    f"conflicting family labels for clip {clip_id!r}"
                )
            overrides[clip_id] = {"label": label, "reason": reason}
    if not overrides:
        raise VideoGoalError("family label override file is empty")
    return overrides


def apply_label_overrides(
    queries: Sequence[Mapping[str, Any]],
    overrides: Mapping[str, Mapping[str, str]],
) -> list[dict[str, Any]]:
    """Return a relabeled copy while retaining the exact-type label."""

    seen: set[str] = set()
    result: list[dict[str, Any]] = []
    for original in queries:
        query = dict(original)
        clip_id = _text(query.get("clip_id"))
        if clip_id is None:
            raise VideoGoalError("query is missing clip_id")
        original_label = (_text(query.get("label")) or "").lower()
        if original_label not in VALID_LABELS:
            raise VideoGoalError(
                f"query {clip_id!r} has invalid label {original_label!r}"
            )
        query.setdefault("exact_type_label", original_label)
        override = overrides.get(clip_id)
        if override is not None:
            seen.add(clip_id)
            query["label"] = override["label"]
            query["family_label_override_reason"] = override["reason"]
        else:
            query["family_label_override_reason"] = None
        result.append(query)
    unmatched = sorted(set(overrides) - seen)
    if unmatched:
        raise VideoGoalError(
            "family label overrides matched no query clips: "
            + ", ".join(unmatched)
        )
    return result


def summarize_clips(
    queries: Sequence[Mapping[str, Any]],
    rule: TemporalRule,
    *,
    source_groups: Iterable[str],
    min_observations: int,
    min_bbox_longest_side: int | None = None,
    min_largest_component_fraction: float | None = None,
) -> dict[str, Any]:
    """Aggregate ordered query observations into independent clip decisions.

    Quality failures remain timeline misses instead of being deleted.  This is
    important for persistence: two good masks separated by unusable masks must
    not become adjacent merely because the unusable rows were filtered out.
    """

    requested_groups = {str(value).strip().casefold() for value in source_groups}
    grouped: dict[str, list[tuple[int, Mapping[str, Any]]]] = defaultdict(list)
    for ordinal, query in enumerate(queries):
        group = _text(query.get("source_group"))
        if group is None or group.casefold() not in requested_groups:
            continue
        clip_id = _text(query.get("clip_id"))
        if clip_id is None:
            raise VideoGoalError("primary query is missing clip_id")
        grouped[clip_id].append((ordinal, query))

    clips: list[dict[str, Any]] = []
    for clip_id in sorted(grouped):
        ordered_pairs = sorted(
            grouped[clip_id], key=lambda pair: _frame_key(pair[1], pair[0])
        )
        ordered = [query for _, query in ordered_pairs]
        labels = {str(query.get("label", "")).lower() for query in ordered}
        groups = {_text(query.get("source_group")) for query in ordered}
        if len(labels) != 1 or not labels <= VALID_LABELS:
            raise VideoGoalError(f"clip {clip_id!r} has inconsistent labels")
        if len(groups) != 1 or None in groups:
            raise VideoGoalError(
                f"clip {clip_id!r} has inconsistent source groups"
            )
        temporal_rows: list[dict[str, Any]] = []
        usable_count = 0
        quality_miss_count = 0
        for query in ordered:
            reasons: list[str] = []
            if not _truthy(query.get("primary", True)):
                raw_reasons = query.get("primary_exclusion_reasons")
                if isinstance(raw_reasons, list) and raw_reasons:
                    reasons.extend(str(value) for value in raw_reasons)
                else:
                    reasons.append("not_primary")
            quality = query.get("quality")
            if min_bbox_longest_side is not None:
                raw_longest = (
                    quality.get("bbox_longest_side")
                    if isinstance(quality, Mapping)
                    else query.get("quality_bbox_longest_side")
                )
                try:
                    longest = float(raw_longest)
                except (TypeError, ValueError):
                    longest = -1.0
                if longest < int(min_bbox_longest_side):
                    reasons.append("below_min_bbox_longest_side")
            if min_largest_component_fraction is not None:
                raw_fraction = (
                    quality.get("largest_component_fraction")
                    if isinstance(quality, Mapping)
                    else query.get("quality_largest_component_fraction")
                )
                try:
                    fraction = float(raw_fraction)
                except (TypeError, ValueError):
                    fraction = -1.0
                if fraction < float(min_largest_component_fraction):
                    reasons.append("fragmented")
            usable = not reasons
            usable_count += int(usable)
            quality_miss_count += int(not usable)
            temporal_row = dict(query)
            temporal_row["temporal_usable"] = usable
            temporal_row["temporal_quality_reasons"] = sorted(set(reasons))
            if not usable:
                temporal_row["score"] = None
            temporal_rows.append(temporal_row)

        decision = temporal_decision(temporal_rows, rule)
        eligible = usable_count >= int(min_observations)
        confirmed_before_eligibility = bool(decision["confirmed"])
        if not eligible:
            decision["confirmed"] = False
            decision["verdict"] = "INSUFFICIENT_EVIDENCE"
        label = next(iter(labels))
        confirmed = bool(decision["confirmed"])
        clips.append(
            {
                "clip_id": clip_id,
                "source_group": next(iter(groups)),
                "label": label,
                "eligible": eligible,
                "usable_observation_count": usable_count,
                "quality_miss_observation_count": quality_miss_count,
                "confirmation_before_eligibility_gate": (
                    confirmed_before_eligibility
                ),
                "ineligible_reason": (
                    None if eligible else "insufficient_usable_observations"
                ),
                "correct": eligible and (confirmed == (label == "pos")),
                **decision,
            }
        )

    eligible = [clip for clip in clips if clip["eligible"]]
    positives = [clip for clip in eligible if clip["label"] == "pos"]
    negatives = [clip for clip in eligible if clip["label"] == "confuser"]
    detected_positive_groups = sorted(
        {
            str(clip["source_group"])
            for clip in positives
            if clip["confirmed"]
        }
    )
    confirmed_negative_groups = sorted(
        {
            str(clip["source_group"])
            for clip in negatives
            if clip["confirmed"]
        }
    )
    return {
        "rule": asdict(rule),
        "requested_source_groups": sorted(requested_groups),
        "min_observations": int(min_observations),
        "min_bbox_longest_side": (
            None
            if min_bbox_longest_side is None
            else int(min_bbox_longest_side)
        ),
        "min_largest_component_fraction": (
            None
            if min_largest_component_fraction is None
            else float(min_largest_component_fraction)
        ),
        "clip_count": len(clips),
        "eligible_clip_count": len(eligible),
        "ineligible_clip_count": len(clips) - len(eligible),
        "positive_clip_count": len(positives),
        "detected_positive_clip_count": sum(
            bool(clip["confirmed"]) for clip in positives
        ),
        "negative_clip_count": len(negatives),
        "confirmed_negative_clip_count": sum(
            bool(clip["confirmed"]) for clip in negatives
        ),
        "detected_positive_source_groups": detected_positive_groups,
        "confirmed_negative_source_groups": confirmed_negative_groups,
        "clips": clips,
    }


def threshold_grid(spec: Mapping[str, Any]) -> list[float]:
    """Expand a decimal grid without accumulating a caller-visible drift."""

    try:
        low = float(spec["min"])
        high = float(spec["max"])
        step = float(spec["step"])
    except (KeyError, TypeError, ValueError) as exc:
        raise VideoGoalError("invalid threshold_grid specification") from exc
    if not all(math.isfinite(value) for value in (low, high, step)):
        raise VideoGoalError("threshold grid values must be finite")
    if step <= 0 or high < low:
        raise VideoGoalError("threshold grid requires min <= max and step > 0")
    count = int(math.floor((high - low) / step + 1e-9)) + 1
    values = [round(low + index * step, 10) for index in range(count)]
    if not values or values[-1] > high + 1e-9:
        raise VideoGoalError("threshold grid expansion failed")
    return values


def persistence_grid(specs: Sequence[Mapping[str, Any]]) -> list[tuple[int, int]]:
    rules: list[tuple[int, int]] = []
    for spec in specs:
        try:
            window = int(spec["window_observations"])
            hits = int(spec["min_hits"])
        except (KeyError, TypeError, ValueError) as exc:
            raise VideoGoalError("invalid persistence rule") from exc
        TemporalRule(0.0, window, hits)
        pair = (window, hits)
        if pair not in rules:
            rules.append(pair)
    if not rules:
        raise VideoGoalError("persistence grid is empty")
    return rules


def tune_temporal_rule(
    queries: Sequence[Mapping[str, Any]],
    *,
    calibration_source_groups: Iterable[str],
    thresholds: Sequence[float],
    persistence_rules: Sequence[tuple[int, int]],
    min_observations: int,
    min_bbox_longest_side: int | None,
    min_largest_component_fraction: float | None,
    max_confirmed_negative_clips: int,
) -> dict[str, Any]:
    """Choose a rule using calibration groups only.

    Feasible rules (within the false-video budget) are always preferred.
    Within that set, maximize detected positive clips, then source groups,
    then prefer the higher threshold and stronger persistence.
    """

    candidates: list[tuple[TemporalRule, dict[str, Any]]] = []
    for threshold in thresholds:
        for window, hits in persistence_rules:
            rule = TemporalRule(float(threshold), int(window), int(hits))
            summary = summarize_clips(
                queries,
                rule,
                source_groups=calibration_source_groups,
                min_observations=min_observations,
                min_bbox_longest_side=min_bbox_longest_side,
                min_largest_component_fraction=(
                    min_largest_component_fraction
                ),
            )
            candidates.append((rule, summary))
    if not candidates:
        raise VideoGoalError("temporal calibration produced no candidates")
    if not any(summary["positive_clip_count"] for _, summary in candidates):
        raise VideoGoalError("calibration split has no eligible positive clips")
    if not any(summary["negative_clip_count"] for _, summary in candidates):
        raise VideoGoalError("calibration split has no eligible negative clips")

    feasible = [
        item
        for item in candidates
        if item[1]["confirmed_negative_clip_count"]
        <= int(max_confirmed_negative_clips)
    ]
    pool = feasible or candidates

    def rank(item: tuple[TemporalRule, Mapping[str, Any]]) -> tuple[Any, ...]:
        rule, summary = item
        return (
            -int(summary["confirmed_negative_clip_count"]),
            int(summary["detected_positive_clip_count"]),
            len(summary["detected_positive_source_groups"]),
            float(rule.threshold),
            int(rule.min_hits),
            -int(rule.window_observations),
        )

    selected_rule, selected_summary = max(pool, key=rank)
    return {
        "rule": asdict(selected_rule),
        "feasible_rule_found": bool(feasible),
        "searched_rule_count": len(candidates),
        "max_confirmed_negative_clips": int(max_confirmed_negative_clips),
        "calibration": selected_summary,
    }


def load_report(path: str | Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as handle:
        report = json.load(handle)
    if not isinstance(report, Mapping) or not isinstance(report.get("queries"), list):
        raise VideoGoalError(f"query report has no queries list: {path}")
    return dict(report)


def verify_report_binding(
    report: Mapping[str, Any],
    *,
    report_path: str | Path,
    bank_path: str | Path,
    corpus_manifest_path: str | Path,
) -> dict[str, str]:
    """Bind a reusable per-mask report to its exact bank and corpus bytes."""

    artifacts = report.get("artifacts")
    if not isinstance(artifacts, Mapping):
        raise VideoGoalError(f"report has no artifact bindings: {report_path}")
    bank_artifact = artifacts.get("bank")
    corpus_artifact = artifacts.get("corpus_manifest")
    if not isinstance(bank_artifact, Mapping) or not isinstance(
        corpus_artifact, Mapping
    ):
        raise VideoGoalError(f"report artifact binding is incomplete: {report_path}")
    bank_sha = sha256_file(bank_path)
    corpus_sha = sha256_file(corpus_manifest_path)
    if bank_artifact.get("sha256") != bank_sha:
        raise VideoGoalError(f"report bank hash mismatch: {report_path}")
    if corpus_artifact.get("sha256") != corpus_sha:
        raise VideoGoalError(f"report corpus hash mismatch: {report_path}")
    config = report.get("config")
    if not isinstance(config, Mapping) or config.get("qualified_only") is not True:
        raise VideoGoalError(
            f"video goal requires a quality-qualified query report: {report_path}"
        )
    return {
        "report_sha256": sha256_file(report_path),
        "bank_sha256": bank_sha,
        "corpus_manifest_sha256": corpus_sha,
    }


def verify_report_corpus_coverage(
    report: Mapping[str, Any], *, corpus_manifest_path: str | Path
) -> dict[str, int]:
    """Require one exact report query for every frozen manifest row."""

    fields = (
        "mask_path",
        "mask_sha256",
        "clip_id",
        "source_group",
        "frame",
        "label",
    )

    def identity(row: Mapping[str, Any], *, report_row: bool) -> tuple[str, ...]:
        label = (
            row.get("original_label") or row.get("label")
            if report_row
            else row.get("label")
        )
        values = {
            "mask_path": row.get("mask_path"),
            "mask_sha256": row.get("mask_sha256"),
            "clip_id": row.get("clip_id"),
            "source_group": row.get("source_group") or row.get("group"),
            "frame": row.get("frame"),
            "label": label,
        }
        return tuple(str(values[field]).strip() for field in fields)

    expected: list[tuple[str, ...]] = []
    with open(corpus_manifest_path, newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        missing = set(fields) - set(reader.fieldnames or [])
        if missing:
            raise VideoGoalError(
                "corpus manifest missing identity fields: "
                + ", ".join(sorted(missing))
            )
        expected = [identity(row, report_row=False) for row in reader]
    actual = [identity(row, report_row=True) for row in report.get("queries", [])]
    if len(expected) != len(set(expected)):
        raise VideoGoalError("corpus manifest has duplicate query identities")
    if len(actual) != len(set(actual)):
        raise VideoGoalError("query report has duplicate query identities")
    missing_rows = sorted(set(expected) - set(actual))
    extra_rows = sorted(set(actual) - set(expected))
    if missing_rows or extra_rows:
        raise VideoGoalError(
            "query report does not exactly cover frozen corpus: "
            f"missing={len(missing_rows)}, extra={len(extra_rows)}"
        )
    return {"manifest_row_count": len(expected), "query_row_count": len(actual)}


def runtime_video_decision(
    observations: Sequence[Mapping[str, Any]],
    rule: TemporalRule,
    *,
    min_video_observations: int,
    min_bbox_longest_side: int,
    min_largest_component_fraction: float,
) -> dict[str, Any]:
    """Apply the promoted evaluator contract to live per-frame records."""

    temporal_rows: list[dict[str, Any]] = []
    usable_indices: list[int] = []
    quality_miss_indices: list[int] = []
    for index, observation in enumerate(observations):
        row = dict(observation)
        quality = row.get("quality")
        bbox = row.get("bbox")
        if isinstance(quality, Mapping):
            longest_raw = quality.get("bbox_longest_side")
            fraction_raw = quality.get("largest_component_fraction")
        else:
            longest_raw = (
                max(float(bbox[2]), float(bbox[3]))
                if isinstance(bbox, (list, tuple)) and len(bbox) == 4
                else -1.0
            )
            fraction_raw = -1.0
        try:
            longest = float(longest_raw)
            fraction = float(fraction_raw)
        except (TypeError, ValueError):
            longest, fraction = -1.0, -1.0
        usable = (
            row.get("score") is not None
            and longest >= int(min_bbox_longest_side)
            and fraction >= float(min_largest_component_fraction)
        )
        if usable:
            usable_indices.append(index)
        else:
            quality_miss_indices.append(index)
            row["score"] = None
        temporal_rows.append(row)

    decision = temporal_decision(temporal_rows, rule)
    eligible = len(usable_indices) >= int(min_video_observations)
    decision.update(
        {
            "eligible": eligible,
            "usable_observation_count": len(usable_indices),
            "usable_observation_indices": usable_indices,
            "quality_miss_observation_indices": quality_miss_indices,
            "min_video_observations": int(min_video_observations),
            "quality_policy": {
                "min_bbox_longest_side": int(min_bbox_longest_side),
                "min_largest_component_fraction": float(
                    min_largest_component_fraction
                ),
            },
        }
    )
    decision["confirmation_before_eligibility_gate"] = bool(
        decision["confirmed"]
    )
    if not eligible:
        decision["confirmed"] = False
        decision["verdict"] = "INSUFFICIENT_EVIDENCE"
    decision["track_confirmation"] = tracked_identity_decision(
        observations, rule
    )
    return decision


def enforce_runtime_rule_gate(
    decision: dict[str, Any], *, runtime_ready: bool
) -> dict[str, Any]:
    """Prevent fallback rules from presenting a confirmed runtime result.

    The decision is updated in place so API and CLI callers cannot diverge on
    the nested same-track confirmation state.
    """
    decision["confirmation_before_runtime_rule_gate"] = bool(
        decision.get("confirmed")
    )
    if runtime_ready:
        return decision

    decision["confirmed"] = False
    decision["verdict"] = "RUNTIME_RULE_NOT_LOCKED"
    track_confirmation = decision.get("track_confirmation")
    if isinstance(track_confirmation, dict):
        track_confirmation["confirmation_before_runtime_rule_gate"] = bool(
            track_confirmation.get("confirmed")
        )
        track_confirmation["confirmed"] = False
        track_confirmation["latched"] = False
        track_confirmation["currently_confirmed"] = False
        track_confirmation["verdict"] = "RUNTIME_RULE_NOT_LOCKED"
        track_confirmation["confirmed_observation_indices"] = []
    return decision


def load_runtime_rule(
    path: str | Path | None,
    *,
    fallback_threshold: float,
    fallback_window: int = 5,
    fallback_min_hits: int = 3,
    bank_path: str | Path | None = None,
) -> tuple[TemporalRule, dict[str, Any]]:
    """Load the promoted runtime rule, or a clearly marked safe fallback."""

    if path is None or not Path(path).is_file():
        rule = TemporalRule(
            float(fallback_threshold), int(fallback_window), int(fallback_min_hits)
        )
        return rule, {
            "source": "fallback",
            "path": None,
            "sha256": None,
            "runtime_ready": False,
            "min_video_observations": int(fallback_window),
            "min_bbox_longest_side": 16,
            "min_largest_component_fraction": 0.9,
        }
    with open(path, encoding="utf-8") as handle:
        payload = json.load(handle)
    raw_rule = payload.get("rule") if isinstance(payload, Mapping) else None
    if not isinstance(raw_rule, Mapping):
        raise VideoGoalError(f"runtime rule has no rule object: {path}")
    if payload.get("kind") != "shahed_family_video_runtime_rule":
        raise VideoGoalError(f"runtime rule has unexpected kind: {path}")
    if int(payload.get("schema_version", -1)) != SCHEMA_VERSION:
        raise VideoGoalError(f"runtime rule has unsupported schema: {path}")
    rule = TemporalRule(
        float(raw_rule["threshold"]),
        int(raw_rule["window_observations"]),
        int(raw_rule["min_hits"]),
    )
    expected_bank_sha = _text(payload.get("bank_sha256"))
    if expected_bank_sha is None:
        raise VideoGoalError(f"runtime rule has no bank_sha256: {path}")
    actual_bank_sha = None
    if bank_path is not None:
        actual_bank_sha = sha256_file(bank_path)
        if actual_bank_sha != expected_bank_sha:
            raise VideoGoalError(
                "runtime rule bank hash mismatch: "
                f"expected {expected_bank_sha}, got {actual_bank_sha}"
            )
    quality = payload.get("quality")
    if not isinstance(quality, Mapping):
        raise VideoGoalError(f"runtime rule has no quality policy: {path}")
    min_video_observations = int(payload.get("min_video_observations", 0))
    min_bbox_longest_side = int(quality.get("min_bbox_longest_side", 0))
    min_largest_component_fraction = float(
        quality.get("min_largest_component_fraction", -1.0)
    )
    if min_video_observations < 1 or min_bbox_longest_side < 1:
        raise VideoGoalError(f"runtime rule has invalid observation policy: {path}")
    if not 0.0 <= min_largest_component_fraction <= 1.0:
        raise VideoGoalError(f"runtime rule has invalid quality policy: {path}")
    return rule, {
        "source": "locked_file",
        "path": str(Path(path).resolve()),
        "sha256": sha256_file(path),
        "goal_id": payload.get("goal_id"),
        "candidate_id": payload.get("candidate_id"),
        "bank_sha256": payload.get("bank_sha256"),
        "bank_sha256_actual": actual_bank_sha,
        "runtime_ready": True,
        "min_video_observations": min_video_observations,
        "min_bbox_longest_side": min_bbox_longest_side,
        "min_largest_component_fraction": min_largest_component_fraction,
        "sampling_fps": payload.get("sampling_fps"),
    }


__all__ = [
    "SCHEMA_VERSION",
    "TemporalRule",
    "VideoGoalError",
    "apply_label_overrides",
    "load_label_overrides",
    "load_report",
    "load_runtime_rule",
    "persistence_grid",
    "sha256_file",
    "summarize_clips",
    "runtime_video_decision",
    "temporal_decision",
    "threshold_grid",
    "tune_temporal_rule",
    "verify_report_binding",
    "verify_report_corpus_coverage",
]
