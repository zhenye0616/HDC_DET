"""Demo-only barrel-tip projection from an annotated first-hand render pose.

This is an EXPLAINER, never a decision input. It reads the verdict that the
bank already made, independently chooses an auditable display pose when the
identity winner has only an estimated pose, and maps that pose's annotated
feature points onto the live silhouette. Nothing here can create, change, or
revoke a verdict, and every failure path withholds points rather than raising.

This is deliberately not an automatic keypoint detector and it is not accuracy
qualified.  The runtime exposes one projected ``barrel_tip`` marker so the
operator can inspect the pose-to-image geometry while the next, automatic
no-training approach is developed.  The full annotation sidecar remains an
offline artifact; the runtime never expands it into an all-point display.

Two facts from the 2026-08-16 exploratory evaluation shape the demo guardrails:

* Only features that break the silhouette's rotational symmetry can be placed.
  ``normalize_mask`` is translation- and scale-invariant but NOT rotation-
  invariant, so for a near-symmetric outline the bank happily scores a rolled
  memory and interior anchors land anywhere. Barrel-tip projection was the
  least unstable marker in that synthetic leave-one-out check, but it has not
  passed the required real-video benchmark. The packaged runtime sidecar is
  therefore compacted to this marker alone; the original 24-point annotation
  is generation provenance, not runtime payload.
* Local mask support is NOT a correctness signal -- it is anti-correlated with
  it (49% of "well supported" points were misplaced by >8 px), because interior
  anchors sit inside solid mask wherever you put them. Points are gated on
  rotational ambiguity instead, measured from the live mask alone.
"""

import hashlib
import json
import os
import weakref
from collections.abc import Mapping

import numpy as np
from PIL import Image

from hdc_det.hdc import CANON


DEFAULT_GATE = 0.60


def _env_gate():
    """A [0, 1] ambiguity threshold from the environment, else default."""
    try:
        value = float(os.environ.get("HDC_PART_GATE", DEFAULT_GATE))
    except (TypeError, ValueError):
        return DEFAULT_GATE
    return (value if np.isfinite(value) and 0.0 <= value <= 1.0
            else DEFAULT_GATE)


# Live-mask rotational self-similarity above which placement is untrustworthy.
# 0.60 from the leave-one-out sweep: below it median error is 2.04 canonical px,
# above it 16-24 px. Override per scenario without a rebuild.
GATE = _env_gate()


def _gate_value(gate):
    """Resolve a [0, 1] per-call gate; invalid explicit values fail closed."""
    try:
        value = GATE if gate is None else float(gate)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "part-point ambiguity gate must be within [0, 1]"
        ) from exc
    if not np.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError("part-point ambiguity gate must be within [0, 1]")
    return value

# Kill switch. HDC_PART_POINTS=0 stops the sidecar loading at all, so no
# record ever carries `part_points` -- the exact pre-overlay code path. The
# verdict is provably independent of this either way (see
# tests/test_partpoints_isolation.py); the switch exists so that can be
# confirmed on a live machine without editing code.
ENABLED = str(os.environ.get("HDC_PART_POINTS", "1")).strip().lower() \
    not in ("0", "false", "off", "no")

SCHEMA_VERSION = 1
_CACHE = {}

# The only mesh whose sidecar is provenance-pinned for this display path.
# Keep this deliberately separate from class/variant labels: those fields are
# known to be unsuitable provenance for the point overlay.
FIRST_HAND_MESH_ID = "t72_sketchfab_glb_a"
FIRST_HAND_RENDER_MANIFEST_SHA256 = (
    "6ba4e563364183212bbfb2df401523c47878b158bee5c2e7b0f64882167e5b6c"
)
FIRST_HAND_SIDECAR_SHA256 = (
    "29932cc44e41b29e1b7174c7b4bdf9bb0e8ed8e9b4258d7583d25a23145a6798"
)
_FIRST_HAND_METADATA = ("family", "pose_confidence", "mesh_id",
                        "source_group", "memory_id")

# A weak outer key prevents a long-running demo server from retaining old Bank
# instances after a bank switch.  The nested key includes the sidecar identity
# *and its complete pose-key set*, so changing a sidecar cannot reuse a stale
# candidate list.
_DISPLAY_POSE_CACHE = weakref.WeakKeyDictionary()


def _text(value):
    """Return a scalar metadata value as text without numpy's bytes repr."""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


def _as_pose(pose):
    """JSON-friendly finite three-angle pose, or ``None``."""
    if pose is None:
        return None
    try:
        values = [float(value) for value in pose]
    except (TypeError, ValueError):
        return None
    if len(values) != 3 or not np.isfinite(values).all():
        return None
    return values


def _as_optional_float(value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if np.isfinite(value) else None


def _as_optional_int(value):
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return None


def _selection(pose=None, source="none", pose_confidence=None,
               memory_index=None, score=None, margin=None, alias_count=None):
    """Build the fixed, verdict-free selector result shape."""
    return {
        "pose": _as_pose(pose),
        "source": source,
        "pose_confidence": pose_confidence,
        "memory_index": _as_optional_int(memory_index),
        "score": _as_optional_float(score),
        "margin": _as_optional_float(margin),
        "alias_count": _as_optional_int(alias_count),
    }


def _metadata_is_auditable(bank):
    """Whether a bank carries every row-wise field needed for the predicate."""
    metadata = getattr(bank, "metadata", None)
    poses = getattr(bank, "poses", None)
    if not isinstance(metadata, Mapping) or poses is None:
        return False
    try:
        count = len(poses)
    except TypeError:
        return False
    for key in _FIRST_HAND_METADATA:
        values = metadata.get(key)
        if values is None:
            return False
        values = np.asarray(values)
        if values.ndim != 1 or len(values) != count:
            return False
    return True


def _sidecar_cache_key(annotation):
    """Identity for a qualified sidecar, including its available exact poses."""
    if not isinstance(annotation, Mapping):
        return None
    poses = annotation.get("poses")
    if not isinstance(poses, Mapping):
        return None
    mesh_id = _text(annotation.get("mesh_id", ""))
    # The strict predicate is intentionally pinned to this mesh, not merely to
    # whichever model name a caller happened to supply in an annotation.
    if mesh_id != FIRST_HAND_MESH_ID:
        return None
    render_sha256 = _text(annotation.get("render_manifest_sha256", ""))
    source_sha256 = _text(annotation.get("_source_sha256", ""))
    if (render_sha256 != FIRST_HAND_RENDER_MANIFEST_SHA256
            or source_sha256 != FIRST_HAND_SIDECAR_SHA256):
        return None
    return (mesh_id, render_sha256, source_sha256,
            tuple(sorted(_text(key) for key in poses)))


def _qualifying_first_hand_indices(bank, annotation):
    """Indices satisfying the complete locked first-hand provenance predicate."""
    cache_key = _sidecar_cache_key(annotation)
    if cache_key is None or not _metadata_is_auditable(bank):
        return np.empty(0, dtype=np.intp)

    try:
        per_bank = _DISPLAY_POSE_CACHE.setdefault(bank, {})
    except TypeError:
        # Some minimal test doubles cannot be weakly referenced.  Correctness
        # matters more than caching for those short-lived objects.
        per_bank = None
    if per_bank is not None and cache_key in per_bank:
        return per_bank[cache_key]

    metadata = bank.metadata
    poses = np.asarray(bank.poses)
    pose_keys = set(cache_key[3])
    mesh = FIRST_HAND_MESH_ID
    required_group = f"render:{mesh}"
    required_prefix = required_group + ":"
    qualifying = []
    for index in range(len(poses)):
        # Do not add class_id or variant here.  They are deliberately excluded
        # from display provenance because they cannot attest to a mesh pose.
        if (_text(metadata["family"][index]) != "render"
                or _text(metadata["pose_confidence"][index]) != "known"
                or _text(metadata["mesh_id"][index]) != mesh
                or _text(metadata["source_group"][index]) != required_group
                or not _text(metadata["memory_id"][index]).startswith(
                    required_prefix)):
            continue
        try:
            key = pose_key(poses[index])
        except (TypeError, ValueError, OverflowError):
            continue
        if key in pose_keys:
            qualifying.append(index)
    result = np.asarray(qualifying, dtype=np.intp)
    if per_bank is not None:
        per_bank[cache_key] = result
    return result


def _alias_count(bank, index):
    metadata = getattr(bank, "metadata", {})
    if not isinstance(metadata, Mapping) or "alias_count" not in metadata:
        return None
    try:
        return _as_optional_int(metadata["alias_count"][index])
    except (IndexError, TypeError):
        return None


def select_display_pose(bank, mask, identity_pose, identity_index, annotation,
                        identity_score=None):
    """Return first-hand pose provenance for display, never an HDC decision.

    The identity row remains the bank's unrestricted top-1 result.  When it
    is not a provenance-pinned render pose, this helper independently selects the
    highest-scoring pinned first-hand row solely to place the demo marker.
    Missing or incomplete row metadata always fails closed; an unproven
    identity pose is never used as a compatibility fallback.
    """
    identity_pose = _as_pose(identity_pose)
    candidates = _qualifying_first_hand_indices(bank, annotation)

    try:
        identity_index = int(identity_index)
    except (TypeError, ValueError, OverflowError):
        identity_index = None

    if (identity_pose is not None and identity_index is not None
            and identity_index in candidates):
        return _selection(
            identity_pose, "identity_first_hand", "known", identity_index,
            identity_score, None, _alias_count(bank, identity_index))

    if len(candidates):
        score_vector = getattr(bank, "score_vector", None)
        if callable(score_vector):
            scores = score_vector(mask)
            if scores is not None:
                scores = np.asarray(scores, dtype=float)
                pose_count = len(getattr(bank, "poses", ()))
                if scores.ndim == 1 and len(scores) == pose_count:
                    candidate_scores = scores[candidates]
                    finite = np.isfinite(candidate_scores)
                    if finite.any():
                        # candidates are ascending. np.argmax therefore gives
                        # the lowest bank index for exact score ties.
                        finite_positions = np.flatnonzero(finite)
                        best_position = finite_positions[
                            int(np.argmax(candidate_scores[finite]))]
                        best_index = int(candidates[best_position])
                        best_score = float(candidate_scores[best_position])
                        other_scores = np.delete(
                            candidate_scores[finite],
                            np.flatnonzero(finite_positions == best_position),
                        )
                        margin = (best_score - float(np.max(other_scores))
                                  if len(other_scores) else None)
                        return _selection(
                            bank.poses[best_index], "best_first_hand", "known",
                            best_index, best_score, margin,
                            _alias_count(bank, best_index))

    return _selection()


def _explanation_base(selection, *, identity_pose=None):
    """Translate a selector result into the public part-point record shape."""
    selection = selection if isinstance(selection, Mapping) else {}
    return {
        # This contract is intentionally honest about what exists today: a
        # projected demo marker, not a real-video-qualified keypoint detector.
        "point_set": "barrel_tip",
        "experimental": False,
        "qualified": False,
        "accuracy_qualified": False,
        "decision_role": "display_only",
        "identity_pose": _as_pose(identity_pose),
        "display_pose": _as_pose(selection.get("pose")),
        "pose_source": selection.get("source", "none"),
        "pose_confidence": selection.get("pose_confidence"),
        "display_memory_index": _as_optional_int(selection.get("memory_index")),
        "display_score": _as_optional_float(selection.get("score")),
        "display_margin": _as_optional_float(selection.get("margin")),
        "alias_count": _as_optional_int(selection.get("alias_count")),
        "gate": None,
        "threshold": round(float(GATE), 4),
        "blocked": False,
        "points": [],
    }


def withheld_explanation(status, identity_pose=None):
    """Return a complete, JSON-safe abstention payload for the runtime."""
    result = _explanation_base(_selection(), identity_pose=identity_pose)
    result["status"] = str(status)
    return result


def place_explanation(mask, selection, annotation, gate=None):
    """Project the one runtime barrel-tip marker, with an explicit status."""
    result = _explanation_base(selection)
    if annotation is None:
        result["status"] = "annotation_missing"
        return result

    pose = result["display_pose"]
    if pose is None:
        result["status"] = "no_first_hand_pose"
        return result

    key = pose_key(pose)
    rows = annotation.get("poses", {}).get(key)
    if not isinstance(rows, Mapping):
        result.update(status="missing_pose_key", pose_key=key)
        return result

    geometry = canon_geometry(mask)
    if geometry is None:
        result.update(status="internal_error", pose_key=key)
        return result
    threshold = _gate_value(gate)
    ambiguity = self_similarity(mask, geometry)
    result.update(gate=round(float(ambiguity), 4),
                  threshold=round(float(threshold), 4),
                  blocked=bool(ambiguity >= threshold), pose_key=key)
    if result["blocked"]:
        result["status"] = "orientation_ambiguous"
        return result

    row = rows.get("barrel_tip")
    try:
        cx, cy, visible = float(row[0]), float(row[1]), int(row[2])
    except (TypeError, ValueError, IndexError):
        result["status"] = "missing_barrel_tip"
        return result
    if not visible:
        result["status"] = "missing_barrel_tip"
        return result

    height, width = np.asarray(mask).shape[:2]
    x, y = from_canonical((cx, cy), geometry)
    if not (np.isfinite(x) and np.isfinite(y)
            and 0.0 <= x < width and 0.0 <= y < height):
        result["status"] = "missing_barrel_tip"
        return result
    result["points"].append({
        "name": "barrel_tip",
        "part": "BARREL",
        "x": round(x, 1),
        "y": round(y, 1),
        "label": "BARREL TIP",
        "identified": True,
    })
    result["status"] = "placed"
    return result


def place_explanation_safe(mask, selection, annotation, gate=None):
    """Failure-contained explanation placement; never breaks a video frame."""
    try:
        return place_explanation(mask, selection, annotation, gate=gate)
    except ValueError:
        result = _explanation_base(selection)
        result["status"] = "invalid_gate"
        return result
    except Exception:                                    # pragma: no cover
        result = _explanation_base(selection)
        result["status"] = "internal_error"
        return result


def canon_geometry(mask):
    """The crop+resize+paste of ``normalize_mask`` expressed as an affine map.

    Returns ``None`` for an empty mask.
    """
    mask = np.asarray(mask, dtype=bool)
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return None
    y0, y1 = int(ys.min()), int(ys.max())
    x0, x1 = int(xs.min()), int(xs.max())
    h, w = y1 - y0 + 1, x1 - x0 + 1
    scale = CANON / max(h, w)
    nh, nw = max(1, round(h * scale)), max(1, round(w * scale))
    return {"x0": x0, "y0": y0, "w": w, "h": h, "nw": nw, "nh": nh,
            "ox": (CANON - nw) // 2, "oy": (CANON - nh) // 2}


def to_canonical(point, geometry):
    """Image-space point -> canonical 64x64 frame."""
    return ((point[0] - geometry["x0"]) * geometry["nw"] / geometry["w"]
            + geometry["ox"],
            (point[1] - geometry["y0"]) * geometry["nh"] / geometry["h"]
            + geometry["oy"])


def from_canonical(point, geometry):
    """Canonical 64x64 point -> image space."""
    return ((point[0] - geometry["ox"]) * geometry["w"] / geometry["nw"]
            + geometry["x0"],
            (point[1] - geometry["oy"]) * geometry["h"] / geometry["nh"]
            + geometry["y0"])


def canonical_image(mask, geometry):
    """The mask rendered into the canonical frame, as a PIL 'L' image."""
    crop = np.asarray(mask, dtype=bool)[
        geometry["y0"]:geometry["y0"] + geometry["h"],
        geometry["x0"]:geometry["x0"] + geometry["w"]]
    im = Image.fromarray((crop * np.uint8(255))).resize(
        (geometry["nw"], geometry["nh"]), Image.BILINEAR)
    canvas = Image.new("L", (CANON, CANON), 0)
    canvas.paste(im, (geometry["ox"], geometry["oy"]))
    return canvas


def self_similarity(mask, geometry=None):
    """How much the silhouette looks like itself when rotated, in [0, 1].

    High means the outline cannot pin its own in-plane orientation, so no
    silhouette-only method can place oriented features on it. Computed from the
    live mask alone -- no bank internals, no pose. Returns 0.0 for an empty
    mask, which reads as "unambiguous" but is moot: an empty mask places
    nothing anyway.
    """
    geometry = geometry or canon_geometry(mask)
    if geometry is None:
        return 0.0
    canvas = canonical_image(mask, geometry)
    base = np.asarray(canvas, dtype=np.float32) > 127
    best = 0.0
    for degrees in range(30, 360, 30):
        rotated = np.asarray(
            canvas.rotate(degrees, resample=Image.BILINEAR, fillcolor=0),
            dtype=np.float32) > 127
        union = (base | rotated).sum()
        if union:
            best = max(best, float((base & rotated).sum()) / float(union))
    return best


def pose_key(pose):
    """(yaw, pitch, roll) -> the sweep's canonical view filename."""
    yaw, pitch, roll = (int(round(float(v))) for v in pose)
    return f"y{yaw:03d}_p{pitch:+04d}_r{roll:03d}.png"


def load_annotation(path):
    """Load a baked annotation sidecar, or ``None`` if unusable."""
    if not path or not ENABLED:
        return None
    key = os.path.abspath(path)
    if key in _CACHE:
        return _CACHE[key]
    data = None
    try:
        with open(key, "rb") as handle:
            raw = handle.read()
        payload = json.loads(raw.decode("utf-8"))
        if int(payload.get("schema_version", 0)) == SCHEMA_VERSION \
                and int(payload.get("canon", 0)) == CANON \
                and isinstance(payload.get("poses"), dict):
            source_sha256 = hashlib.sha256(raw).hexdigest()
            if payload.get("mesh_id") == FIRST_HAND_MESH_ID:
                if (payload.get("render_manifest_sha256")
                        != FIRST_HAND_RENDER_MANIFEST_SHA256
                        or source_sha256 != FIRST_HAND_SIDECAR_SHA256):
                    payload = None
            if payload is not None:
                data = dict(payload)
                data["_source_sha256"] = source_sha256
    except (OSError, UnicodeError, ValueError, TypeError):
        data = None
    _CACHE[key] = data
    return data


def annotation_path_for_bank(bank_path):
    """`data/banks/t72_v1.npz` -> `data/annotations/t72_v1.points.json`."""
    if not bank_path:
        return None
    parent = os.path.dirname(os.path.abspath(bank_path))
    root = (os.path.dirname(parent)
            if os.path.basename(parent) == "banks" else parent)
    stem = os.path.splitext(os.path.basename(bank_path))[0]
    return os.path.join(root, "annotations", f"{stem}.points.json")
