"""HTTP backend for the SILHOUETTE-MATCH web console.

Single runtime path after seed selection:
  video frames -> one seed box -> SAM2 propagation -> HDC silhouette matching
  -> locked video decision + same-track identity confirmation latch

Drone auto mode verifies up to three motion proposals through that same
SAM/HDC path. Tank auto mode uses a confidence-gated OWLv2 semantic box.
Manual mode runs the supplied box once for either target preset.

Run:  uv run python server.py        (serves on http://127.0.0.1:7799)
Then open "Drone Detection Console.dc.html" and upload a video.

Endpoints
  GET  /api/state                 -> device + bank metadata
  POST /api/video/jobs            -> motion-guided SAM2 video job
  GET  /api/video/jobs/{id}/progress?after=N -> live frame-result deltas
"""
import copy
import math
import os
import queue
import shutil
import json
import tempfile
import threading
import time
import uuid
from collections.abc import Mapping

from fastapi import FastAPI, UploadFile, Form, File, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image

from hdc_det import paths

HERE = os.path.dirname(os.path.abspath(__file__))
CONSOLE = paths.CONSOLE_DIR

from hdc_det import bank_registry, partpoints
from hdc_det.hdc import Bank, STRICT_THRESHOLD, LOOSE_THRESHOLD
from hdc_det.annotate import render_frame
from hdc_det.autoselect import select_seed_candidate
from hdc_det.framesource import (frames_from_dir, frames_from_video, sampled_indices,
                         resized_shape, sorted_image_paths, video_info)
from hdc_det.pipeline import (
    build_video_predictor,
    segment_and_match,
    video_predictor_config,
)
from hdc_det.seedbox import propose_seed_box
from hdc_det.semantic_seed import (
    TANK_SCORE_THRESHOLD,
    propose_tank_seed,
)
from hdc_det.runtime_device import pick_device
from hdc_det.trackio import serialize_frame
from hdc_det.video_goal import (
    enforce_runtime_rule_gate,
    load_runtime_rule,
    runtime_video_decision,
)

DEVICE = pick_device()
GEN_LOCK = threading.Lock()
# Bank/rule activation is independent from the long-running SAM generation
# lock.  Job admission takes this short lock only long enough to snapshot the
# exact runtime identity it will use.
RUNTIME_LOCK = threading.Lock()
# Snapshot the model settings once at server boot. Jobs retain their own copy
# so live progress and the final run always describe the predictor that was
# actually used, even if the process environment is changed before restart.
MODEL_CONFIG = video_predictor_config()
TARGET_PRESETS = ("drone", "tank")
TARGET_PRESET_BANK_PATHS = {
    "drone": paths.resolve_bank_path(
        os.environ.get("HDC_DET_DRONE_BANK")
    ),
    "tank": paths.resolve_bank_path(
        os.environ.get("HDC_DET_TANK_BANK", "t72_v1")
    ),
}
_TARGET_RUNTIME_CACHE = {}


def _load_bank_runtime(bank_path):
    """(bank, rule, rule_provenance) for one bank path.

    HDC_VIDEO_RULE_PATH only overrides the rule for the bank the server
    booted with; an activated bank always binds its own sibling rule.
    """
    bank = Bank.load(bank_path)
    rule_path = paths.video_rule_path_for_bank(bank_path)
    if os.path.abspath(bank_path) == os.path.abspath(paths.BANK_PATH):
        rule_path = os.environ.get("HDC_VIDEO_RULE_PATH", rule_path)
    rule, provenance = load_runtime_rule(
        rule_path,
        fallback_threshold=LOOSE_THRESHOLD,
        bank_path=bank_path,
    )
    return bank, rule, provenance


ACTIVE_BANK_PATH = paths.BANK_PATH
print(f"[server] loading bank (device={DEVICE}) ...")
if os.environ.get("HDC_DET_LIGHT_IMPORT") == "1":
    BANK = None
    VIDEO_RULE, VIDEO_RULE_PROVENANCE = load_runtime_rule(
        None, fallback_threshold=LOOSE_THRESHOLD)
else:
    BANK, VIDEO_RULE, VIDEO_RULE_PROVENANCE = _load_bank_runtime(
        ACTIVE_BANK_PATH)
print("[server] ready -> http://127.0.0.1:7799")


def _coerce_target_preset(value):
    """Validate the deliberately small public target routing contract."""
    if value is None or value == "":
        return "drone"
    preset = str(value).strip()
    if preset not in TARGET_PRESETS:
        raise ValueError("target_preset must be exactly 'drone' or 'tank'")
    return preset


def _runtime_for_target_preset_locked(target_preset):
    """Return the bank/rule bound to a preset while RUNTIME_LOCK is held.

    Preset inference never consults whichever bank happens to be active in
    the bank-inspection UI.  This prevents a tank seed from being scored by a
    drone bank (and vice versa).  Tests use light import and inject the bank
    object directly, while retaining the production bank path in provenance.
    """
    bank_path = os.path.abspath(TARGET_PRESET_BANK_PATHS[target_preset])
    if os.environ.get("HDC_DET_LIGHT_IMPORT") == "1":
        return BANK, VIDEO_RULE, copy.deepcopy(VIDEO_RULE_PROVENANCE), bank_path
    cached = _TARGET_RUNTIME_CACHE.get(bank_path)
    if cached is None:
        if not os.path.isfile(bank_path):
            raise RuntimeError(
                f"{target_preset} preset bank is unavailable: {bank_path}"
            )
        if os.path.abspath(ACTIVE_BANK_PATH) == bank_path:
            cached = (BANK, VIDEO_RULE, copy.deepcopy(VIDEO_RULE_PROVENANCE))
        else:
            cached = _load_bank_runtime(bank_path)
        _TARGET_RUNTIME_CACHE[bank_path] = cached
    bank, rule, provenance = cached
    return bank, rule, copy.deepcopy(provenance), bank_path


app = FastAPI(title="SILHOUETTE-MATCH backend")
ALLOWED_ORIGINS = [
    origin.strip()
    for origin in os.environ.get(
        "HDC_DET_ALLOWED_ORIGINS",
        "http://127.0.0.1:7799,http://localhost:7799",
    ).split(",")
    if origin.strip()
]
if ALLOWED_ORIGINS:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=ALLOWED_ORIGINS,
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["Content-Type"],
    )


@app.middleware("http")
async def reject_untrusted_mutation_origin(request: Request, call_next):
    """CORS hides responses; this also blocks cross-site mutation requests."""
    if request.method in {"POST", "PUT", "PATCH", "DELETE"}:
        origin = request.headers.get("origin")
        if origin is not None and origin not in ALLOWED_ORIGINS:
            return JSONResponse(
                {"detail": "untrusted request origin"}, status_code=403
            )
    return await call_next(request)

JOBS = {}
JOBS_LOCK = threading.Lock()
ARTIFACT_LOCK = threading.RLock()
JOB_QUEUE = queue.Queue()
PENDING_UPLOADS = 0
_PREDICTOR_CACHE = {}


def _positive_int_env(name, default):
    """Return a positive integer environment setting or fail at startup."""
    raw = os.environ.get(name, str(default))
    try:
        value = int(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a positive integer, got {raw!r}") from exc
    if value < 1:
        raise ValueError(f"{name} must be at least 1, got {raw!r}")
    return value


def _bool_env(name, default=False):
    raw = os.environ.get(name)
    if raw is None:
        return bool(default)
    value = raw.strip().lower()
    if value in {"1", "true", "yes", "on"}:
        return True
    if value in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{name} must be true or false, got {raw!r}")


MAX_QUEUED_JOBS = _positive_int_env("HDC_DET_MAX_QUEUED_JOBS", 4)
MAX_RETAINED_JOBS = _positive_int_env("HDC_DET_MAX_RETAINED_JOBS", 10)
MAX_UPLOAD_BYTES = _positive_int_env(
    "HDC_DET_MAX_UPLOAD_BYTES", 1024 * 1024 * 1024
)
MAX_JOB_FRAMES = _positive_int_env("HDC_DET_MAX_JOB_FRAMES", 300)
MAX_LONG_SIDE = _positive_int_env("HDC_DET_MAX_LONG_SIDE", 4096)
MAX_FRAME_PIXELS = _positive_int_env(
    "HDC_DET_MAX_FRAME_PIXELS", 4096 * 4096
)
MAX_JOB_DECODED_PIXELS = _positive_int_env(
    "HDC_DET_MAX_JOB_DECODED_PIXELS", 300 * 1024 * 1024
)
MAX_JOB_OUTPUT_BYTES = _positive_int_env(
    "HDC_DET_MAX_JOB_OUTPUT_BYTES", 1024 * 1024 * 1024
)
FRAME_RENDER_QUEUE_SIZE = max(
    1, int(os.environ.get("HDC_DET_FRAME_RENDER_QUEUE_SIZE", "4"))
)
VIDEO_UPLOAD_CHUNK_SIZE = max(
    1, int(os.environ.get("HDC_DET_VIDEO_UPLOAD_CHUNK_SIZE", str(1024 * 1024)))
)
PLAYBACK_BUFFER_FRAMES = _positive_int_env(
    "HDC_DET_PLAYBACK_BUFFER_FRAMES", 3
)
RENDER_ANNOTATED_FRAMES = _bool_env(
    "HDC_DET_RENDER_ANNOTATED_FRAMES", False
)
ENABLE_DEV_BANK_API = _bool_env("HDC_DET_ENABLE_DEV_BANK_API", False)
VIDEO_ROOT = os.environ.get(
    "HDC_DET_VIDEO_ROOT",
    os.path.join(tempfile.gettempdir(), "hdc_det_video_jobs"),
)
FRAMES_DIR_ALLOWLIST = [
    os.path.realpath(p)
    for p in os.environ.get("HDC_DET_FRAMES_DIR_ROOTS", "").split(os.pathsep)
    if p
]
os.makedirs(VIDEO_ROOT, exist_ok=True)


def _part_annotation_for(bank_path):
    """Baked part-point sidecar for a bank, or ``None`` if it ships none.

    Explainer data only: a missing or unreadable sidecar simply means the
    overlay is not drawn, never that a frame fails.
    """
    try:
        return partpoints.load_annotation(
            partpoints.annotation_path_for_bank(bank_path)
        )
    except Exception:
        return None


def _bank_snapshot(bank_path, bank, rule, provenance):
    """Return the immutable, JSON-safe inference identity stored per job."""
    try:
        summary = bank_registry.bank_summary(bank_path, active=True)
    except Exception:
        summary = {
            "id": bank_registry.bank_id(bank_path),
            "name": bank_registry.bank_display_name(bank_path),
            "families": {},
            "has_pose_sweep": False,
            "has_manifest": False,
        }
    views = 0
    matrix = getattr(bank, "M", None)
    if matrix is not None and getattr(matrix, "shape", None):
        views = int(matrix.shape[0])
    elif summary.get("views") is not None:
        views = int(summary["views"])
    rule_provenance = copy.deepcopy(provenance)
    return {
        "id": summary["id"],
        "name": summary["name"],
        "path": os.path.abspath(bank_path),
        "sha256": (
            rule_provenance.get("bank_sha256_actual")
            or rule_provenance.get("bank_sha256")
        ),
        "views": views,
        "families": copy.deepcopy(summary.get("families") or {}),
        "has_pose_sweep": bool(summary.get("has_pose_sweep")),
        "has_manifest": bool(summary.get("has_manifest")),
        "strict": float(STRICT_THRESHOLD),
        "loose": float(LOOSE_THRESHOLD),
        "video_rule": {
            **copy.deepcopy(rule.__dict__),
            "provenance": rule_provenance,
        },
    }


PUBLIC_JOB_ERROR = (
    "Processing failed. Retry the clip or select the target manually."
)


def _public_video_rule(value):
    """Return only the runtime rule values needed to render a decision."""
    if not isinstance(value, Mapping):
        return None
    out = {}
    for key in ("threshold", "window_observations", "min_hits"):
        if value.get(key) is not None:
            out[key] = copy.deepcopy(value[key])
    return out or None


def _public_bank(value, *, selector_alias=False):
    """Project an internal bank snapshot into its path-free public identity."""
    if not isinstance(value, Mapping):
        return None
    out = {}
    for key in (
        "id",
        "name",
        "has_pose_sweep",
        "strict",
        "loose",
    ):
        if key in value:
            out[key] = copy.deepcopy(value[key])
    rule = _public_video_rule(value.get("video_rule"))
    if rule is not None:
        out["video_rule"] = rule
    if selector_alias and out.get("id"):
        # Older consoles submit the `path` property when switching the bank.
        # Keep that property as a stable opaque selector, never a filesystem
        # path; the activation endpoint resolves it against the registry.
        out["path"] = str(out["id"])
    return out


def _public_source(value):
    """Keep source type/filename while withholding server filesystem paths."""
    if not isinstance(value, Mapping):
        source_type = str(value) if value in {"video", "frames_dir"} else "unknown"
        return {"type": source_type}
    out = {"type": value.get("type", "video")}
    if out["type"] == "video" and value.get("filename") is not None:
        out["filename"] = value["filename"]
    return out


def _public_seed(value):
    """Expose acquisition outcome, never the implementation or diagnostics."""
    if not isinstance(value, Mapping):
        return None
    out = {}
    for key in ("mode", "target_preset", "status", "row", "box"):
        if key in value:
            out[key] = copy.deepcopy(value[key])
    return out or None


def _public_timings(value):
    """Expose aggregate performance without naming internal model stages."""
    if not isinstance(value, Mapping):
        return {}
    return {
        key: copy.deepcopy(value[key])
        for key in ("pipeline_fps", "total_seconds")
        if value.get(key) is not None
    }


def _public_sampling(value):
    if not isinstance(value, Mapping):
        return None
    allowed = (
        "requested_fps",
        "native_fps",
        "effective_fps",
        "required_fps",
        "source_cadence",
    )
    return {
        key: copy.deepcopy(value[key]) for key in allowed if key in value
    }


def _public_track_confirmation(value):
    """Expose the live same-track latch without its implementation metadata.

    This nested contract is deliberately separate from the top-level held-out
    clip qualification decision.  The console needs the latch onset and exact
    confirmed-frame set so non-consecutive clip support can never masquerade
    as live identity confirmation.
    """
    if not isinstance(value, Mapping):
        return None
    if "tracked_observation_indices" not in value:
        return None
    allowed = (
        "confirmed",
        "latched",
        "currently_confirmed",
        "verdict",
        "required_consecutive_hits",
        "max_consecutive_hits",
        "confirmation_observation_index",
        "tracked_observation_indices",
        "hit_observation_indices",
        "confirmed_observation_indices",
        "post_confirmation_recheck_miss_indices",
        "post_confirmation_track_lost_indices",
    )
    return {
        key: copy.deepcopy(value[key]) for key in allowed if key in value
    }


def _public_decision(value):
    """Allowlist outcome evidence while dropping provenance and internals."""
    if not isinstance(value, Mapping):
        return None
    allowed = (
        "confirmed",
        "eligible",
        "verdict",
        "target_preset",
        "observation_count",
        "hit_count",
        "hit_observation_indices",
        "confirmed_as_of_observation",
        "usable_observation_indices",
    )
    out = {
        key: copy.deepcopy(value[key]) for key in allowed if key in value
    }
    if value.get("pooled_score") is not None:
        out["confidence"] = copy.deepcopy(value["pooled_score"])
    window = value.get("first_confirmation_window")
    if isinstance(window, Mapping):
        out["first_confirmation_window"] = {
            key: copy.deepcopy(window[key])
            for key in ("start_observation", "end_observation", "hits")
            if key in window
        }
    rule = _public_video_rule(value.get("rule"))
    if rule is not None:
        out["rule"] = rule
    track = _public_track_confirmation(value.get("track_confirmation"))
    if track is not None:
        out["track_confirmation"] = track
    return out


def _public_provisional_decision(value):
    """Project a prefix decision without making it look final."""
    if not isinstance(value, Mapping):
        return None
    try:
        revision = int(value["revision"])
        as_of_observation = int(value["as_of_observation"])
    except (KeyError, TypeError, ValueError):
        return None
    if revision < 1 or as_of_observation != revision - 1:
        return None
    out = _public_decision(value)
    if out is None:
        return None
    out.update(
        {
            "final": False,
            "revision": revision,
            "as_of_observation": as_of_observation,
            "window_complete": bool(value.get("window_complete")),
        }
    )
    return out


def _public_part_point(value):
    """Project one display marker through a closed, non-diagnostic schema."""
    if not isinstance(value, Mapping):
        return None
    allowed = ("name", "part", "x", "y", "label", "identified")
    return {
        key: copy.deepcopy(value[key]) for key in allowed if key in value
    }


def _public_part_points(value):
    """Expose the display contract without leaking bank-search diagnostics."""
    if not isinstance(value, Mapping):
        return None
    allowed = (
        "status",
        "point_set",
        "experimental",
        "qualified",
        "accuracy_qualified",
        "decision_role",
        "display_pose",
        "pose_source",
        "pose_confidence",
        "gate",
        "threshold",
        "blocked",
        "evidence",
    )
    out = {
        key: copy.deepcopy(value[key]) for key in allowed if key in value
    }
    points = value.get("points")
    out["points"] = (
        [point for item in points
         if (point := _public_part_point(item)) is not None]
        if isinstance(points, (list, tuple)) else []
    )
    return out


def _public_segment(value):
    """Project one matched outline without exposing pipeline diagnostics."""
    if not isinstance(value, Mapping):
        return None
    allowed = (
        "bbox",
        "score",
        "verdict",
        "pose",
        "polygon",
        "memory_index",
    )
    out = {
        key: copy.deepcopy(value[key]) for key in allowed if key in value
    }
    if value.get("match_polygon") is not None:
        out["comparison_polygon"] = copy.deepcopy(value["match_polygon"])
    part_points = _public_part_points(value.get("part_points"))
    if part_points is not None:
        out["part_points"] = part_points
    return out


def _public_frame(value):
    """Project one frame row through a closed, forward-safe allowlist."""
    if not isinstance(value, Mapping):
        return None
    out = {}
    if "index" in value:
        out["index"] = copy.deepcopy(value["index"])
    segments = value.get("segments")
    if isinstance(segments, (list, tuple)):
        out["segments"] = [
            public
            for segment in segments
            if (public := _public_segment(segment)) is not None
        ]
    else:
        out["segments"] = []
    return out


def _public_frames(values):
    if not isinstance(values, (list, tuple)):
        return []
    return [
        public
        for value in values
        if (public := _public_frame(value)) is not None
    ]


def _public_run_header(value):
    if not isinstance(value, Mapping):
        return {}
    out = {}
    for key in (
        "target_preset",
        "frame_count",
        "total_frame_count",
        "width",
        "height",
        "playback_buffer_frames",
        "sampling_fps",
    ):
        if key in value:
            out[key] = copy.deepcopy(value[key])
    if "source" in value:
        out["source"] = _public_source(value["source"])
    sampling = _public_sampling(value.get("sampling"))
    if sampling is not None:
        out["sampling"] = sampling
    bank = _public_bank(value.get("bank"))
    if bank is not None:
        out["bank"] = bank
    seed = _public_seed(value.get("seed"))
    if seed is not None:
        out["seed"] = seed
    timings = _public_timings(value.get("timings"))
    if timings:
        out["timings"] = timings
    return out


def _public_run(value):
    """Create a detached customer response from the full internal artifact."""
    if not isinstance(value, Mapping):
        return {"header": {}, "decision": None, "frames": []}
    return {
        "header": _public_run_header(value.get("header")),
        "decision": _public_decision(value.get("decision")),
        "frames": _public_frames(value.get("frames")),
    }


def _get_video_predictor(model_config):
    """Reuse one model instance per worker configuration.

    The server owns one inference worker and ``segment_and_match`` creates a
    fresh SAM state for every pass, so caching the weights does not share
    per-video tracking state.
    """
    key = (
        DEVICE,
        model_config["model"],
        int(model_config["mask_memory"]),
        model_config.get("memory_pe_policy"),
    )
    predictor = _PREDICTOR_CACHE.get(key)
    if predictor is None:
        predictor = build_video_predictor(
            device=DEVICE,
            hf_model=model_config["model"],
            mask_memory=model_config["mask_memory"],
        )
        _PREDICTOR_CACHE[key] = predictor
    return predictor


def _job_summary(job):
    """Path- and implementation-free retained-job response."""
    source = _public_source(job["source"])
    out = {
        "job_id": job["job_id"],
        "status": job["status"],
        "phase": job.get("phase"),
        "created": job["created"],
        "target_preset": job.get("target_preset", "drone"),
        # contract: list/status `source` is a string ("video"|"frames_dir");
        # the full {type, ...} object lives only in the /run header.
        "source": source["type"],
        "total_frames": job.get("total_frames"),
        "processed_frames": job.get("processed_frames", 0),
        "output_bytes": job.get("output_bytes", 0),
        "publish_fps": job.get("publish_fps"),
        "sampling": _public_sampling(job.get("sampling")),
        "timings": _public_timings(job.get("timings")),
        "playback_buffer_frames": job.get(
            "playback_buffer_frames", PLAYBACK_BUFFER_FRAMES
        ),
        # exposed live so the console can play accumulated frames mid-job
        "width": job.get("width"),
        "height": job.get("height"),
    }
    bank = _public_bank(job.get("bank"))
    if bank is not None:
        out["bank"] = bank
    seed = _public_seed(job.get("seed"))
    if seed is not None:
        out["seed"] = seed
    if job.get("error"):
        out["error"] = PUBLIC_JOB_ERROR
    return out


def _active_or_queued_count():
    return PENDING_UPLOADS + sum(
        1 for j in JOBS.values() if j["status"] in ("queued", "running")
    )


def _allowed_frames_dir(path):
    if not FRAMES_DIR_ALLOWLIST:
        return False
    real = os.path.realpath(path)
    for root in FRAMES_DIR_ALLOWLIST:
        if real == root or real.startswith(root + os.sep):
            return True
    return False


def _delete_path(path):
    if not path:
        return
    with ARTIFACT_LOCK:
        if os.path.isdir(path):
            shutil.rmtree(path, ignore_errors=True)
        else:
            try:
                os.unlink(path)
            except FileNotFoundError:
                pass


async def _persist_upload(
    upload, destination, *, chunk_size=None, max_bytes=None
):
    """Copy one upload into an open binary file using bounded reads."""
    size = VIDEO_UPLOAD_CHUNK_SIZE if chunk_size is None else max(
        1, int(chunk_size)
    )
    written = 0
    while True:
        chunk = await upload.read(size)
        if not chunk:
            return written
        written += len(chunk)
        if max_bytes is not None and written > int(max_bytes):
            raise ValueError(
                f"video upload exceeds {int(max_bytes)} byte limit"
            )
        destination.write(chunk)


def _evict_finished_jobs():
    to_delete = []
    with JOBS_LOCK:
        finished = [j for j in JOBS.values()
                    if j["status"] in ("done", "error")]
        finished.sort(key=lambda j: j["created"])
        extra = max(0, len(finished) - MAX_RETAINED_JOBS)
        for job in finished[:extra]:
            JOBS.pop(job["job_id"], None)
            to_delete.append(job.get("dir"))
            to_delete.append(job.get("upload_path"))
    for path in to_delete:
        _delete_path(path)


def _video_info_for_job(job):
    info = job.get("_source_video_info")
    if info is None:
        info = video_info(job["upload_path"])
        job["_source_video_info"] = info
    return info


def _estimate_total(job):
    p = job["params"]
    if job["source"]["type"] == "frames_dir":
        total = len(sorted_image_paths(job["source"]["path"]))
        declared_fps = float(p.get("fps") or 1.0)
        return len(
            sampled_indices(
                total,
                declared_fps,
                start=p.get("start"),
                end=p.get("end"),
                max_frames=p.get("max_frames"),
            )
        )
    info = _video_info_for_job(job)
    return len(sampled_indices(info["frame_count"], info["fps"] or 1.0,
                               fps=p.get("fps"), start=p.get("start"),
                               end=p.get("end"),
                               max_frames=p.get("max_frames")))


def _job_frames(job):
    p = job["params"]
    if job["source"]["type"] == "frames_dir":
        paths_in_order = sorted_image_paths(job["source"]["path"])
        declared_fps = float(p.get("fps") or 1.0)
        indices = set(
            sampled_indices(
                len(paths_in_order),
                declared_fps,
                start=p.get("start"),
                end=p.get("end"),
                max_frames=p.get("max_frames"),
            )
        )
        return frames_from_dir(
            job["source"]["path"],
            max_long_side=p["max_long_side"],
            indices=indices,
        )
    return frames_from_video(job["upload_path"], fps=p.get("fps"),
                             start=p.get("start"), end=p.get("end"),
                             max_frames=p.get("max_frames"),
                             max_long_side=p["max_long_side"])


def _sampling_metadata(job):
    """Describe requested and effective cadence for the exact source."""
    requested = job["params"].get("fps")
    required = (job.get("_video_rule_provenance") or {}).get("sampling_fps")
    if job["source"]["type"] == "frames_dir":
        effective = float(requested) if requested is not None else None
        return {
            "requested_fps": requested,
            "native_fps": None,
            "effective_fps": effective,
            "required_fps": required,
            "source_cadence": "declared_frames_dir",
        }
    info = _video_info_for_job(job)
    native = info.get("fps")
    effective = native
    if requested is not None and native is not None:
        effective = min(float(requested), float(native))
    return {
        "requested_fps": requested,
        "native_fps": native,
        "effective_fps": effective,
        "required_fps": required,
        "source_cadence": "container_average_fps",
    }


def _preflight_decoded_frame_budget(job, total_frames):
    """Reject aggregate decoded-frame budgets before materializing pixels."""
    max_long_side = int(job["params"]["max_long_side"])
    width = height = None
    if job["source"]["type"] == "video":
        info = _video_info_for_job(job)
        width, height = info.get("width"), info.get("height")
    else:
        paths_in_order = sorted_image_paths(job["source"]["path"])
        if paths_in_order:
            try:
                with Image.open(paths_in_order[0]) as image:
                    width, height = image.size
            except Exception:
                width = height = None
    if width and height:
        out_h, out_w = resized_shape(height, width, max_long_side)
        per_frame = int(out_h) * int(out_w)
    else:
        # Fail conservatively when a decoder cannot report dimensions.
        per_frame = max_long_side * max_long_side
    estimated = int(total_frames) * per_frame
    if estimated > MAX_JOB_DECODED_PIXELS:
        raise RuntimeError(
            "sampled source exceeds decoded pixel budget: "
            f"estimated {estimated} > {MAX_JOB_DECODED_PIXELS}"
        )
    return estimated


def _set_job(job_id, **fields):
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if job is not None:
            job.update(fields)


def _coerce_seed_box(value):
    """Parse a seed box into [x1, y1, x2, y2] floats, or None for auto-seed.

    Accepts a JSON array, a comma-separated string, or an already-parsed
    list/tuple of four numbers. None, "" and "auto" select the camcomp
    auto-seeder (seedbox.propose_seed_box picks the box at job run time).
    Rejects anything else without four finite corners.
    """
    if value is None:
        return None
    if isinstance(value, str):
        s = value.strip()
        if s == "" or s.lower() == "auto":
            return None
        try:
            value = json.loads(s)
        except (ValueError, TypeError):
            value = [p for p in s.replace(",", " ").split() if p]
    try:
        box = [float(v) for v in value]
    except (TypeError, ValueError):
        raise ValueError("seed_box must be four numbers x1,y1,x2,y2")
    if len(box) != 4:
        raise ValueError("seed_box must have four values x1,y1,x2,y2")
    if not all(math.isfinite(v) for v in box):
        raise ValueError("seed_box coordinates must be finite")
    if box[0] < 0 or box[1] < 0:
        raise ValueError("seed_box coordinates must be non-negative")
    if box[2] <= box[0] or box[3] <= box[1]:
        raise ValueError("seed_box must satisfy x2>x1 and y2>y1")
    return box


def _validate_job_params(
    *, fps, seed_frame, max_long_side, max_frames, start, end
):
    """Validate numeric form fields before reserving upload capacity."""
    if fps is not None and (not math.isfinite(float(fps)) or float(fps) <= 0):
        raise ValueError("fps must be a finite positive number")
    if int(seed_frame or 0) < 0:
        raise ValueError("seed_frame must be non-negative")
    if max_long_side is None or not 1 <= int(max_long_side) <= MAX_LONG_SIDE:
        raise ValueError(
            f"max_long_side must be between 1 and {MAX_LONG_SIDE}"
        )
    if max_frames is not None and not 1 <= int(max_frames) <= MAX_JOB_FRAMES:
        raise ValueError(
            f"max_frames must be between 1 and {MAX_JOB_FRAMES}"
        )
    for name, value in (("start", start), ("end", end)):
        if value is not None and (
            not math.isfinite(float(value)) or float(value) < 0
        ):
            raise ValueError(f"{name} must be a finite non-negative number")
    if start is not None and end is not None and float(end) <= float(start):
        raise ValueError("end must be greater than start")


def _source_frame(frame_by_source, record):
    """Resolve a pipeline record to its sampled RGB frame."""
    source_index = int(record["index"])
    frame_rgb = frame_by_source.get(source_index)
    if frame_rgb is None:
        raise RuntimeError(
            f"SAM record references missing source frame {source_index}"
        )
    return frame_rgb


def _validate_decoded_frames(frames, *, seed_box, seed_frame):
    if not frames:
        raise RuntimeError("source produced no decodable sampled frames")
    if len(frames) > MAX_JOB_FRAMES:
        raise RuntimeError(
            f"sampled frame count {len(frames)} exceeds {MAX_JOB_FRAMES} limit"
        )
    decoded_pixels = 0
    for _index, frame in frames:
        height, width = frame.shape[:2]
        decoded_pixels += height * width
        if height * width > MAX_FRAME_PIXELS:
            raise RuntimeError(
                f"sampled frame {width}x{height} exceeds pixel limit"
            )
    if decoded_pixels > MAX_JOB_DECODED_PIXELS:
        raise RuntimeError(
            "decoded frames exceed aggregate pixel budget: "
            f"{decoded_pixels} > {MAX_JOB_DECODED_PIXELS}"
        )
    if seed_box is None:
        return
    if not 0 <= int(seed_frame) < len(frames):
        raise RuntimeError(
            f"seed_frame {seed_frame} is outside sampled frame range "
            f"0..{len(frames) - 1}"
        )
    height, width = frames[int(seed_frame)][1].shape[:2]
    x1, y1, x2, y2 = seed_box
    if x2 > width or y2 > height:
        raise RuntimeError(
            f"seed_box {seed_box} exceeds sampled frame bounds "
            f"{width}x{height}"
        )


def _write_frame_artifacts(
    job_dir, frame_no, frame_rgb, record, *, include_raw
):
    """Atomically publish raw output and optional legacy raster overlays."""

    def save_png(image, path):
        temporary = f"{path}.{uuid.uuid4().hex}.tmp.png"
        try:
            image.save(temporary, format="PNG")
            size = os.path.getsize(temporary)
            os.replace(temporary, path)
            return size
        finally:
            try:
                os.unlink(temporary)
            except FileNotFoundError:
                pass

    written = 0
    if RENDER_ANNOTATED_FRAMES:
        written += save_png(
            render_frame(frame_rgb, record),
            os.path.join(job_dir, "frames", f"{frame_no:04d}.png"),
        )
    if include_raw:
        written += save_png(
            Image.fromarray(frame_rgb),
            os.path.join(job_dir, "raw_frames", f"{frame_no:04d}.png"),
        )
    return written

def _qualified_runtime_video_decision(
    observations, video_rule, provenance
):
    """Apply the exact quality, temporal, and runtime gates to observations."""
    decision = runtime_video_decision(
        observations,
        video_rule,
        min_video_observations=provenance["min_video_observations"],
        min_bbox_longest_side=provenance["min_bbox_longest_side"],
        min_largest_component_fraction=provenance[
            "min_largest_component_fraction"
        ],
    )
    enforce_runtime_rule_gate(
        decision, runtime_ready=provenance.get("runtime_ready", False)
    )
    return decision


def _provisional_video_decision(observations, video_rule, provenance):
    """Build a non-final prefix decision with a stable full-window gate."""
    decision = _qualified_runtime_video_decision(
        observations, video_rule, provenance
    )
    revision = len(observations)
    window_complete = revision >= int(video_rule.window_observations)
    confirmed_before_window_gate = bool(decision.get("confirmed"))
    decision["confirmation_before_complete_window_gate"] = (
        confirmed_before_window_gate
    )
    if not window_complete:
        decision["confirmed"] = False
        decision["first_confirmation_window"] = None
        if confirmed_before_window_gate:
            decision["verdict"] = "GATHERING_EVIDENCE"
    decision.update(
        {
            "final": False,
            "revision": revision,
            "as_of_observation": revision - 1,
            "window_complete": window_complete,
        }
    )
    return decision


_FRAME_RENDER_STOP = object()


class _FrameRenderQueue:
    """Bounded inference-output queue with one CPU artifact writer.

    SAM/MPS remains owned by the job worker thread.  Only records whose logits
    have already been copied to CPU enter this queue.  A row becomes visible
    through the progress API only after its raw PNG (and the optional legacy
    raster overlay) exists.
    """

    def __init__(
        self,
        job_id,
        job_dir,
        *,
        maxsize=None,
        provisional_decision_builder=None,
    ):
        self.job_id = job_id
        self.job_dir = job_dir
        self.maxsize = FRAME_RENDER_QUEUE_SIZE if maxsize is None else max(
            1, int(maxsize)
        )
        self._queue = queue.Queue(maxsize=self.maxsize)
        self._error = None
        self._error_lock = threading.Lock()
        self._next_frame = 0
        self._output_bytes = 0
        self._decision_records = []
        self._provisional_decision_builder = provisional_decision_builder
        self.confirmed_as_of_observation = None
        self.provisional_decision_seconds = 0.0
        self._closed = False
        self._thread = threading.Thread(
            target=self._consume,
            name=f"hdc-frame-render-{job_id}",
            daemon=True,
        )
        self._thread.start()

    def _set_error(self, error):
        with self._error_lock:
            if self._error is None:
                self._error = error

    def _raise_if_failed(self):
        with self._error_lock:
            error = self._error
        if error is not None:
            raise RuntimeError(f"frame renderer failed: {error}") from error

    def submit(self, record, frame_rgb):
        """Queue one ordered CPU frame, applying bounded backpressure."""
        if self._closed:
            raise RuntimeError("frame renderer is closed")
        self._raise_if_failed()
        frame_no = self._next_frame
        self._next_frame += 1
        # The temporal finalization pass later annotates the original record
        # with confirmation state. Freeze the provisional render work item so
        # that mutation can never race this consumer.
        self._queue.put((frame_no, copy.deepcopy(record), frame_rgb))
        self._raise_if_failed()

    def _consume(self):
        while True:
            item = self._queue.get()
            try:
                if item is _FRAME_RENDER_STOP:
                    return
                # Keep draining after the first error so a producer blocked on
                # a full bounded queue can wake up and observe that failure.
                with self._error_lock:
                    failed = self._error is not None
                if failed:
                    continue
                frame_no, record, frame_rgb = item
                written = _write_frame_artifacts(
                    self.job_dir,
                    frame_no,
                    frame_rgb,
                    record,
                    include_raw=True,
                )
                if self._output_bytes + int(written or 0) > MAX_JOB_OUTPUT_BYTES:
                    for directory in ("frames", "raw_frames"):
                        try:
                            os.unlink(
                                os.path.join(
                                    self.job_dir,
                                    directory,
                                    f"{frame_no:04d}.png",
                                )
                            )
                        except FileNotFoundError:
                            pass
                    raise RuntimeError(
                        "job output exceeds byte budget: "
                        f"{self._output_bytes + int(written or 0)} > "
                        f"{MAX_JOB_OUTPUT_BYTES}"
                    )
                self._output_bytes += int(written or 0)
                self._decision_records.append(record)
                provisional_decision = None
                if self._provisional_decision_builder is not None:
                    decision_started = time.perf_counter()
                    provisional_decision = self._provisional_decision_builder(
                        tuple(self._decision_records)
                    )
                    self.provisional_decision_seconds += max(
                        0.0, time.perf_counter() - decision_started
                    )
                    if not isinstance(provisional_decision, dict):
                        raise RuntimeError(
                            "provisional decision builder returned no decision"
                        )
                    if provisional_decision.get("confirmed") is True:
                        if self.confirmed_as_of_observation is None:
                            self.confirmed_as_of_observation = (
                                len(self._decision_records) - 1
                            )
                        provisional_decision[
                            "confirmed_as_of_observation"
                        ] = self.confirmed_as_of_observation
                row = serialize_frame(record)
                height, width = frame_rgb.shape[:2]
                now = time.monotonic()
                with JOBS_LOCK:
                    job = JOBS.get(self.job_id)
                    if job is None:
                        raise RuntimeError("video job disappeared while rendering")
                    rows = job.setdefault("frame_rows", [])
                    if frame_no != len(rows):
                        raise RuntimeError(
                            "frame renderer published rows out of order"
                        )
                    rows.append(row)
                    started = job.get("stream_started_at")
                    if started is None:
                        job["stream_started_at"] = now
                        publish_fps = None
                    else:
                        elapsed = max(now - started, 1e-6)
                        publish_fps = round(frame_no / elapsed, 3)
                    job.update(
                        processed_frames=len(rows),
                        width=width,
                        height=height,
                        publish_fps=publish_fps,
                        output_bytes=self._output_bytes,
                        provisional_decision=provisional_decision,
                    )
            except BaseException as error:
                self._set_error(error)
            finally:
                self._queue.task_done()

    def close(self):
        if self._closed:
            self._raise_if_failed()
            return
        self._queue.put(_FRAME_RENDER_STOP)
        self._queue.join()
        self._thread.join()
        self._closed = True
        self._raise_if_failed()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, _exc, _tb):
        try:
            self.close()
        except Exception:
            if exc_type is None:
                raise


def _run_video_job(job_id):
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if job is None:
            return
        job.update(
            status="running",
            frame_rows=[],
            processed_frames=0,
            stream_started_at=None,
            publish_fps=None,
            output_bytes=0,
            provisional_decision=None,
            timings={},
        )
    job_started = time.monotonic()
    timings = {}

    def finish_timing(name, started):
        timings[name] = round(max(0.0001, time.monotonic() - started), 4)
        _set_job(job_id, timings=dict(timings))

    try:
        source_probe_started = time.monotonic()
        model_config = dict(job.get("model") or MODEL_CONFIG)
        bank = job.get("_bank_runtime", BANK)
        video_rule = job.get("_video_rule", VIDEO_RULE)
        rule_provenance = copy.deepcopy(
            job.get("_video_rule_provenance", VIDEO_RULE_PROVENANCE)
        )
        bank_snapshot = copy.deepcopy(job.get("bank"))
        if bank_snapshot is None:
            bank_snapshot = _bank_snapshot(
                ACTIVE_BANK_PATH, bank, video_rule, rule_provenance
            )
        # Display-only feature-point overlay; absent unless this bank ships a
        # baked sidecar. It never participates in the verdict.
        part_annotation = _part_annotation_for(bank_snapshot.get("path"))
        playback_buffer_frames = int(
            job.get("playback_buffer_frames", PLAYBACK_BUFFER_FRAMES)
        )
        sampling = _sampling_metadata(job)
        required_fps = sampling.get("required_fps")
        effective_fps = sampling.get("effective_fps")
        if (
            job["source"]["type"] == "video"
            and required_fps is not None
            and (
                effective_fps is None
                or float(effective_fps) + 1e-9 < float(required_fps)
            )
        ):
            raise RuntimeError(
                "source cadence cannot satisfy locked video rule: "
                f"effective {effective_fps} fps < required {required_fps} fps"
            )
        _set_job(
            job_id,
            model=model_config,
            bank=bank_snapshot,
            sampling=sampling,
            playback_buffer_frames=playback_buffer_frames,
        )
        total = _estimate_total(job)
        if total < 1:
            raise RuntimeError("source produced no sampled frames")
        if total > MAX_JOB_FRAMES:
            raise RuntimeError(
                f"sampled frame count {total} exceeds {MAX_JOB_FRAMES} limit"
            )
        estimated_decoded_pixels = _preflight_decoded_frame_budget(job, total)
        finish_timing("source_probe_seconds", source_probe_started)
        _set_job(
            job_id,
            total_frames=total,
            estimated_decoded_pixels=estimated_decoded_pixels,
        )
        os.makedirs(os.path.join(job["dir"], "frames"), exist_ok=True)
        os.makedirs(os.path.join(job["dir"], "raw_frames"), exist_ok=True)
        source_decode_started = time.monotonic()
        frames = list(_job_frames(job))
        finish_timing("source_decode_seconds", source_decode_started)
        frame_by_source = {int(index): rgb for index, rgb in frames}
        seed_box = job["params"]["seed_box"]
        seed_frame = job["params"].get("seed_frame", 0)
        _validate_decoded_frames(
            frames, seed_box=seed_box, seed_frame=seed_frame
        )

        target_preset = _coerce_target_preset(
            job.get("target_preset", "drone")
        )

        def build_provisional_decision(prefix):
            live = _provisional_video_decision(
                prefix, video_rule, rule_provenance
            )
            live["target_preset"] = target_preset
            return live

        provisional_decision_seconds = 0.0
        confirmed_as_of_observation = None
        if seed_box is None and target_preset == "drone":
            proposal_started = time.monotonic()
            proposals = propose_seed_box(frames)
            finish_timing("auto_proposal_seconds", proposal_started)
            if not proposals:
                raise RuntimeError(
                    "auto-seed found no moving-object candidate; "
                    "supply a manual seed_box")
            pending_seed = {
                "mode": "auto",
                "target_preset": target_preset,
                "strategy": "topk_sam_hdc",
                "status": "evaluating",
                "candidate_count": len(proposals),
            }
            _set_job(
                job_id,
                phase="selecting_seed",
                seed=pending_seed,
            )
            model_started = time.monotonic()
            predictor = _get_video_predictor(model_config)
            finish_timing("model_prepare_seconds", model_started)
            selection_started = time.monotonic()
            selection = select_seed_candidate(
                frames,
                proposals,
                bank,
                predictor,
                rule=video_rule,
                policy={
                    "min_bbox_longest_side": rule_provenance[
                        "min_bbox_longest_side"
                    ],
                    "min_largest_component_fraction": rule_provenance[
                        "min_largest_component_fraction"
                    ],
                },
                generate_lock=GEN_LOCK,
            )
            finish_timing("auto_selection_seconds", selection_started)
            if not selection.get("selected", True):
                reason = selection.get("reason") or "no stable candidate"
                raise RuntimeError(f"auto-seed abstained: {reason}")
            top = selection["proposal"]
            seed_box, seed_frame = top["box"], top["row"]
            _validate_decoded_frames(
                frames, seed_box=seed_box, seed_frame=seed_frame
            )
            seed = {
                "mode": "auto",
                "target_preset": target_preset,
                "strategy": "topk_sam_hdc",
                "row": seed_frame,
                "box": seed_box,
                "confidence": top.get("confidence", 0.0),
                "candidate_rank": selection["rank"],
                "candidate_count": len(proposals),
                "selection": selection["summary"],
                "candidates": selection["candidates"],
            }
            _set_job(
                job_id,
                seed=seed,
                phase="propagating_auto",
            )
            propagation_started = time.monotonic()
            with _FrameRenderQueue(
                job_id,
                job["dir"],
                provisional_decision_builder=build_provisional_decision,
            ) as frame_output:
                records = segment_and_match(
                    frames,
                    seed_box,
                    bank,
                    predictor,
                    seed_frame=seed_frame,
                    on_frame=frame_output.submit,
                    generate_lock=GEN_LOCK,
                    part_annotation=part_annotation,
                )
            provisional_decision_seconds = (
                frame_output.provisional_decision_seconds
            )
            confirmed_as_of_observation = (
                frame_output.confirmed_as_of_observation
            )
            finish_timing(
                "propagation_and_publish_seconds", propagation_started
            )
        elif seed_box is None:
            pending_seed = {
                "mode": "auto",
                "target_preset": target_preset,
                "strategy": "owlv2_semantic",
                "status": "evaluating",
                "confidence_threshold": TANK_SCORE_THRESHOLD,
            }
            _set_job(job_id, phase="selecting_seed", seed=pending_seed)
            proposal_started = time.monotonic()
            proposals = propose_tank_seed(frames, device=DEVICE)
            finish_timing("auto_proposal_seconds", proposal_started)
            if not proposals:
                raise RuntimeError(
                    "tank auto-seed abstained: no OWLv2 armor candidate "
                    f"reached confidence {TANK_SCORE_THRESHOLD:.2f}; supply "
                    "a manual seed_box"
                )
            top = proposals[0]
            seed_box, seed_frame = top["box"], top["row"]
            _validate_decoded_frames(
                frames, seed_box=seed_box, seed_frame=seed_frame
            )
            seed = {
                "mode": "auto",
                "target_preset": target_preset,
                "strategy": "owlv2_semantic",
                "row": seed_frame,
                "box": seed_box,
                "confidence": top["confidence"],
                "confidence_threshold": top.get(
                    "threshold", TANK_SCORE_THRESHOLD
                ),
                "label": top.get("label"),
                "detector_model": top.get("model"),
                "detector_revision": top.get("revision"),
                "candidate_count": len(proposals),
            }
            _set_job(job_id, seed=seed, phase="propagating_auto")
            model_started = time.monotonic()
            predictor = _get_video_predictor(model_config)
            finish_timing("model_prepare_seconds", model_started)
            propagation_started = time.monotonic()
            with _FrameRenderQueue(
                job_id,
                job["dir"],
                provisional_decision_builder=build_provisional_decision,
            ) as frame_output:
                records = segment_and_match(
                    frames,
                    seed_box,
                    bank,
                    predictor,
                    seed_frame=seed_frame,
                    on_frame=frame_output.submit,
                    generate_lock=GEN_LOCK,
                    part_annotation=part_annotation,
                )
            provisional_decision_seconds = (
                frame_output.provisional_decision_seconds
            )
            confirmed_as_of_observation = (
                frame_output.confirmed_as_of_observation
            )
            finish_timing(
                "propagation_and_publish_seconds", propagation_started
            )
        else:
            seed = {
                "mode": "manual",
                "target_preset": target_preset,
                "row": seed_frame,
                "box": seed_box,
            }
            _set_job(job_id, seed=seed, phase="propagating")
            model_started = time.monotonic()
            predictor = _get_video_predictor(model_config)
            finish_timing("model_prepare_seconds", model_started)
            propagation_started = time.monotonic()
            with _FrameRenderQueue(
                job_id,
                job["dir"],
                provisional_decision_builder=build_provisional_decision,
            ) as frame_output:
                records = segment_and_match(
                    frames,
                    seed_box,
                    bank,
                    predictor,
                    seed_frame=seed_frame,
                    on_frame=frame_output.submit,
                    generate_lock=GEN_LOCK,
                    part_annotation=part_annotation,
                )
            provisional_decision_seconds = (
                frame_output.provisional_decision_seconds
            )
            confirmed_as_of_observation = (
                frame_output.confirmed_as_of_observation
            )
            finish_timing(
                "propagation_and_publish_seconds", propagation_started
            )
        timings["provisional_decision_seconds"] = round(
            provisional_decision_seconds, 6
        )
        _set_job(job_id, timings=dict(timings))
        propagation_seconds = timings.get("propagation_and_publish_seconds")
        if propagation_seconds and propagation_seconds > 0:
            timings["pipeline_fps"] = round(
                len(records) / propagation_seconds, 3
            )
            _set_job(job_id, timings=dict(timings))
        _set_job(job_id, phase="finalizing")
        finalization_started = time.monotonic()
        decision = _qualified_runtime_video_decision(
            records, video_rule, rule_provenance
        )
        if decision.get("confirmed"):
            if confirmed_as_of_observation is None:
                # A short final clip can qualify before a complete live
                # window exists, so no provisional confirmation was emitted.
                confirmed_as_of_observation = len(records) - 1
            decision["confirmed_as_of_observation"] = int(
                confirmed_as_of_observation
            )
        decision["confirmation_contract"] = "quality_gated_temporal_rule"
        decision["target_preset"] = target_preset
        decision["sampling"] = sampling
        decision["rule_provenance"] = rule_provenance
        track_confirmation = decision.get("track_confirmation")
        confirmed_indices = (
            set(track_confirmation.get("confirmed_observation_indices") or [])
            if isinstance(track_confirmation, Mapping)
            and track_confirmation.get("confirmed")
            else set()
        )
        for observation_index, record in enumerate(records):
            record["track_confirmed"] = observation_index in confirmed_indices
        # The V1 console draws these records as SVG over each raw PNG. Legacy
        # raster overlays remain opt-in so the critical path avoids a second
        # PNG encode and a full confirmation-time rewrite.
        rows = []
        for frame_no, record in enumerate(records):
            if RENDER_ANNOTATED_FRAMES:
                _write_frame_artifacts(
                    job["dir"],
                    frame_no,
                    _source_frame(frame_by_source, record),
                    record,
                    include_raw=False,
                )
            rows.append(serialize_frame(record))
        with JOBS_LOCK:
            current = JOBS.get(job_id, {})
            width, height = current.get("width"), current.get("height")
        finish_timing("finalization_seconds", finalization_started)
        timings["total_seconds"] = round(
            max(0.0, time.monotonic() - job_started), 4
        )
        run = {
            "header": {
                "source": job["source"],
                "target_preset": target_preset,
                "frame_count": len(rows),
                "width": width,
                "height": height,
                "device": DEVICE,
                "model": model_config,
                "bank": bank_snapshot,
                "playback_buffer_frames": playback_buffer_frames,
                "seed": seed,
                "sampling_fps": job["params"].get("fps"),
                "sampling": sampling,
                "timings": dict(timings),
            },
            "decision": decision,
            "frames": rows,
        }
        with open(os.path.join(job["dir"], "run.json"), "w") as f:
            json.dump(run, f, indent=1)
        _set_job(
            job_id,
            status="done",
            phase="done",
            processed_frames=len(rows),
            total_frames=len(rows),
            frame_rows=rows,
            video_decision=decision,
            provisional_decision=None,
            timings=dict(timings),
        )
    except Exception as e:
        timings["total_seconds"] = round(
            max(0.0, time.monotonic() - job_started), 4
        )
        _set_job(
            job_id,
            status="error",
            phase="error",
            error=str(e),
            error_type=type(e).__name__,
            timings=dict(timings),
        )
    finally:
        _delete_path(job.get("upload_path"))
        # Public provenance remains on the retained job; heavy runtime bank
        # objects and rule references are needed only while queued/running.
        with JOBS_LOCK:
            retained = JOBS.get(job_id)
            if retained is not None:
                retained.pop("_bank_runtime", None)
                retained.pop("_video_rule", None)
                retained.pop("_video_rule_provenance", None)
                retained.pop("_source_video_info", None)
        _evict_finished_jobs()


def _worker_loop():
    while True:
        job_id = JOB_QUEUE.get()
        try:
            _run_video_job(job_id)
        finally:
            JOB_QUEUE.task_done()


WORKER = threading.Thread(target=_worker_loop, daemon=True)
WORKER.start()


@app.get("/api/state")
def state():
    with RUNTIME_LOCK:
        active_bank_path = ACTIVE_BANK_PATH
        active_rule = VIDEO_RULE
    summary = bank_registry.bank_summary(active_bank_path, active=True)
    public_bank = _public_bank({
        "id": summary["id"],
        "name": summary["name"],
        "has_pose_sweep": summary.get("has_pose_sweep", False),
        "strict": float(STRICT_THRESHOLD),
        "loose": float(LOOSE_THRESHOLD),
        "video_rule": active_rule.__dict__,
    })
    return {
        "target_presets": [
            {
                "id": "drone",
                "bank_id": bank_registry.bank_id(
                    TARGET_PRESET_BANK_PATHS["drone"]
                ),
            },
            {
                "id": "tank",
                "bank_id": bank_registry.bank_id(
                    TARGET_PRESET_BANK_PATHS["tank"]
                ),
            },
        ],
        "limits": {
            "max_queued_jobs": MAX_QUEUED_JOBS,
            "max_retained_jobs": MAX_RETAINED_JOBS,
        },
        "bank": public_bank,
    }


@app.get("/api/reference-libraries")
def reference_libraries(limit: int = 8):
    """Return a lean, read-only preview of the two public preset banks."""
    sample_limit = max(1, min(int(limit), 12))
    libraries = []
    for preset in TARGET_PRESETS:
        bank_path = os.path.abspath(TARGET_PRESET_BANK_PATHS[preset])
        summary = bank_registry.bank_summary(bank_path, active=False)
        bank_id = str(summary["id"])
        samples = bank_registry.sample_memories(bank_path, sample_limit)
        libraries.append({
            "preset": preset,
            "id": bank_id,
            "name": str(summary["name"]),
            "memory_count": int(summary.get("views") or 0),
            "samples": [
                {
                    "index": int(row["index"]),
                    "thumb": (
                        f"/api/bank/memories/{int(row['index'])}.png"
                        f"?bank={bank_id}"
                    ),
                }
                for row in samples
            ],
        })
    return {"libraries": libraries}


def _require_dev_bank_api():
    if not ENABLE_DEV_BANK_API:
        raise HTTPException(status_code=404, detail="not found")


@app.get("/api/banks", include_in_schema=False)
def list_banks():
    _require_dev_bank_api()
    return {
        "banks": [
            _public_bank(summary, selector_alias=True)
            for summary in bank_registry.list_banks(ACTIVE_BANK_PATH)
        ]
    }


def _jobs_active():
    with JOBS_LOCK:
        return _active_or_queued_count() > 0


@app.post("/api/banks/activate", include_in_schema=False)
async def activate_bank(bank: str = Form(...)):
    """Switch the live bank (and its bound rule). Refused while jobs run."""
    _require_dev_bank_api()
    global BANK, VIDEO_RULE, VIDEO_RULE_PROVENANCE, ACTIVE_BANK_PATH
    target = _bank_path_for_selector(bank)
    if not os.path.isfile(target):
        raise HTTPException(status_code=404, detail="bank is unavailable")
    with RUNTIME_LOCK:
        if _jobs_active():
            raise HTTPException(
                status_code=409,
                detail=(
                    "cannot switch banks while uploads or jobs are active"
                ),
            )
        with GEN_LOCK:
            try:
                new_bank, new_rule, new_prov = _load_bank_runtime(target)
            except Exception as e:
                raise HTTPException(
                    status_code=422, detail="bank could not be loaded"
                ) from e
            BANK, VIDEO_RULE, VIDEO_RULE_PROVENANCE = (
                new_bank, new_rule, new_prov)
            ACTIVE_BANK_PATH = target
    print(f"[server] bank activated: {target}")
    return {"ok": True,
            "bank": _public_bank(
                bank_registry.bank_summary(target, active=True),
                selector_alias=True,
            )}


def _bank_path_for_selector(selector):
    if selector is None or not str(selector).strip():
        return ACTIVE_BANK_PATH
    wanted = str(selector).strip()
    for summary in bank_registry.list_banks(ACTIVE_BANK_PATH):
        if summary["id"] == wanted or summary["path"] == wanted:
            return summary["path"]
    # Preserve the developer/runtime ability to activate an explicit bank
    # path, but validate the resolved target on the server and never echo it
    # back in a public response.
    resolved = paths.resolve_bank_path(wanted)
    if os.path.isfile(resolved):
        return resolved
    raise HTTPException(status_code=404, detail="unknown bank")


def _public_thumb_bank_path(selector):
    """Resolve only one of the two preset banks used by public V1 runs."""
    if ENABLE_DEV_BANK_API:
        return _bank_path_for_selector(selector)
    preset_paths = {
        bank_registry.bank_id(path): os.path.abspath(path)
        for path in TARGET_PRESET_BANK_PATHS.values()
    }
    if selector is None or not str(selector).strip():
        active_id = bank_registry.bank_id(ACTIVE_BANK_PATH)
        if active_id in preset_paths:
            return preset_paths[active_id]
        raise HTTPException(status_code=404, detail="unknown reference library")
    wanted = str(selector).strip()
    if wanted in preset_paths:
        return preset_paths[wanted]
    raise HTTPException(status_code=404, detail="unknown reference library")


@app.get("/api/bank/memories", include_in_schema=False)
def bank_memories(limit: int = 60, bank: str = None):
    _require_dev_bank_api()
    limit = max(1, min(int(limit), 240))
    bank_path = _bank_path_for_selector(bank)
    rows = bank_registry.sample_memories(bank_path, limit)
    # Thumb URLs embed the bank id so a live bank switch can never reuse a
    # browser-cached image from the previous bank.
    bank_id = bank_registry.bank_id(bank_path)
    return {
        "bank_id": bank_id,
        "memories": [{
            "index": r["index"],
            "family": r["family"],
            "source": r["source_group"],
            "pose": r["pose"],
            "thumb": f"/api/bank/memories/{r['index']}.png?bank={bank_id}",
        } for r in rows],
    }


@app.get("/api/bank/memories/{index}.png")
def bank_memory_thumb(index: int, bank: str = None):
    bank_path = _public_thumb_bank_path(bank)
    row = bank_registry.memory_row(bank_path, index)
    if row is None:
        raise HTTPException(status_code=404, detail="no such memory")
    png = bank_registry.silhouette_thumb_png(row["mask_path"])
    if png is None:
        raise HTTPException(status_code=404,
                            detail="memory mask file unavailable")
    return Response(content=png, media_type="image/png",
                    headers={"Cache-Control": "no-store"})


@app.get("/api/bank/pose_thumb.png")
def bank_pose_thumb(
    yaw: float = 0.0,
    pitch: float = 0.0,
    roll: float = 0.0,
    bank: str = None,
):
    bank_path = _public_thumb_bank_path(bank)
    row = bank_registry.nearest_render_row(bank_path, yaw, pitch, roll)
    if row is None:
        raise HTTPException(status_code=404,
                            detail="bank has no render-sweep memories")
    png = bank_registry.silhouette_thumb_png(row["mask_path"])
    if png is None:
        raise HTTPException(status_code=404,
                            detail="render mask file unavailable")
    return Response(content=png, media_type="image/png",
                    headers={"Cache-Control": "no-store"})


@app.post("/api/video/jobs")
async def create_video_job(video: UploadFile = File(None),
                           frames_dir: str = Form(None),
                           target_preset: str = Form("drone"),
                           seed_box: str = Form(None),
                           seed_frame: int = Form(0),
                           fps: float = Form(None),
                           max_long_side: int = Form(1024),
                           max_frames: int = Form(None),
                           start: float = Form(None),
                           end: float = Form(None)):
    global PENDING_UPLOADS
    if bool(video) == bool(frames_dir):
        raise HTTPException(status_code=400,
                            detail="provide exactly one of video or frames_dir")
    try:
        target_preset = _coerce_target_preset(target_preset)
        seed_box = _coerce_seed_box(seed_box)
        _validate_job_params(
            fps=fps,
            seed_frame=seed_frame,
            max_long_side=max_long_side,
            max_frames=max_frames,
            start=start,
            end=end,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    # Snapshot the runtime identity and reserve queue capacity atomically.
    # The reservation remains visible while the request body is being read.
    with RUNTIME_LOCK:
        try:
            (
                runtime_bank,
                runtime_rule,
                runtime_provenance,
                runtime_bank_path,
            ) = _runtime_for_target_preset_locked(target_preset)
        except Exception as error:
            raise HTTPException(
                status_code=503,
                detail="selected target preset is unavailable",
            ) from error
        required_fps = runtime_provenance.get("sampling_fps")
        if required_fps is not None:
            if fps is None:
                fps = float(required_fps)
            elif abs(float(fps) - float(required_fps)) > 1e-9:
                raise HTTPException(
                    status_code=400,
                    detail=f"locked video rule requires fps={required_fps}",
                )
        bank_snapshot = _bank_snapshot(
            runtime_bank_path,
            runtime_bank,
            runtime_rule,
            runtime_provenance,
        )
        with JOBS_LOCK:
            if _active_or_queued_count() >= MAX_QUEUED_JOBS:
                raise HTTPException(
                    status_code=429, detail="video job queue is full"
                )
            PENDING_UPLOADS += 1

    job_id = uuid.uuid4().hex[:8]
    job_dir = os.path.join(VIDEO_ROOT, job_id)
    upload_path = None
    reservation_active = True
    try:
        os.makedirs(job_dir, exist_ok=True)
        if frames_dir:
            if not _allowed_frames_dir(frames_dir):
                raise HTTPException(
                    status_code=400,
                    detail="frames_dir is not allowlisted",
                )
            source = {
                "type": "frames_dir",
                "path": os.path.realpath(frames_dir),
            }
        else:
            suffix = os.path.splitext(video.filename or "")[1] or ".video"
            fd, upload_path = tempfile.mkstemp(
                prefix=f"hdc_det_{job_id}_", suffix=suffix
            )
            with os.fdopen(fd, "wb") as f:
                await _persist_upload(
                    video, f, max_bytes=MAX_UPLOAD_BYTES
                )
            source = {"type": "video", "filename": video.filename}

        job = {
            "job_id": job_id,
            "status": "queued",
            "phase": "queued",
            "created": time.time(),
            "target_preset": target_preset,
            "source": source,
            "processed_frames": 0,
            "frame_rows": [],
            "stream_started_at": None,
            "publish_fps": None,
            "provisional_decision": None,
            "model": dict(MODEL_CONFIG),
            "bank": bank_snapshot,
            "_bank_runtime": runtime_bank,
            "_video_rule": runtime_rule,
            "_video_rule_provenance": runtime_provenance,
            "playback_buffer_frames": PLAYBACK_BUFFER_FRAMES,
            "total_frames": None,
            "width": None,
            "height": None,
            "params": {
                "target_preset": target_preset,
                "seed_box": seed_box,
                "seed_frame": int(seed_frame or 0),
                "fps": fps,
                "max_long_side": int(max_long_side),
                "max_frames": max_frames,
                "start": start,
                "end": end,
            },
            "dir": job_dir,
            "upload_path": upload_path,
        }
        with JOBS_LOCK:
            JOBS[job_id] = job
            PENDING_UPLOADS -= 1
            reservation_active = False
    except ValueError as error:
        raise HTTPException(status_code=413, detail=str(error)) from error
    finally:
        if reservation_active:
            with JOBS_LOCK:
                PENDING_UPLOADS -= 1
            _delete_path(upload_path)
            _delete_path(job_dir)

    JOB_QUEUE.put(job_id)
    return JSONResponse(
        {
            "job_id": job_id,
            "status": "queued",
            "target_preset": target_preset,
            "bank": _public_bank(bank_snapshot),
            "playback_buffer_frames": job["playback_buffer_frames"],
        },
        status_code=201,
    )


@app.get("/api/video/jobs")
def list_video_jobs():
    with JOBS_LOCK:
        jobs = sorted((_job_summary(j) for j in JOBS.values()),
                      key=lambda j: j["created"])
    return {"jobs": jobs}


@app.get("/api/video/jobs/{job_id}")
def get_video_job(job_id: str):
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="job not found")
        return _job_summary(job)


@app.get("/api/video/jobs/{job_id}/progress")
def get_video_progress(job_id: str, after: int = 0):
    """Return only newly published frame rows for a running or finished job.

    ``after`` is the client's next expected frame number.  Frame metadata is
    appended to the job only after its raw and annotated PNGs are atomically
    installed, so every returned URL is ready to fetch immediately.
    """
    if after < 0:
        raise HTTPException(status_code=400, detail="after must be non-negative")
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="job not found")
        rows = job.get("frame_rows", [])
        processed_frames = len(rows)
        offset = min(int(after), processed_frames)
        delta = list(rows[offset:])
        status = job["status"]
        phase = job.get("phase")
        total_frames = job.get("total_frames")
        width, height = job.get("width"), job.get("height")
        source = job["source"]
        target_preset = job.get("target_preset", "drone")
        seed = job.get("seed")
        sampling_fps = job["params"].get("fps")
        publish_fps = job.get("publish_fps")
        output_bytes = job.get("output_bytes", 0)
        bank_snapshot = copy.deepcopy(job.get("bank"))
        sampling = copy.deepcopy(job.get("sampling"))
        timings = copy.deepcopy(job.get("timings") or {})
        playback_buffer_frames = int(
            job.get("playback_buffer_frames", PLAYBACK_BUFFER_FRAMES)
        )
        has_error = bool(job.get("error"))
        decision = job.get("video_decision") if status == "done" else None
        provisional_decision = copy.deepcopy(
            job.get("provisional_decision")
        )
        if status not in ("running", "error"):
            provisional_decision = None
        elif int(
            (provisional_decision or {}).get("revision", -1)
        ) != processed_frames:
            provisional_decision = None
    indices = range(offset, offset + len(delta))
    payload = {
        "job_id": job_id,
        "target_preset": target_preset,
        "status": status,
        "phase": phase,
        "complete": status in ("done", "error"),
        "total_frames": total_frames,
        "processed_frames": processed_frames,
        "publish_fps": publish_fps,
        "output_bytes": output_bytes,
        "offset": offset,
        "next_offset": offset + len(delta),
        "header": _public_run_header({
            "source": source,
            "target_preset": target_preset,
            "frame_count": offset + len(delta),
            "total_frame_count": total_frames,
            "width": width,
            "height": height,
            "device": DEVICE,
            "bank": bank_snapshot,
            "playback_buffer_frames": playback_buffer_frames,
            "seed": seed,
            "sampling_fps": sampling_fps,
            "sampling": sampling,
            "timings": timings,
        }),
        # Canonical decision remains final-only. The separately marked prefix
        # snapshot is atomically aligned with the newest published frame.
        "decision": _public_decision(decision),
        "provisional_decision": _public_provisional_decision(
            provisional_decision
        ),
        "frames": _public_frames(delta),
        "frame_urls": [
            f"/api/video/jobs/{job_id}/frames/{i}" for i in indices
        ],
        "raw_frame_urls": [
            f"/api/video/jobs/{job_id}/raw-frames/{i}"
            for i in range(offset, offset + len(delta))
        ],
    }
    if has_error:
        payload["error"] = PUBLIC_JOB_ERROR
    return JSONResponse(payload, headers={"Cache-Control": "no-store"})


@app.get("/api/video/jobs/{job_id}/run")
def get_video_run(job_id: str):
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="job not found")
        if job["status"] != "done":
            raise HTTPException(status_code=404, detail="run not ready")
        run_path = os.path.join(job["dir"], "run.json")
        # Hold a short artifact lease before releasing the job lock. DELETE
        # and retention eviction cannot remove an already-approved response.
        with ARTIFACT_LOCK:
            if not os.path.exists(run_path):
                raise HTTPException(status_code=404, detail="run not found")
            with open(run_path) as f:
                internal_run = json.load(f)
    run = _public_run(internal_run)
    run["frame_urls"] = [
        f"/api/video/jobs/{job_id}/frames/{i}"
        for i in range(len(run.get("frames", [])))
    ]
    run["raw_frame_urls"] = [
        f"/api/video/jobs/{job_id}/raw-frames/{i}"
        for i in range(len(run.get("frames", [])))
    ]
    return run


@app.get("/api/video/jobs/{job_id}/frames/{n}")
def get_video_frame(job_id: str, n: int):
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="job not found")
        # Served mid-run; legacy annotated PNGs take precedence when enabled.
        path = os.path.join(job["dir"], "frames", f"{n:04d}.png")
        if not os.path.exists(path):
            # V1 renders overlays as browser SVG, so this compatibility route
            # returns the identical raw PNG when raster overlays are disabled.
            path = os.path.join(job["dir"], "raw_frames", f"{n:04d}.png")
        with ARTIFACT_LOCK:
            if not os.path.exists(path):
                raise HTTPException(status_code=404, detail="frame not found")
            with open(path, "rb") as handle:
                content = handle.read()
    return Response(
        content=content,
        media_type="image/png",
        headers={"Cache-Control": "no-store"},
    )


@app.get("/api/video/jobs/{job_id}/raw-frames/{n}")
def get_raw_video_frame(job_id: str, n: int):
    """Serve the unannotated source frame used by the browser overlay."""
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="job not found")
        path = os.path.join(job["dir"], "raw_frames", f"{n:04d}.png")
        with ARTIFACT_LOCK:
            if not os.path.exists(path):
                raise HTTPException(status_code=404, detail="frame not found")
            with open(path, "rb") as handle:
                content = handle.read()
    return Response(
        content=content,
        media_type="image/png",
        headers={"Cache-Control": "no-store"},
    )


@app.delete("/api/video/jobs/{job_id}", status_code=204)
def delete_video_job(job_id: str):
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="job not found")
        if job["status"] in ("queued", "running"):
            raise HTTPException(status_code=409, detail="job is not finished")
        JOBS.pop(job_id, None)
    _delete_path(job.get("dir"))
    _delete_path(job.get("upload_path"))
    return Response(status_code=204)


# ---- serve the console itself (so http://127.0.0.1:7799/ just works) ----
# One canonical console UI backed by the SAM2-only video job contract.
@app.get("/")
def index():
    return FileResponse(os.path.join(CONSOLE, "Drone Detection Console.dc.html"),
                        media_type="text/html")


@app.get("/support.js")
def support_js():
    return FileResponse(os.path.join(CONSOLE, "support.js"),
                        media_type="text/javascript")


@app.get("/favicon.ico")
def favicon():
    return Response(status_code=204)


# /assets/... (vendored browser assets). Mounted last so /api/* and the routes
# above take precedence.
app.mount("/assets", StaticFiles(directory=os.path.join(CONSOLE, "assets")),
          name="assets")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=7799)
