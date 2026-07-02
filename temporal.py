"""Composed VSA temporal subsystem: novelty (ROI trigger) + association
(tracker spine), built on the vendored MAP VSA in vsa.py.

AssociativeMemory is append-only, so tracks are kept in a self-managed store;
each frame the active prototypes are stacked into a matrix for cosine_matrix.
Pure (numpy + vsa) - no torch/SAM import.
"""
from dataclasses import dataclass

import numpy as np

import vsa

UNKNOWN_POSE = 0.5
N_FEATURES = 8


@dataclass
class TemporalDetection:
    bbox: tuple            # (x, y, w, h)
    area: int
    source_stage: str      # "motion" | "sam"
    score: float = None    # segment confidence or HDC score
    verdict: str = None    # promotion signal: MATCH_STRICT/MATCH_LOOSE only
    pose: tuple = None     # bank pose (yaw, pitch, roll) or None
    bank_score: float = None    # HDC bank cosine for this box's silhouette
    bank_verdict: str = None    # bank verdict at that cosine (STRICT/LOOSE/REJECT)


def _center(bbox):
    x, y, w, h = bbox
    return (x + w / 2.0, y + h / 2.0)


def _is_sam_evidence(d):
    """Only SAM loose/strict detections count as confirmation evidence.
    Motion proposals and point-only matches can continue tracks but never
    promote them."""
    return d.source_stage == "sam" and d.verdict in ("MATCH_STRICT", "MATCH_LOOSE")


def feature_columns(det, W, H, use_shape_token=True):
    """8-column feature vector in [0,1]. Raises ValueError on degenerate bbox."""
    x, y, w, h = det.bbox
    if w <= 0 or h <= 0:
        raise ValueError(f"degenerate bbox {det.bbox}")
    cx, cy = _center(det.bbox)
    geom = [cx / W, cy / H, w / W, h / H, w / (w + h)]
    if use_shape_token and det.pose is not None:
        yaw, pitch, roll = det.pose
        pose = [(yaw % 360) / 360.0, (pitch + 90) / 180.0, (roll % 360) / 360.0]
    else:
        pose = [UNKNOWN_POSE, UNKNOWN_POSE, UNKNOWN_POSE]
    return np.clip(np.array(geom + pose, dtype=float), 0.0, 1.0)


@dataclass
class Track:
    id: int
    center: tuple
    bbox: tuple
    last_frame: int
    accumulator: np.ndarray
    prototype: np.ndarray
    velocity: tuple = (0.0, 0.0)
    hits: int = 1            # kinematic associations (any stage)
    evidence: int = 0        # SAM loose/strict hits - the only thing that promotes
    misses: int = 0
    last_missed_frame: int = -1
    anchor_center: tuple = None   # center at the last SAM association (bbox owner)
    anchor_frame: int = 0         # frame of that association
    pos_fresh: bool = True        # bbox recently SAM-observed -> display-worthy
    state: str = "tentative"
    score_best: float = None      # best bank cosine across this track's frames
    verdict_best: str = None      # bank verdict at score_best
    pose_best: tuple = None       # bank pose at score_best


def _update_bank_best(t, d):
    """Carry each track's BEST bank match (cosine + verdict + pose) across
    frames. Independent of promotion: SAM2+HDC evidence promotes (via
    _is_sam_evidence). A confirmed track's score_best is
    thus the max cosine any of its frames achieved against the bank."""
    if d.bank_score is None:
        return
    if t.score_best is None or d.bank_score > t.score_best:
        t.score_best = d.bank_score
        t.verdict_best = d.bank_verdict
        t.pose_best = d.pose


class TrackManager:
    def __init__(self, W, H, dim=4096, levels=16, assoc_thr=0.5,
                 gate_radius=120.0, promote_hits=3, max_misses=5, budget=256,
                 seed=7, use_shape_token=True, display_max_sam_age=2):
        self.W, self.H, self.dim = W, H, dim
        self.assoc_thr, self.gate_radius = assoc_thr, gate_radius
        self.promote_hits, self.max_misses, self.budget = (
            promote_hits, max_misses, budget)
        self.display_max_sam_age = int(display_max_sam_age)
        self.use_shape_token = use_shape_token
        self.rng = vsa.make_rng(seed)
        self.roles = vsa.map_random(dim, self.rng, N_FEATURES)
        self.book = vsa.make_level_vectors(levels, dim, "map", self.rng)
        self._tie = vsa.map_random(dim, self.rng, 1)[0]   # deterministic tie-break
        self.tracks = []
        self._next_id = 0
        self._rois = []

    def _encode(self, dets):
        feats = np.array([feature_columns(d, self.W, self.H,
                                          self.use_shape_token) for d in dets])
        return vsa.encode_batch_map(feats, self.roles, self.book, self.rng)

    def _proto(self, acc):
        p = np.sign(acc).astype(np.int8)
        p[p == 0] = self._tie[p == 0]
        return p

    def _predict(self, t):
        return (t.center[0] + t.velocity[0], t.center[1] + t.velocity[1])

    def update(self, detections, frame_idx):
        self._rois = []
        dets = [d for d in detections if d.bbox[2] > 0 and d.bbox[3] > 0]
        if dets:
            hvs = self._encode(dets)
        # similarity of every detection to every active track
        pairs = []     # (sim, det_idx, track_idx)
        if self.tracks and dets:
            M = np.stack([t.prototype for t in self.tracks])
            for di, d in enumerate(dets):
                sims = vsa.cosine_matrix(hvs[di], M)
                dc = _center(d.bbox)
                for ti, t in enumerate(self.tracks):
                    pc = self._predict(t)
                    dist = np.hypot(dc[0] - pc[0], dc[1] - pc[1])
                    if dist <= self.gate_radius and \
                            (frame_idx - t.last_frame) <= self.max_misses:
                        pairs.append((float(sims[ti]), di, ti))

        pairs.sort(key=lambda p: -p[0])
        assigned_d, assigned_t = set(), set()
        for sim, di, ti in pairs:
            if di in assigned_d or ti in assigned_t:
                continue
            assigned_d.add(di)
            assigned_t.add(ti)
            self._associate(self.tracks[ti], dets[di], hvs[di], sim, frame_idx)

        for di, d in enumerate(dets):
            if di in assigned_d:
                continue
            if d.source_stage != "sam" or not _is_sam_evidence(d):
                continue        # motion proposes location only; never spawns
            self._spawn(d, hvs[di], frame_idx)        # novel HDC-accepted silhouette

        # Per-frame miss: a track touched this frame (associated or spawned) has
        # last_frame==frame_idx; last_missed_frame makes this idempotent across
        # the two stage calls (motion, sam) within one frame.
        for t in self.tracks:
            if t.last_frame != frame_idx and t.last_missed_frame != frame_idx:
                t.misses += 1
                t.last_missed_frame = frame_idx
                self._coast(t, frame_idx)

        self.tracks = [t for t in self.tracks if t.misses <= self.max_misses]
        self._enforce_budget()
        for t in self.tracks:
            t.pos_fresh = (frame_idx - t.anchor_frame) <= self.display_max_sam_age
        return list(self.tracks)

    def _coast(self, t, frame_idx):
        """Recenter the SAM-owned bbox at the velocity-predicted position.

        Anchored at the last SAM association, so repeat calls within one frame
        (the pipeline's motion-then-sam stage pattern) are idempotent."""
        gap = frame_idx - t.anchor_frame
        cx = t.anchor_center[0] + t.velocity[0] * gap
        cy = t.anchor_center[1] + t.velocity[1] * gap
        w, h = t.bbox[2], t.bbox[3]
        x = min(max(cx - w / 2.0, 0), max(0, self.W - w))
        y = min(max(cy - h / 2.0, 0), max(0, self.H - h))
        t.bbox = (int(round(x)), int(round(y)), w, h)
        t.center = _center(t.bbox)

    def _associate(self, t, d, hv, sim, frame_idx):
        if d.source_stage == "sam":
            dc = _center(d.bbox)
            gap = frame_idx - t.anchor_frame
            if gap > 0:
                t.velocity = ((dc[0] - t.anchor_center[0]) / gap,
                              (dc[1] - t.anchor_center[1]) / gap)
            t.center, t.bbox = dc, d.bbox
            t.anchor_center, t.anchor_frame = dc, frame_idx
        else:
            # Motion continues the track but never overwrites the SAM-owned
            # bbox: the expanded prompt ROI is a search window, not the object.
            self._coast(t, frame_idx)
        t.last_frame = frame_idx
        t.hits += 1
        t.misses = 0
        if sim >= self.assoc_thr:                      # strengthen prototype
            t.accumulator = t.accumulator + hv
            t.prototype = self._proto(t.accumulator)
        if _is_sam_evidence(d):                         # only SAM evidence promotes
            t.evidence += 1
        _update_bank_best(t, d)        # bank match is a label, not promotion
        if t.state == "tentative" and t.evidence >= self.promote_hits:
            t.state = "confirmed"

    def _spawn(self, d, hv, frame_idx):
        acc = hv.astype(np.int64)
        sam = _is_sam_evidence(d)
        c = _center(d.bbox)
        t = Track(id=self._next_id, center=c, bbox=d.bbox,
                  last_frame=frame_idx, accumulator=acc, prototype=self._proto(acc),
                  evidence=1 if sam else 0,
                  anchor_center=c, anchor_frame=frame_idx)
        _update_bank_best(t, d)
        self._next_id += 1
        self.tracks.append(t)
        self._rois.append(d.bbox)

    def _enforce_budget(self):
        # Budget caps TENTATIVE tracks only; confirmed tracks are real detections
        # and are never evicted by budget (they leave only via miss-decay).
        if len(self.tracks) <= self.budget:
            return
        tentative = [t for t in self.tracks if t.state == "tentative"]
        tentative.sort(key=lambda t: t.last_frame)     # oldest first
        for t in tentative[:len(self.tracks) - self.budget]:
            self.tracks.remove(t)

    def rois(self):
        return list(self._rois)
