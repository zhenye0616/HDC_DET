import numpy as np
import pytest
from temporal import TemporalDetection, feature_columns, TrackManager, UNKNOWN_POSE

W, H = 1280, 720


def det(x, y, w=60, h=40, pose=(0, -90, 30), stage="sam"):
    return TemporalDetection(bbox=(x, y, w, h), area=w * h, source_stage=stage,
                             score=0.8, verdict="MATCH_STRICT", pose=pose)


def test_feature_columns_shape_and_unknown_pose():
    f = feature_columns(det(100, 100), W, H, use_shape_token=True)
    assert f.shape == (8,) and np.all((f >= 0) & (f <= 1))
    f0 = feature_columns(TemporalDetection((100, 100, 60, 40), 2400, "motion"),
                         W, H, use_shape_token=True)
    assert f0[5] == UNKNOWN_POSE and f0[6] == UNKNOWN_POSE and f0[7] == UNKNOWN_POSE


def test_feature_columns_rejects_degenerate():
    with pytest.raises(ValueError):
        feature_columns(TemporalDetection((0, 0, 0, 10), 0, "sam"), W, H)


def test_single_object_one_track_promotes():
    tm = TrackManager(W, H, promote_hits=3)
    for i in range(3):
        tracks = tm.update([det(100 + 30 * i, 200)], i)   # steady motion
    assert len(tm.update([det(190, 200)], 3)) == 1
    t = tm.update([det(220, 200)], 4)[0]
    assert t.hits >= 3 and t.state == "confirmed"


def test_new_object_is_novel_and_emits_roi():
    tm = TrackManager(W, H)
    tm.update([det(100, 100)], 0)
    tm.update([det(900, 600)], 1)            # far from track 0's gate -> novel
    assert any(abs(b[0] - 900) < 5 for b in tm.rois())


def test_crossing_keeps_two_stable_ids():
    # Two objects on the same y converge to the same point at the midpoint frame
    # and separate again. Distinct poses + velocity-predicted gating must keep
    # their identities - no ID switch should ever spawn a third track.
    tm = TrackManager(W, H, gate_radius=140)
    seen_ids, tracks = set(), []
    for i in range(10):
        a = det(100 + 80 * i, 360, pose=(0, -90, 0))     # moving right
        b = det(1180 - 80 * i, 360, pose=(90, -15, 0))   # moving left, distinct pose
        tracks = tm.update([a, b], i)
        seen_ids.update(t.id for t in tracks)
    assert seen_ids == {0, 1}          # exactly two tracks ever existed
    assert len(tracks) == 2


def sam_reject(x, y, w=60, h=40):
    return TemporalDetection(bbox=(x, y, w, h), area=w * h, source_stage="sam",
                             score=0.3, verdict="REJECT", pose=(0, -90, 30))


def test_motion_alone_does_not_spawn():
    # A motion proposal never CREATES a track: motion proposes location only,
    # SAM silhouettes are the sole authority for what becomes a track.
    tm = TrackManager(W, H)
    for i in range(5):
        d = TemporalDetection((100 + 30 * i, 200, 60, 40), 2400, "motion")
        tracks = tm.update([d], i)
    assert tracks == []


def test_motion_sustains_sam_track_without_promoting():
    # One accepted SAM detection spawns a tentative track; subsequent
    # motion proposals continue it kinematically but never accumulate evidence,
    # so it stays tentative forever.
    tm = TrackManager(W, H, promote_hits=2)
    tracks = tm.update([det(100, 200, stage="sam")], 0)
    assert len(tracks) == 1
    for i in range(1, 5):
        d = TemporalDetection((100 + 30 * i, 200, 60, 40), 2400, "motion")
        tracks = tm.update([d], i)                        # motion sustains
    assert tracks[0].state == "tentative" and tracks[0].evidence == 1


def test_sam_reject_does_not_spawn_noise_track():
    tm = TrackManager(W, H)
    assert tm.update([sam_reject(100, 200)], 0) == []


def test_point_match_does_not_spawn_or_promote_track():
    tm = TrackManager(W, H)
    point = TemporalDetection((100, 200, 60, 40), 2400, "sam",
                              score=0.54, verdict="MATCH_POINT",
                              pose=(0, -90, 30),
                              bank_score=0.54, bank_verdict="REJECT")
    assert tm.update([point], 0) == []


def test_two_stage_miss_is_counted_once_per_frame():
    # update() called twice in one frame (motion then sam) must add at most one
    # miss to an untouched track.
    tm = TrackManager(W, H, max_misses=5)
    tm.update([det(100, 200)], 0)            # spawn track 0
    tm.update([], 1)                         # stage 1 of frame 1: empty
    t = tm.update([], 1)[0]                  # stage 2 of same frame 1: empty
    assert t.misses == 1


def test_confirmed_track_decays_and_drops():
    tm = TrackManager(W, H, promote_hits=2, max_misses=2)
    for i in range(2):
        tm.update([det(100 + 30 * i, 200)], i)
    for i in range(2, 6):                          # no detections -> misses
        tm.update([], i)
    assert tm.update([], 6) == []                  # track dropped


def motion_det(x, y, w=160, h=120):
    # Fat expanded prompt ROI, the shape MotionROITracker actually emits.
    return TemporalDetection((x, y, w, h), w * h, "motion")


def test_motion_association_preserves_sam_owned_bbox():
    # Motion continues a track kinematically but must never replace the
    # SAM-owned bbox with the expanded prompt ROI.
    tm = TrackManager(W, H)
    tm.update([det(100, 200)], 0)                    # SAM spawn (100,200,60,40)
    t = tm.update([motion_det(60, 160)], 1)[0]       # fat ROI associates
    assert tuple(t.bbox[2:]) == (60, 40)             # size still SAM-owned
    assert t.misses == 0 and t.hits == 2             # track was continued


def test_bbox_coasts_by_velocity_on_miss():
    tm = TrackManager(W, H)
    tm.update([det(100, 200)], 0)
    tm.update([det(140, 200)], 1)                    # velocity (40, 0)
    t = tm.update([], 2)[0]                          # miss frame
    assert tuple(t.bbox) == (180, 200, 60, 40)       # coasted one step
    t = tm.update([], 3)[0]
    assert tuple(t.bbox) == (220, 200, 60, 40)       # keeps coasting


def test_motion_association_coasts_along_sam_velocity():
    tm = TrackManager(W, H)
    tm.update([det(100, 200)], 0)
    tm.update([det(140, 200)], 1)                    # velocity (40, 0)
    t = tm.update([motion_det(120, 170)], 2)[0]      # lagging fat ROI
    assert tuple(t.bbox) == (180, 200, 60, 40)       # coasted, not the ROI box


def test_within_frame_two_stage_update_keeps_per_frame_velocity():
    # Frame 1 runs motion then SAM at the same frame_idx (the pipeline's beat
    # pattern); velocity must reflect frame-to-frame object motion, not the
    # within-frame delta between the motion ROI center and the SAM center.
    tm = TrackManager(W, H)
    tm.update([det(100, 200)], 0)
    tm.update([motion_det(80, 170)], 1)              # stage 1: motion
    t = tm.update([det(140, 200)], 1)[0]             # stage 2: SAM, same frame
    assert t.velocity == (40.0, 0.0)


def test_coasting_bbox_stays_inside_frame():
    tm = TrackManager(W, H)
    tm.update([det(1100, 200)], 0)
    tm.update([det(1180, 200)], 1)                   # velocity (80, 0) toward edge
    t = None
    for f in range(2, 6):
        t = tm.update([], f)[0]
    assert t.bbox[0] >= 0 and t.bbox[0] + t.bbox[2] <= W


def test_pos_fresh_reflects_sam_recency():
    # A coasted box is display-worthy only while SAM re-observed it recently;
    # motion-sustained tracks go stale after display_max_sam_age frames.
    tm = TrackManager(W, H, display_max_sam_age=2)
    t = tm.update([det(100, 200)], 0)[0]
    assert t.pos_fresh                               # SAM this frame
    for f in (1, 2):
        t = tm.update([motion_det(80, 170)], f)[0]
        assert t.pos_fresh                           # within grace window
    t = tm.update([motion_det(80, 170)], 3)[0]
    assert not t.pos_fresh                           # coasting unsupported
    t = tm.update([det(200, 200)], 4)[0]             # SAM re-observes
    assert t.pos_fresh


def test_bank_best_tracks_max_cosine_across_frames():
    # SAM2+HDC evidence promotes the track; the bank match is kept per track.
    # that keeps the BEST cosine (and its verdict + pose) seen across frames.
    tm = TrackManager(W, H, promote_hits=2)

    def sam(x, bscore, bverdict, pose):
        return TemporalDetection((x, 200, 60, 40), 2400, "sam",
                                 score=0.9, verdict="MATCH_LOOSE", pose=pose,
                                 bank_score=bscore, bank_verdict=bverdict)

    tm.update([sam(100, 0.42, "REJECT", (10, 20, 30))], 0)
    tm.update([sam(101, 0.66, "MATCH_LOOSE", (180, -60, 0))], 1)
    t = tm.update([sam(102, 0.55, "REJECT", (0, 0, 0))], 2)[0]
    assert t.state == "confirmed"            # promoted by SAM2+HDC evidence
    assert round(t.score_best, 2) == 0.66    # best cosine retained
    assert t.verdict_best == "MATCH_LOOSE"   # verdict at the best cosine
    assert t.pose_best == (180, -60, 0)      # pose at the best cosine
