# Next Sprint: Automatic No-Training Point Lock

- Status: implementation brief, demo-grade scope
- Target: one T-72 `barrel_tip` landmark on easy scenes
- Decision boundary: point output is independent of HDC identity

## Outcome

Automatically find the visible barrel tip from the current video image, require
consistent evidence on consecutive frames, then keep the marker locked while
the point remains visible. No point-specific model, fine-tuning, or training is
allowed in this sprint.

The existing baked 3D annotation projection is a useful display baseline and
offline comparison, but it is not the implementation: it projects a bank pose
into the silhouette and does not observe the physical point in RGB. The
packaged sidecar is intentionally reduced to `barrel_tip`; the original
24-marker source can be regenerated from the checksum-pinned mesh and remains
generation provenance, not runtime payload. Only `barrel_tip` is in runtime
scope until one landmark passes the real-video gate.

## Hard Boundaries

- SAM2 continues to own the object mask and track id.
- HDC continues to own silhouette identity and confirmation.
- Point acquisition may read the RGB frame, SAM mask/bbox, and prior
  point-lock state. It may not read or change HDC score, verdict, pose,
  memory index, confirmation state, or bank contents.
- Point output is an additive explainer sidecar. No point confidence, lock, or
  failure can promote, demote, veto, or relabel HDC.
- No learned keypoint, pose, detector, or descriptor model; no network access
  or new checkpoint.
- Optimize for stable easy-scene demonstration, not generalization claims.

## Runtime Evidence

Use a padded ROI around the valid SAM bbox and preserve original RGB pixels.
The SAM mask is a spatial prior, not a hard crop: the padded ROI and a narrow
mask collar must remain searchable because a thin barrel can fall outside the
segmentation mask.

Build a frame-local candidate from classical evidence:

1. normalize grayscale contrast inside the padded ROI;
2. compute edges plus line segments (LSD or probabilistic Hough);
3. score protruding segments by normalized length, continuity, contrast on both
   sides, plausible attachment to the mask/hull collar, and an exposed distal
   endpoint;
4. return the distal endpoint, component scores, and confidence, or an explicit
   withhold reason when the evidence is ambiguous.

Do not use “inside the mask” alone as point evidence. Interior support can be
high at the wrong location, and the real barrel tip may be outside the mask.

## State Machine

The implementation has three operator-visible states:

`WITHHELD -> ACQUIRING -> LOCKED -> WITHHELD`

- `WITHHELD`: no marker. Wait for one valid candidate.
- `ACQUIRING`: require three strictly consecutive candidates above the
  confidence gate. In bbox-normalized coordinates they must describe the same
  endpoint (proposed maximum spread: 0.05 of bbox diagonal). Any invalid frame
  resets the hit count.
- `LOCKED`: initialize Shi-Tomasi features in a local patch and propagate them
  with pyramidal Lucas-Kanade flow. Fit a partial affine transform with RANSAC
  and transform the locked point. A fresh frame-local candidate may correct
  slow drift only when it agrees with the propagated point; it must never snap
  the lock to a competing endpoint.

Suggested demo defaults are `acquire_hits=3`, candidate confidence `>=0.65`, at
least 6 valid flow tracks, affine inlier ratio `>=0.60`, forward/backward flow
error `<=1.5 px`, and per-frame point jump `<=0.12` bbox diagonal. Put these in
one immutable config object so the run record can serialize the exact values.
They are starting values, not qualified thresholds.

## Visibility, Withhold, and Reset

Never render a stale dot. Hide and immediately reset on a hard loss: missing or
invalid SAM mask, changed SAM object id, point outside the frame/padded ROI, or
an invalid affine transform. Hide on the first soft evidence loss (too few
tracks, weak inlier ratio, high forward/backward error, low local contrast, or
candidate conflict); reset after two consecutive soft losses. Reacquisition
always requires three new consecutive hits.

Every hidden frame carries one closed-set reason, for example:

- `no_mask`
- `track_changed`
- `no_candidate`
- `ambiguous_candidate`
- `insufficient_flow`
- `affine_rejected`
- `candidate_conflict`
- `outside_roi`
- `low_contrast`

Unknown/error states fail closed as `internal_error`. They never emit a point.

## Payload and UI Contract

Add one optional frame field, kept separate from `part_points` during the
migration:

```json
{
  "point_lock": {
    "schema_version": 1,
    "point_name": "barrel_tip",
    "state": "LOCKED",
    "visible": true,
    "xy": [412.5, 188.0],
    "confidence": 0.78,
    "acquire_hits": 3,
    "source": "classical_rgb_geometry",
    "reason": null,
    "evidence": {
      "candidate": 0.74,
      "flow_tracks": 11,
      "affine_inlier_ratio": 0.82,
      "forward_backward_error": 0.7
    },
    "affects_hdc": false
  }
}
```

The server must forward this field through a closed allowlist. The real runtime
video overlay draws a dot only for `LOCKED && visible`; `ACQUIRING 2/3` and
withhold reasons appear as text without a dot. Clicking the live dot selects
`barrel_tip`, seeks/selects that real runtime frame, and opens its evidence.
Do not duplicate projected/locked points over the normalized HDC silhouette or
label classical evidence as an HDC match.

## Implementation Shape

- Add a pure `hdc_det.point_lock` module containing candidate extraction,
  visibility gates, affine-flow propagation, and the state machine.
- Feed it chronological `(frame, SAM mask, bbox, track_id)` observations only
  after the frame's HDC fields are fixed. Reject/reset non-monotonic input.
- Serialize through `trackio` and the server's public frame allowlist.
- Wire the console to streamed job data, not fixtures or a second video.
- Add a kill switch and an isolation test: disabling/enabling point lock must
  leave all pre-existing mask, HDC, confirmation, and run-decision fields
  byte-for-byte identical.
- Keep parameters and evidence deterministic so the same decoded frames replay
  to the same point records.

## Demo Acceptance Gate

Label visible/invisible spans and at least 30 visible barrel-tip frames in each
of `t72_pier_close20s.mp4` and `t72_pier_drive20s.mp4`. Report errors normalized
by SAM bbox diagonal. A demo candidate is ready only if the frozen defaults:

- acquire within 5 processed frames after the point becomes clearly visible;
- cover at least 80% of manually visible frames while locked;
- achieve median error `<=5%` and p90 error `<=10%` of bbox diagonal;
- produce no excursion over `20%` lasting two consecutive frames;
- render no locked dot on manually invisible frames;
- produce no lock on at least one easy no-tank/no-barrel negative clip;
- create no changes outside the additive point payload/UI; and
- pass a live UI replay of both 20-second clips with clickable evidence and
  truthful acquire/withhold/reset states.

These are sprint acceptance targets, not reported performance. If either real
clip fails, keep the feature labeled experimental and withheld by default;
record the failure before considering a learned keypoint model.
