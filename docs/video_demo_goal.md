# Shahed-family several-video demo goal

## Current outcome

The current live bank is retained unchanged. A source-separated development
replay selected a locked video rule of **score >= 0.59, three hits in five
observations**. Runtime confirmation also requires at least five usable masks,
a native silhouette at least 16 pixels across, and at least 90% of foreground
pixels in the largest connected component. Sampling is locked to 6 FPS.

This is a practical demo milestone, not a production or universal-recognition
claim. The replay sources were kept separate for tuning and selection, but all
rows had been examined in earlier development work, so the replay is not a
pristine holdout.

## What passed

The retained live bank detects three eligible positive clips across the two
splits:

- Al Arabiya operational Shahed clip (calibration)
- Singularity synthetic trio clip (calibration)
- Getty real planform clip (locked replay)

It produces zero sustained alerts on four eligible negative clips:

- GTA042 and GTA106 (one shared GTA acquisition family)
- Mixkit eagle
- Pexels helicopter

The required F-16 sanity mask scores 0.369, safely below the 0.59 operational
threshold. The clean KUB-E mask scores 0.488 and the four reviewed Halmstad
airplane masks score between 0.287 and 0.433.

The two-mesh candidate also passes the demo gate, but it does not improve the
video result. The incumbent wins the declared tie-break, so `data/bank.npz`
remains byte-for-byte unchanged at SHA-256
`f75cc80388654339faa1cd81d89d1acae7ad4fd7af52187ac94db63ccd322ab5`.

## What did not pass

The stricter first gate required both Getty and Salalah. No candidate passed
it. The live bank detects Getty but misses the low-contrast Salalah clip;
Salalah has six usable observations, four quality misses, and a best supported
score of 0.509. The roadside clip is correctly reported as insufficient
evidence because every mask is below 16 pixels.

That failed result is preserved separately. The demo gate does not retune the
threshold using Salalah; it changes only the promotion requirement to match the
stated near-term goal: work on several videos, include at least one replay-only
real positive, and allow zero sustained replay negatives.

## Evidence chain

- Practical policy: `data/evaluation/shahed_family_video_demo_v1.policy.json`
- Calibration lock: `data/evaluation/shahed_family_video_demo_v1.calibration_lock.json`
- Locked replay: `data/evaluation/shahed_family_video_demo_v1.heldout_replay.json`
- Stricter failed replay: `data/evaluation/shahed_family_video_mvp_v1.heldout_replay.json`
- Promoted runtime rule: `data/video_rule.json`
- F-16 provenance and review: `data/open_assets/staging/negatives/fighter_sanity_v1/`

## Next quality step

Do not tune gamma or add degraded memories next. The highest-leverage next
work is new, independent operational Shahed video tracks—especially small,
low-contrast, oblique cases similar to Salalah—plus complete fixed-wing and
flock negative tracks. Those sources can become a genuinely untouched test set
for the next rule or bank revision.
