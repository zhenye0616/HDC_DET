# Open operational Shahed-136/Geran-2 source audit

This directory is source staging only. Nothing here is segmented, entered into
the asset registry, added to a bank or evaluation corpus, or promoted. Both
source groups are reserved whole for held-out use, so no frame or derivative
from either event may later enter training or candidate-bank construction.

## Result

- Two byte-for-byte Wikimedia Commons originals were retained, totaling
  27,169,301 bytes. Their local SHA-256 values and pinned file-description
  revisions are recorded in `provenance.csv`.
- The Belgorod security-camera video is the only newly found open operational
  source with a recognizable Shahed-like outline. Frames 16 and 17 (zero-based,
  approximately 0.53-0.57 seconds) show a descending delta planform immediately
  before impact. Only one frame is mostly complete, the target is roughly
  70 by 50 pixels, and it is motion-blurred. The Commons page and linked event
  reporting identify it as a Shahed-136, but there is no primary technical or
  serial-number confirmation. It is a held-out diagnostic observation, not a
  clean positive memory.
- The State Border Guard Service of Ukraine video is unambiguously operational
  and explicitly CC BY 4.0. It does not, however, identify the target more
  specifically than a Russian kamikaze drone. Visual inspection of all 60
  seconds found only tiny thermal/spotlight blobs without a recoverable
  airframe boundary. It is retained only to make the negative result auditable.
- Therefore this sweep acquired **zero clean operational Shahed-136 bank
  exemplars** and **one low-resolution held-out diagnostic event**. Open data
  improves evaluation coverage here, but does not yet supply the clean positive
  geometry needed to improve the bank.

## Source-group reservation

| Source group | Exact originals | Reservation | Decision |
|---|---:|---|---|
| `commons_event_belgorod_security_camera_shahed_2024_11_05` | 1 | `held_out` | Diagnostic positive only; never bank content |
| `commons_event_dpsu_night_counter_uas_2023_10_17` | 1 | `held_out` | Provenance audit only; not typed or shape-resolved enough to be a positive |

The reservation applies to the physical event, not just these filenames. Any
mirror, edit, extracted frame, or later-discovered view of the same event must
inherit the same source group.

## License and identity evidence

The [Belgorod file page](https://commons.wikimedia.org/w/index.php?title=File:Russian_Shahed_drone_striking_a_building_in_Belgorod,_Russia,_2024-11-05.webm&oldid=1182217817)
marks the automatic security-camera footage public domain under its stated
Russian-law rationale. This is an explicit per-file Commons disposition, but it
is not a conventional Creative Commons grant. The identity assessment therefore
uses the visible delta planform plus the page's linked event reporting and stays
at moderate confidence.

The [Border Guard file page](https://commons.wikimedia.org/w/index.php?title=File:Hunting_for_Russian_drones_by_State_Border_Guard_Service_of_Ukraine_(2023-10-17).webm&oldid=1086739824)
licenses the exact video CC BY 4.0 and attributes it to the State Border Guard
Service of Ukraine. Its original description says only "Russian kamikaze
drones"; the Commons `Geran-2` category is not enough to silently upgrade that
to a confirmed Shahed-136 label.

## Rejected or unavailable sources

- Four CC BY 4.0 Border Guard photographs from the 6 September 2023 Odesa
  event were inspected. They show small broken components and label the family
  only as `Shahed-131/136`; they provide neither an intact outline nor
  Shahed-136-specific identity. The whole event was rejected and not copied
  into this staging set:
  [1](https://commons.wikimedia.org/wiki/File:Border_Guard_shot_down_four_Shaheds_during_an_attack_on_Odesa_Oblast,_2023.09.06_(1).jpg),
  [2](https://commons.wikimedia.org/wiki/File:Border_Guard_shot_down_four_Shaheds_during_an_attack_on_Odesa_Oblast,_2023.09.06_(2).jpg),
  [3](https://commons.wikimedia.org/wiki/File:Border_Guard_shot_down_four_Shaheds_during_an_attack_on_Odesa_Oblast,_2023.09.06_(3).jpg),
  and [4](https://commons.wikimedia.org/wiki/File:Border_Guard_shot_down_four_Shaheds_during_an_attack_on_Odesa_Oblast,_2023.09.06_(4).jpg).
- The direct `Shahed 136` and `Geran-2` Commons categories were exhausted.
  Apart from the already-curated displays and recovery event, their files are
  debris, components, aftermath, illustrations, or targets too small to yield a
  clean silhouette. Wikimedia search supplied the Belgorod clip above but no
  second clean operational event.
- DVIDS search produced public-domain Pacific Zircon debris photographs and
  identification graphics, not an intact aircraft or in-flight silhouette.
- The known The Sun, Kyiv Independent, UNITED24, and Oneindia operational
  YouTube pages returned no reusable license in a 2026-07-15 `yt-dlp` metadata
  check (`license=NA`). They were not downloaded or treated as open data. The
  previously shortlisted O Liberal clip was already frame-audited as CGI, not
  operational footage.
- Social-media reposts and official-publisher footage without an explicit
  reusable per-item license were excluded even when visually promising.

## Safe next use

If segmentation is authorized later, evaluate the Belgorod event exactly once
as a sealed held-out diagnostic group. Do not tune prompts, thresholds, masks,
or bank membership against it. The Border Guard video should remain audit-only
unless primary evidence establishes the exact aircraft and a genuinely
shape-resolved frame is found; the current file contains none.
