# Test-footage shortlist (2026-07-05)

> **Historical acquisition shortlist.** Links and availability are not
> continuously maintained. Current checked-in/local corpus policy lives in
> `footage/README.md` and `docs/ARTIFACT_POLICY.md`.

Curated from a 4-agent web sweep. Baseline to beat: `shahed_136.mp4`
(1920x1080, 24fps, 12s / 297 frames). All links verified live at sweep time;
YouTube metadata confirmed via yt-dlp.

## A. Real Shahed footage (primary positive clips) — retrieve via yt-dlp

| Pick | URL | Specs | Why |
|---|---|---|---|
| **1. Mi-8 crew hunts 12 Shaheds** (The Sun) | https://www.youtube.com/watch?v=t0HnoqZoFzo | 1080p, 1:53, daytime | Camera actively TRACKS drones from a moving platform, multiple targets, varied range — exercises stabilization + camera-lock fix + multi-target capacity. News lower-thirds also stress the overlay suppression. |
| **2. RAW stockshots Shahed-136/Geran-2** (O Liberal) | https://www.youtube.com/watch?v=3Ooa2fxpdqY | **720p**, 1:24, daytime | Cleanest uninterrupted flight footage, no voiceover/transitions. Below baseline res — treat as content-quality, not resolution, upgrade. |
| 3. Kyiv Independent interceptor doc | https://www.youtube.com/watch?v=2ZOKB97Ta-M | **4K**, 17:33, night | Highest-res source found; FPV interceptor chase segments. Night regime; doc structure — clip out segments. |
| 4. UNITED24 night interceptors | https://www.youtube.com/watch?v=svbkgFULP7g | 4K, 8:25, night | Second night/thermal source. |
| 5. F-16 destroys Shahed midair (Oneindia) | https://www.youtube.com/watch?v=ytqejr4kR6c | 1080p, 3:12 | Short usable sky-tracking segments; heavy overlays. |

Update (2026-07-15): Wikimedia Commons has one reusable low-resolution
Belgorod security-camera impact clip with two visible pre-impact delta frames.
It is sealed as a held-out diagnostic event, not a clean bank source; see
`data/open_assets/staging/positives/operational_open_v2/AUDIT.md`. Commons still
has no clean, strongly identified operational Shahed-136 flight exemplar.

## B. Public-domain HD planform proxies (DVIDS, free account for download)

| Pick | URL | Specs | Why |
|---|---|---|---|
| **1. BQM-167 target-drone launch** | https://www.dvidshub.net/video/456955/bqm-167-target-drone-launch | 1080p, 4:12, PD | Longest clean small-fixed-wing-vs-sky footage; swept wing, not delta. |
| 2. BQM-167A WSEP launch | https://www.dvidshub.net/video/783994/bqm-167a-subscale-aerial-target-launch | 1080p, 1:30, PD | Same airframe, tracked against open sky. |
| 3. RQ-7B Shadow flight demo | https://www.dvidshub.net/video/493473/rq-7b-shadow-flight-demonstration | 1080p, 4:01, PD | Twin-boom planform (weak silhouette match); includes interviews. |
| 4. Pixabay "rc airplane" pool | https://pixabay.com/videos/search/rc%20airplane/ | ~506 clips, free | Hand-pick 1-2 true delta/flying-wing RC clips — closest planform analog available. Bot-blocked; browse manually. |

X-45/X-47B flying-wing footage on Wikimedia is 320x240 — silhouette reference only.

## C. Annotated datasets (feed `bench_detect.py` after GT conversion)

| Dataset | Access | Why |
|---|---|---|
| **MMFW-UAV** — https://www.nature.com/articles/s41597-025-04482-2 | Open, CC BY-NC-ND | The only large public FIXED-WING set (12 variants, 147k annotated frames, 4K RGB zoom + wide + thermal, multi-view). Best planform analog with GT. Benchmark-only license. |
| **Anti-UAV 300/410/600** — https://github.com/ZhaoJ9014/Anti-UAV | Open download | Largest benchmark; per-frame boxes + existence flags (scores recall AND false alarms on target-absent frames). 410/600 IR-only; multirotor. |
| DUT Anti-UAV — https://github.com/wangdongdut/DUT-Anti-UAV | Open, MIT | RGB, 20 tracking videos + 10k images, heavy background clutter. |
| **Halmstad** — https://github.com/DroneDetectionThesis/Drone-detection-dataset | Open | 650 videos with LABELED Airplane/Bird/Drone/Helicopter classes — scored cross-class confusion. GT is MATLAB .mat (ingest cost). |
| Drone-vs-Bird — https://github.com/wosdetc/challenge | **Email DUA** (wosdetc@googlegroups.com) | Standard bird-confusion benchmark; unannotated birds = measurable FPs; 2,750 no-drone test images. Start the DUA early. |
| ARD-MAV / MAV-VID / USC MCL | Open | Air-to-air moving-camera, small-target, and sanity sets respectively; all multirotor. |

## D. Negatives (FP side of bench_detect.py) — minimal covering set, downloadable now

1. Gliding raptor (THE classic drone FP): https://mixkit.co/free-stock-video/eagle/ (Mixkit, free)
2. Silhouette flock vs bright sky: https://www.pexels.com/video/flock-of-birds-flying-against-beautiful-sunset-sky-5451222/
3. Flock vs cloudy sky (verified): https://www.pexels.com/video/flock-of-birds-flying-6248337/
4. Helicopter vs sky (verified): https://www.pexels.com/video/a-helicopter-flying-in-the-sky-4393703/
5. Airliner + contrail: https://www.videvo.net/video/airplane-and-contrail/3902/
6. Cloud motion/time-lapse: https://pixabay.com/videos/sky-cloud-time-lapse-blue-weather-19050/
7. Paraglider: https://pixabay.com/videos/paraglider-paragliding-parachute-49509/
8. Near-lens insects (sensor junk): https://pixabay.com/videos/search/flying%20insect/

Pexels/Pixabay/Mixkit: royalty-free, no attribution. Pixabay/Videvo pages
bot-blocked during verification (403) — click-verify before download.

## Acquired 2026-07-06 (in `footage/`, gitignored via `*.mp4`)

- `positives/shahed_mi8_hunt_t0HnoqZoFzo.mp4` — A1, 1920x1080 AV1 23.98fps, 113s, 2714 frames. OpenCV decode verified.
  **Content caveat found on first run:** news COMPILATION — only 0:00-26.35
  is the Mi-8/Shahed segment; the rest is unrelated Kherson strike footage.
  Trimmed 2026-07-06 (scene change at ~26.4s, boundary frames verified):
  - `positives/shahed_mi8_segment.mp4` — 1920x1080 h264, 26.36s. The usable
    Shahed positive. First `track_video.py` run confirmed a track at video
    frames 80-204 (peak MATCH_LOOSE 0.689) inside this segment; drone is
    shot down at ~16s (smoke), so GT should end there.
  - `negatives/kherson_strikes_hardneg.mp4` — 1920x1080 h264, 86.7s. Kherson
    ground-strike remainder kept as a hard-negative sequence (moving
    lower-thirds, smoke, drone-cam ground clutter). First run: ~20 tentative
    tracks, many MATCH_LOOSE, ZERO confirmed — confirm gate held.
- `positives/shahed_raw_stockshots_3Ooa2fxpdqY.mp4` — A2, 1280x720 AV1 25fps, 84s, 2101 frames. OpenCV decode verified.
  **Content caveat (2026-07-08, frame-scan verified): the ENTIRE clip is a CGI
  turntable animation of a Shahed model with a scale-figure overlay — zero
  flight footage. Not usable as a detection positive; keep only as a
  silhouette/pose reference. The "cleanest flight footage" description above
  is wrong.**
- `sources/confusers/eagle-gliding-in-a-clear-sky-bottom-view-1706.mp4` — D1,
  1280x720, 23.5s; reacquired and hash-registered 2026-07-15.
- `sources/confusers/flock-of-birds-flying-against-beautiful-sunset-sky-5451222.mp4`
  — D2, 1920x1080, 18.5s; reacquired and hash-registered 2026-07-15.
- `sources/confusers/flock-of-birds-flying-6248337.mp4` — D3, 1280x720,
  32.7s; reacquired and hash-registered 2026-07-15.
- `sources/confusers/a-helicopter-flying-in-the-sky-4393703.mp4` — D4,
  **1080x1920 portrait**, 13.7s; reacquired and hash-registered 2026-07-15.

The authoritative paths, source URLs, license notes, and SHA-256 values now
live in `data/evaluation/sources.csv`.

Not acquired: DVIDS B1/B2 (needs free-account login), Pixabay D6/D7/D8 and
Videvo D5 (bot-blocked, manual click-download), datasets C (separate ingest).

## Suggested acquisition order

1. `yt-dlp -f "bv*[height<=1080]+ba/b" <A1, A2>` — immediate baseline upgrades.
2. DVIDS account -> B1/B2 (public domain, safe to redistribute in demos).
3. Negative covering set D1-D8 -> `--negative` manifest entries.
4. MMFW-UAV + Anti-UAV download; convert GT to bench JSON.
5. Send Drone-vs-Bird DUA email (longest lead time).
6. A3 (4K night) when the night/IR regime becomes a goal.
