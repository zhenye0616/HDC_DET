# Best models for segmenting drones / flying objects — research synthesis (2026-07-08)

> **Historical research snapshot.** Model availability and the runtime
> architecture have changed since this survey. It is retained as research
> provenance, not current implementation guidance.

Three-agent web sweep: (1) SAM family & successors, (2) drone/UAV-specific
methods, (3) open-vocab detectors as prompters. Constraint frame: Apple
Silicon (MPS), ~5 FPS, pipeline = motion ROI → crop+SR → SAM2 → HDC.

## Headline conclusions

1. **There is no off-the-shelf "drone segmentation model" that beats our
   architecture.** The community's canonical drone-seg recipe IS
   detector-box → SAM2 mask (UAVDB's ground-truth masks were generated
   exactly that way; Det-SAM2 productizes it). The stack is right; the
   robustness gap is in *temporal memory, prompt quality, and fine-tuning*.

2. **Biggest single lever: switch SAM2 from the per-frame
   `SAM2ImagePredictor` to the streaming `video predictor` (memory mode).**
   Every 2025-26 small/fast-object advance (SAMURAI, DAM4SAM/SAM2.1++,
   SAM2Long, HiM2SAM) is a wrapper on the video-predictor memory path. The
   7-slot rolling memory carries the target through the exact frames where
   we currently fail (blur, low contrast, tiny scale). Our motion tracker is
   a hand-rolled external version of this.

3. **SAM 3 (Meta, Nov 2025; 3.1 Mar 2026) is the highest-ceiling option but
   not adoptable on MPS today.** Promptable Concept Segmentation: text
   prompt "drone" → detect+segment+track all instances, one model. ~848M
   params, CUDA 12.6/H100-class, gated non-Apache license, no MPS story.
   Watch item / offline A-B only.

## Ranked recommendation

| Rank | Move | Cost | Why |
|---|---|---|---|
| 1 | **SAM2.1 video predictor + SAMURAI** (motion-aware memory + Kalman, training-free, drop-in on existing checkpoints), backbone hiera-**small** (A/B vs tiny) | Medium (pipeline refactor) | Purpose-built for small fast targets; zero retraining; subsumes part of motion.py's job |
| 2 | **LoRA fine-tune on UAVDB + Det-Fly** (+ optional HQ-SAM2 output token) | Low-medium (data + training run) | UAVDB (CC BY 4.0, github.com/wish44165/UAVDB) is the only public drone dataset with real masks (35²–166² px targets); ~18% relative gains reported for domain LoRA; HQ token (+0.5% params) targets mushy small-object boundaries directly |
| 3 | **YOLOE fine-tuned single-class on Det-Fly as box-prompter** (backstop/replacement for noisy motion ROIs) | Medium | Real-time, CoreML/Apple-Silicon path, emits boxes AND masks; open-vocab detectors collapse on aerial zero-shot (F1≈0.28) but the failure is vocabulary confusion — single-class fine-tune sidesteps it. NOTE: touches the "no YOLO runtime path" invariant — decision needed |
| 4 | **EfficientTAM** fallback backbone | Low | Only SAM2 successor with proven Apple-Silicon perf (~10 FPS on iPhone 15 Pro); use if video-predictor+small blows the 5 FPS budget |
| 5 | **YOLOMG-style motion-difference fusion** in the ROI front-end (reimplement, don't vendor — GPL-3.0, CUDA-only) | Higher | Learned motion+RGB fusion beats appearance-only on the smallest targets (ARD100); pairs with a trajectory-constraint FP filter in temporal.py (arXiv 2505.04917) |

Explicitly rejected for now: SAM 3 on-device (hardware/license), DAM4SAM
default config (19× latency, though it wins on Anti-UAV600), RT-DETR /
TransVisDrone / VideoSwin (latency), hunting Shahed-specific public weights
(none exist cleanly — the HDC silhouette bank remains the right mechanism
for the planform decision).

## Key evidence links

- SAMURAI arXiv 2411.11922 · DAM4SAM (CVPR'25, evaluated on Anti-UAV600)
  github.com/jovanavidenovic/DAM4SAM · SAM2Long · FMOX benchmark
  (arXiv 2512.09633, SAM2-tracker head-to-head on fast movers)
- EfficientTAM (ICCV'25) github.com/yformer/EfficientTAM · HQ-SAM
  github.com/SysCV/sam-hq
- UAVDB arXiv 2409.06490 · Det-SAM2 arXiv 2411.18977 · YOLOMG
  arXiv 2503.07115 + github.com/Irisky123/YOLOMG · Frame Dynamics
  (4th Anti-UAV Track-1 winner) arXiv 2505.04917 · survey arXiv 2504.11967
- SAM 3 github.com/facebookresearch/sam3 · YOLOE (Tsinghua; YOLOE-26S
  +11.4 AP over YOLO-World-S on LVIS) · open-vocab aerial transfer eval
  arXiv 2601.22164 (vocabulary size, not localization, is the failure mode)
- TRX-TCRNet (Sensors 2026, PMC12788262): 0.17-GFLOP temporal Reed-Xiaoli
  anomaly ROI proposer — cheap learning-free second proposer idea

## A/B results (2026-07-08, this machine, MPS, fps 6, long side 1024)

Metric: fresh pickup % = frames where SAM2 produced a mask accepted on the
drone that frame. Per-frame = current runtime (`track_video.py`); video
predictor = `vp_probe.py`, ONE seed box, no motion proposals afterwards.

| Clip | per-frame tiny | per-frame small | video-pred tiny |
|---|---|---|---|
| shahed_136 | 27.8% | 12.5% | **100%** (max gap 0) |
| gta5 042-049 | 0.0% | 19.0% | **100%** |
| gta5 106-113 | 42.9% | 14.3% | **100%** |
| mi8 segment (visible 0-16s)* | 3.1% | 0.0% | **96.9%** |

*mi8 clip since removed from footage/ by user; numbers kept for reference.
Speed: video predictor 3.4-3.6 FPS on MPS with hiera-tiny (probe includes a
JPEG round-trip; integrated path should be faster). Masks visually verified
locked on target down to ~30 px specks; zero blown masks.

Conclusions: (a) tiny→small is NOT the fix — inconsistent, sometimes worse;
(b) the per-frame image-predictor architecture is the bottleneck; (c) the
video predictor with memory delivers near-total pickup with the SAME tiny
checkpoint. Proceed with pipeline integration + SAMURAI layer.

## Preprocessing-cost isolation (2026-07-08, preproc_probe.py)

Same tiny checkpoint. `preproc_probe.py` = the runtime's two preprocessing
stages (motion ROI -> crop-zoom) feeding SAM2, NOTHING after (no HDC, no
point-match, no track gates). On-drone = any raw SAM2 mask with IoU>=0.3 vs
the (visually verified) video-predictor bbox that frame.

| Clip | on-drone masks | ROIs off-drone | no ROI at all | ROI on drone, mask missed | seeded video-pred |
|---|---|---|---|---|---|
| shahed_136 | 38% | 35% | 0% | 27% | 100% |
| gta5 042-049 | 59% | 29% | 7% | 5% | 100% |
| gta5 106-113 | 12% | 63% | 7% | 17% | 100% |

SAM2 emitted masks on 92-96% of frames — mostly on the WRONG objects
(terrain parallax, overlays). Preprocessing costs 40-90 pts of pickup;
dominant failure is motion ROIs landing off-target, secondary is prompt
geometry on a correct ROI. Segmentation itself is not the problem.

## Seeded segmentation + raw HDC bank query (2026-07-09, vp_probe.py --hdc)

Perfect masks (100% pickup) fed straight to bank.query — no point-match, no
temporal, raw full-frame silhouettes (not the SR crop the thresholds were
calibrated on).

| Clip | STRICT | LOOSE | REJECT | score mean / p90 / max |
|---|---|---|---|---|
| shahed_136 (real) | 9 (14%) | 25 (38%) | 32 (48%) | 0.61 / 0.71 / 0.77 |
| gta5 042-049 | 0 | 1 | 40 (98%) | 0.47 / 0.56 / 0.61 |
| gta5 106-113 | 0 | 2 | 39 (95%) | 0.45 / 0.56 / 0.65 |

Verdicts track ASPECT, not mask quality: planform/side views go strict
(136 rows 32-40 cluster), edge-on/rear-quarter views reject even with a
perfect mask. GTA clips are mostly rear-aspect + a game-proportioned model
-> near-total reject (prior hand-ROI max 0.43; perfect masks raise max to
0.65 — still under loose most frames). Conclusion: with segmentation solved,
the identification bottleneck is bank pose coverage (rear/edge-on aspects),
not silhouette extraction.

## Seg+HDC at the clean-scene default (2026-07-09, loose 0.50)

LOOSE_THRESHOLD default dropped 0.60 -> 0.50 (env-overridable HDC_LOOSE /
HDC_STRICT) for the clean-scene seeded regime. Same three clips, seeded
segmentation + bank.query only (runs: footage/runs/seg_hdc/seg_hdc_050_*):

| Clip | identified (loose+) | STRICT | REJECT | note |
|---|---|---|---|---|
| shahed_136 (real) | **94%** (was 52% @0.60) | 12% | 6% | ALL 4 rejects are the terminal-dive frames (drone clipped behind a building at impact) — every clean airborne frame identifies |
| gta5 042-049 | 34% | 0 | 66% | game-model mismatch, threshold-insensitive |
| gta5 106-113 | 24% | 0 | 76% | same |

Open check: gliding-bird negatives vs the 0.50 band (bird clips culled from
footage/; re-pull from shortlist section D when needed).

## Suggested order of attack

1. A/B `hiera-small` vs `tiny` checkpoint on bench_detect (checkpoint swap,
   zero code).
2. Prototype the SAM2 video-predictor path (init from motion ROI, propagate)
   and benchmark vs the current per-frame loop on the Shahed clips.
3. Layer SAMURAI on the video predictor.
4. Download UAVDB; use as mask-quality benchmark first, LoRA fine-tune second.
5. Decide the YOLOE-prompter question (invariant discussion), then EfficientTAM
   only if latency forces it.
