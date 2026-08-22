# Real-footage validation — T-72 on Portland pier vs render-only tank banks

Run date: 2026-07-30.
Source: user-supplied drone video (978 MB, 1080p30, 260 s; original full clip
not retained in the repository). A real
T-72-family MBT drives and parks on the pier. Two 20 s clips cut at 6 fps
eval sampling (120 observations each):

| clip | source window | aspect | tank size (processed 1024px frame) |
|---|---|---|---|
| `t72_pier_drive20s.mp4` | retained 20 s evaluation window | steep oblique (~45–60° elevation), driving | ~80 px |
| `t72_pier_close20s.mp4` | retained 20 s evaluation window | low oblique (~25–30°), barrel prominent | ~200 px |

Pipeline: standard leaned runtime (`scripts/track_video.py`, SAM2 video
predictor, one manual full-extent seed box, `--fps 6 --max-long-side 1024`).
Banks: `t72_v0` (2,027 render-only memories) and `bmp1_v0` (1,759),
both `--no-aug`, dedupe 0.9737. Seed boxes: drive `445 165 531 235`,
close `501 421 704 512` (frame 0).

## Results (thresholds 0.70 / 0.50)

| run | median | p90 | max | min | STRICT | LOOSE | REJ |
|---|---:|---:|---:|---:|---:|---:|---:|
| drive vs **t72_v0** | 0.669 | 0.710 | 0.783 | 0.595 | 25 | 95 | 0 |
| close vs **t72_v0** | 0.643 | 0.680 | 0.715 | 0.562 | 4 | 116 | 0 |
| drive vs bmp1_v0 | **0.719** | 0.786 | 0.818 | 0.424 | 68 | 42 | 10 |
| close vs bmp1_v0 | 0.431 | 0.513 | 0.587 | 0.374 | 0 | 23 | 97 |

## Findings

1. **Presence detection works on real footage.** The correct bank
   (`t72_v0`) held the real T-72 at MATCH_LOOSE-or-better on **240/240**
   observations across both aspects, zero dropouts, zero rejects. First
   real-photo validation for any render-only bank in this repo.
2. **Type identification is aspect-dependent.** At the low-elevation
   close aspect, dual-bank comparison separates cleanly and correctly
   (t72 0.643 vs bmp1 0.431, margin ≈ +0.21; bmp1 rejects 97/120). At the
   steep drive aspect, the **wrong bank wins**: bmp1_v0 median 0.719 >
   t72_v0 0.669 (68 vs 25 STRICT). A real T-72 seen steeply, at ~80 px,
   with real SAM boundary noise, reads as a generic tracked box — and the
   BMP-1's slab shape is the better generic-box template.
3. This confirms and *sharpens* the offline render prediction
   (cross-tank confusion concentrated at 15–60° elevated obliques;
   T-72 identity collapses when the barrel stops contributing): on real
   masks the failure appears even at ~80 px, not just ≤24 px.
4. Runtime decision gates `RUNTIME_RULE_NOT_LOCKED` on both banks (no
   locked `.rule.json`) — per-frame verdicts and the latched track are
   unaffected; qualification confirmation stays deliberately unavailable.

## Implication

Render-only banks are deployable today as single-class *presence*
detectors for armor. Cross-type identity (T-72 vs BMP-1) from steep
drone aspects is NOT achievable with per-frame max-cosine, even
dual-bank; a track-level aggregate that weights low-elevation/high-info
frames (where separation is decisive) is the credible path.

## Artifacts

- `*_t72bank.run.json` / `*_bmp1bank.run.json` — full per-frame records.
- `drive20s_t72bank.mp4`, `close20s_t72bank.mp4` — overlay renders
  (gitignored, on disk).
- Clips: `footage/clips/real/t72_pier_{drive,close}20s.mp4` (gitignored).
- Full source video: session scratchpad only (978 MB, not retained in repo).
