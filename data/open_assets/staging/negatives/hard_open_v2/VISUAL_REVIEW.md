# Hard-confuser mask review v1

Status: **reviewed staging only**. No mask in this directory is part of the
live bank, a calibration split, or a frozen evaluation corpus.

## Result

Nine SAM2 mask candidates were generated from eight exact raster originals and
one pinned raster derivative of the licensed Shahed-131 SVG. Human inspection
retained two clean full-planform candidates, kept two additional masks for
explicitly partial/occluded diagnostics, and rejected five contaminated masks.

| Disposition | Count | Assets |
|---|---:|---|
| `visual_pass` | 2 | Shahed-131 technical planform; KUB-E display |
| `diagnostic_only` | 2 | clipped Lancet nose-on view; mount-occluded Harop |
| `visual_reject` | 5 | DIA composite; Shahed-238; Lancet oblique; Harpy; ZALA 421-16 |

The exact decisions and mask hashes are in `reviews_v1.csv`. Every row keeps
both `evaluation_inclusion_authorized=false` and
`bank_inclusion_authorized=false`; a separate freeze policy is required before
any future benchmark use.

All nine masks passed the existing automated mask-quality flag. Five still
failed visual review because the flag cannot recognize semantic contamination,
support hardware, clipped geometry, or large segmentation holes. It is useful
as a basic corruption check, not an acceptance decision.

## Decisive Shahed-131 result

The clean top-planform Shahed-131 mask is a true negative under the confirmed
Shahed-136-only requirement. It matches every current bank above the nominal
strict `0.70` threshold:

| Read-only bank | Bank SHA-256 | Max score |
|---|---|---:|
| Live HDC/RFF | `f75cc80388654339faa1cd81d89d1acae7ad4fd7af52187ac94db63ccd322ab5` | 0.755587 |
| Clean exact-cosine | `2c7d7bb1c2a0a9bff2378df3d708d635745b2c5b2537a1a0e0531deeb3973474` | 0.755593 |
| Chenzoss + Faintastic research candidate | `6d46b21a3e4e05ff92cbb70127852b14603959d7177c19b37fbde7a48c431f36` | 0.773896 |
| Train-enriched exact-cosine | `3017a34926241d07558c5e9da0f8fafca167342b09ed936ba8174a215b0f3bb7` | 0.755593 |

The clean exact bank's winner is its Shahed-136 orthographic drawing memory;
the two-mesh winner is the Faintastic render lineage. The corresponding exact
input cosines are `0.929937` and `0.935920`.

This is not fixed by changing gamma or moving a threshold. Those operations
only remap the same ordering. With scale removed and only a filled silhouette
retained, a close-family Shahed-131 planform can be more similar to stored
Shahed-136 exemplars than difficult real Shahed-136 observations are. A
Shahed-136-only guarantee therefore needs additional evidence beyond this
single normalized silhouette: for example metric scale, temporal multi-view
shape, visible construction details, or another sensor/modality.

## Other reviewed diagnostic scores

These values are staging diagnostics, not frozen-corpus metrics or calibrated
operating points.

| Reviewed mask | Disposition | Live | Clean exact | Two-mesh | Train-enriched |
|---|---|---:|---:|---:|---:|
| Shahed-131 drawing | pass | 0.755587 | 0.755593 | 0.773896 | 0.755593 |
| KUB-E | pass | 0.488055 | 0.494383 | 0.492839 | 0.494383 |
| Lancet nose-on | diagnostic | 0.291830 | 0.271253 | 0.273153 | 0.271253 |
| Harop rear-oblique | diagnostic | 0.246477 | 0.240347 | 0.241368 | 0.240347 |

KUB-E sits immediately below the loose `0.50` threshold, so small boundary or
pose changes may cross it. The Lancet and Harop observations are useful
occlusion/partial-shape checks but are not the current hard boundary.

## Pinned evidence

- Source registry SHA-256:
  `555ebc7c6b92282b6a89f7465436455377a88427dfa8235d54e3adfd6f5b12fc`
- Prompt CSV SHA-256:
  `9518811a01f515311e52028d1d5982a85831adcb96b5f1cb0ec2fa050baa9915`
- Generated manifest SHA-256:
  `a23996044052c2b7c14d682f6124b2682c9aab5093e0e2a32540018970880f8d`
- Review CSV SHA-256:
  `687a16e3d88d5813c98daa4c4852af3877c0f027219feca680fd9c15c901da50`
- Contact-sheet SHA-256:
  `38272e40654f07c80a9ad72c3208c2cc59ee6828685d339ada91a580397fcb57`
- SAM2 checkpoint SHA-256:
  `6d1aa6f30de5c92224f8172114de081d104bbd23dd9dc5c58996f0cad5dc4d38`

The Shahed-131 PNG derivative is bound to its exact SVG parent, shares the same
source group, and was reproduced byte-for-byte in two Quick Look runs on
macOS 26.4.1 build 25E253. It is geometry evidence, not a real observation and
not an independent source group.
