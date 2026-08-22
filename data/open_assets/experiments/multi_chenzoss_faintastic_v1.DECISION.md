# Chenzoss + Faintastic candidate decision

**Decision:** retain as a research artifact; do not promote to the live bank.

**Decision date:** 2026-07-15

## Scope and evidence

This decision compares the existing Chenzoss render-only baseline with the
candidate that adds the audited Faintastic geometry. Both evaluations use the
exact-cosine representation, clean render memories only, the same query-quality
gate, and the same fixed descriptive thresholds (`0.50` loose, `0.70` strict).

- Baseline active render memories: `2,884`
- Candidate active render memories: `5,681` (`2,884` Chenzoss + `2,797`
  Faintastic)
- Candidate bank SHA-256:
  `6d46b21a3e4e05ff92cbb70127852b14603959d7177c19b37fbde7a48c431f36`
- Candidate build-config SHA-256:
  `3bc4020c361f2b66d79d1aa02ea6583006bb787e8322462e8d1623eca97441cc`
- V1 frozen-corpus manifest SHA-256:
  `eb820bd0b729700f8e402272498fb53c8d9e1ba27d167d839cb4bb0d3bd8e250`
- V1 frozen mask-set SHA-256:
  `4810ce61e7157114ee3dc1e5bc6edc0b1437d4116d53a369e9cd2e2ad271b13f`
- Open-v2 frozen-corpus manifest SHA-256:
  `8d85d5a2f30412f813410a81b4cfff94476593c72da61a2f6be7f5dc7e8961c6`
- Open-v2 frozen mask-set SHA-256:
  `a607cb926e1e740878a58bc293bae878dca61331e1b14a867113e0ee97f3e03a`

The v1 and open-v2 frozen corpora were read only and remain unchanged. The
candidate was evaluated in `data/open_assets/experiments/`; it was not copied
to `data/bank.npz`.

The primary quality-qualified populations are 50 Shahed positives and 49
confusers for v1, and the same 50 positives plus 53 confusers for open-v2.
Four additional positive masks are retained in each corpus but excluded from
primary metrics by the predeclared mask-quality gate.

## Max-over-bank result

| Qualified primary metric | Chenzoss only | Chenzoss + Faintastic | Change |
|---|---:|---:|---:|
| V1 AUC | 0.796735 | 0.775102 | -0.021633 |
| V1 recall at `0.50` | 29/50 (58.0%) | 29/50 (58.0%) | none |
| V1 FPR at `0.50` | 9/49 (18.37%) | 12/49 (24.49%) | +6.12 pp |
| Open-v2 AUC | 0.810189 | 0.784151 | -0.026038 |
| Open-v2 recall at `0.50` | 29/50 (58.0%) | 29/50 (58.0%) | none |
| Open-v2 FPR at `0.50` | 9/53 (16.98%) | 13/53 (24.53%) | +7.55 pp |

At `0.70`, neither bank retrieves a qualified positive and neither produces a
false positive. That operating point therefore supplies no useful recall.

Adding memories under a max rule cannot lower any query score. Faintastic wins
and raises the score for 18/50 positives, with a mean increase of `0.009891`.
It also raises 28/49 v1 confusers, with the larger mean increase of `0.017459`.
On open-v2 it raises 32/53 confusers by `0.019067` on average. The additional
geometry therefore benefits confusers more than positives.

### Positive source groups at `0.50`

| Source group | Mean score change | Recall before | Recall after |
|---|---:|---:|---:|
| `alarabiya_dhiqar` | +0.005319 | 9/12 | 9/12 |
| `cnn_getty` | 0 | 8/8 | 8/8 |
| `cnn_salalah` | +0.014068 | 0/10 | 0/10 |
| `roadside_det` | +0.026226 | 1/8 | 1/8 |
| `singularity_master` | +0.006686 | 11/12 | 11/12 |

Source-group macro recall remains `55.83%`. The worst positive group remains
Salalah at `0%` recall.

### Negative source groups at `0.50`

| Source group | FPR before | FPR after |
|---|---:|---:|
| `gta042` | 4/12 (33.33%) | 5/12 (41.67%) |
| `gta106` | 5/12 (41.67%) | 6/12 (50.00%) |
| `mixkit_1706_original` | 0/12 | 1/12 (8.33%) |
| `pexels_4393703_original` | 0/12 | 0/12 |
| `webphoto2_shahed238_01` | 0/1 | 0/1 |
| `halmstad_airplane_local_undocumented` (open-v2 only) | 0/3 | 1/3 (33.33%) |
| `halmstad_airplane_youtube_SK678387` (open-v2 only) | 0/1 | 0/1 |

Worst-group FPR rises from `41.67%` to `50.00%`. The new false positives are:

- GTA042 synthetic non-Shahed UAV: `0.400741 -> 0.513345`
- GTA106 synthetic non-Shahed UAV: `0.483655 -> 0.542979`
- Mixkit raptor: `0.475033 -> 0.509547`
- Open-v2 additionally, a Halmstad fixed-wing airplane:
  `0.383707 -> 0.502351`

At a descriptive same-corpus oracle operating point of at most 5% FPR,
Chenzoss-only retrieves 18/50 positives while the two-mesh max retrieves
17/50. Worst-group positive recall remains zero. These oracle thresholds are
diagnostic and must not be deployed.

## Two-lineage consensus result

The second audited lineage makes true cross-lineage scoring mechanically
available. It does not make the current consensus rule operationally useful.

| Qualified metric | Two-mesh max | Two-lineage consensus |
|---|---:|---:|
| V1 AUC | 0.775102 | 0.788571 |
| Open-v2 AUC | 0.784151 | 0.804528 |
| V1 recall at descriptive same-corpus <=5% FPR | 17/50 (34%) | 1/50 (2%) |
| Open-v2 recall at descriptive same-corpus <=5% FPR | 17/50 (34%) | 1/50 (2%) |

Consensus improves broad ranking relative to the two-mesh max, but remains
below Chenzoss-only AUC by `0.008163` on v1 and `0.005660` on open-v2. Its
highest confuser score (`0.839776`) exceeds its highest positive score
(`0.810208`), so its high-precision tail is unusable.

Every quality-qualified query, including every confuser, obtains two-lineage
support and five neighboring-pose supports. On v1 the isolated-spike heuristic
flags 10 positives but only 3 confusers; open-v2 adds one flagged confuser.
The evidence therefore contradicts the assumption that true Shaheds form
supported neighborhoods while confusers are normally isolated spikes.

The consensus operating points in the reports are same-corpus oracle values.
They are not calibrated thresholds and no deployable consensus threshold is
declared by this decision.

## Promotion-gate disposition

| Rule | Disposition | Evidence |
|---|---|---|
| 1. Clean, confirmed, reviewed, hash-bound positive memories | Pass | The candidate contains accepted clean renders from registry-bound Shahed-136 meshes. |
| 2. At least two independently audited geometry lineages | Pass | `chenzoss_af8ac3d` and `faintastic_bc87541` are both accepted by the candidate build. |
| 3. No bank/benchmark source-group overlap | Pass | Both max-score evaluations report an empty overlap and fail-closed leakage policy. |
| 4. Better source-group-held-out recall without worst-group regression | **Fail** | Recall does not improve, AUC falls, and worst-group FPR rises to 50%. |
| 5. Calibrate on separate groups, report once on untouched groups | **Fail** | No candidate threshold has been learned on calibration groups and tested once on untouched evaluation groups. |
| 6. No degraded masks stored as memories | Pass | The build is clean, render-only, with `include_aug=false`. |

Rules 4 and 5 block promotion. The candidate bank and consensus artifacts
remain available for diagnosis and future decision-rule research, but no live
bank bytes or production thresholds change.
