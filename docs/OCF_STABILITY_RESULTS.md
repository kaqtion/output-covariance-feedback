**OCF stability study — results, 14 September 2026**

The study ran the [locked configuration](../configs/transfer/ocf_stability.json) without deviation: 135 arm runs over 27 BP-backbone cells (three backbones × target seeds 10–18) at 500 images per class, scored on a validation split of the CIFAR-10 training partition. It launched at 03:15 UTC, after the [launch record](../configs/transfer/ocf_stability_launch_record.json), and finished at 12:34 UTC (9.3 hours) with no resume.

- **Hashes:** the manifest's protocol and code hashes match the launch record.
- **Audit:** the [audit](../runs/ocf_stability/audit.json) verified 35 code files and three backbone checkpoints. It reproduced the validation split, confirmed that no target subset used it, and recomputed all 135 final metrics from saved scores. No run was non-finite.
- **Protected data:** the development, assessment and official test partitions were not evaluated.

**Declared selection: `ocf_cosine` at a fixed epoch 20.** Its mean scoring-half gain over head-only was **+8.56 ± 3.24 points** (median +9.24), with 1 failure in 27 cells (`bp_s2` t15, −6.36). The declared script wrote the [selection record](../runs/ocf_stability/selection.json) once. The gain is selection-biased and, as declared, stage 3 re-estimates it on the development partition.

**The selection was decided within noise.** fc3-only OCF had no failures and the tightest spread, and missed the tie window by 0.04 point.

**Recipes (scoring-half gain over head-only, points; failure = below −2.3)**

| Recipe | Mean ± sd | Median | 10th percentile | Worst cell | Failures (`bp_s1`/`bp_s2`/`bp_s3`) | Eligible |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| Constant, fixed | +5.49 ± 9.36 | +8.60 | +0.70 | −28.36 | 2 (1/0/1) | no: failures above the cap |
| Constant, early-stopped | +8.01 ± 2.27 | +8.84 | +5.84 | +0.40 | 0 | yes |
| **Cosine, fixed** | **+8.56 ± 3.24** | +9.24 | +7.23 | −6.36 | 1 (0/1/0) | **yes; selected** |
| Cosine, early-stopped | +8.61 ± 2.99 | +9.28 | +6.90 | −4.84 | 1 (0/1/0) | yes |
| Conv2 norm cap, fixed | +7.67 ± 2.82 | +7.76 | +5.75 | −3.44 | 1 (1/0/0) | yes |
| Conv2 norm cap, early-stopped | +8.12 ± 2.14 | +8.52 | +6.22 | +1.84 | 0 | yes |
| fc3-only, fixed | +8.32 ± 0.92 | +8.52 | +6.97 | +6.44 | 0 | yes |
| fc3-only, early-stopped | +8.31 ± 0.72 | +8.48 | +7.37 | +7.08 | 0 | yes |

Head-only averaged 45.31% on the scoring half.

**Why cosine was selected.**
- **Best mean:** the best eligible mean was cosine early-stopped (+8.61), so the declared tie window covered means of at least +8.36.
- **Tie-break:** both cosine recipes fell in the window with 1 failure each, and the fixed recipe wins ties.
- **fc3-only:** at +8.32 and +8.31 it fell just outside the window.
- **Paired difference:** cosine minus fc3-only (fixed) was +0.24 ± 2.95 points per cell (naive standard error 0.57), with cosine ahead in 20/27 cells. By backbone the difference was +0.65, −0.86 and +0.93. The two means cannot be distinguished.

**Mean gain by backbone (points)**

| Recipe | `bp_s1` | `bp_s2` | `bp_s3` |
| --- | ---: | ---: | ---: |
| Constant, fixed / early-stopped | +4.40 / +7.56 | +7.27 / +8.39 | +4.80 / +8.08 |
| Cosine, fixed / early-stopped | +8.72 / +8.83 | +7.48 / +7.44 | +9.49 / +9.55 |
| Conv2 norm cap, fixed / early-stopped | +6.19 / +7.27 | +8.25 / +8.50 | +8.56 / +8.59 |
| fc3-only, fixed / early-stopped | +8.07 / +7.98 | +8.34 / +8.34 | +8.56 / +8.60 |

**Mean scoring-half accuracy by epoch (%)**

| Arm | 0 | 2 | 4 | 6 | 8 | 10 | 12 | 14 | 16 | 18 | 20 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Head-only | 45.16 | 45.32 | 45.33 | 45.36 | 45.34 | 45.31 | — | — | — | — | — |
| Constant | 45.16 | 45.10 | 48.91 | 50.53 | 50.79 | 51.49 | 51.74 | 51.35 | 51.17 | 51.23 | 50.80 |
| Cosine | 45.16 | 45.24 | 49.08 | 51.33 | 51.48 | 52.81 | 53.18 | 53.56 | 53.73 | 53.83 | 53.87 |
| Conv2 norm cap | 45.16 | 45.69 | 49.42 | 50.94 | 51.72 | 52.19 | 52.77 | 52.51 | 53.07 | 53.32 | 52.98 |
| fc3-only | 45.16 | 50.13 | 52.22 | 53.06 | 52.93 | 53.63 | 53.57 | 53.66 | 53.67 | 53.49 | 53.63 |

**Failed cells** (five failed recipes in four rows; cosine's fixed and early-stopped recipes failed in the same cell)

| Recipe, cell | Gain | Scoring-half trajectory | Final conv2 norm | Final fc3 never active | Early-stopped recipe |
| --- | ---: | --- | ---: | ---: | --- |
| Constant, `bp_s1` t13 | −23.04 | 46.1 at epoch 2, 41.9 at 6, 25.6 at 10, 22.6 at 20 | 2.26 | 0.992 | +0.40 (epoch 4) |
| Constant, `bp_s3` t15 | −28.36 | 47.2 at epoch 10, 40.6 at 14, 28.0 at 16, 16.6 at 20 | 2.33 | 0.983 | +2.20 (epoch 10) |
| Cosine, `bp_s2` t15 | −6.36 | 41.5 at epoch 2, 23.1 at 4, recovering to 40.0 at 20 | 1.60 | 0.971 | −4.84 (epoch 2) |
| Conv2 norm cap, `bp_s1` t12 | −3.44 | 41.6–47.7 from epoch 2, 47.1 at 18, 42.4 at 20 | 0.99 | 0.914 | +1.84 (epoch 2) |

The constant recipe's two cells ended with conv2 norms of 2.26 and 2.33; its other 25 cells averaged 1.13 (maximum 1.28). Cosine's failed cell ended at 1.60; its other cells averaged 1.05 (maximum 1.10).

**Health on validation images (mean over cells)**

| Arm | fc3 never active, epochs 2 / 10 / 20 | conv3 never active, epoch 20 | conv2 norm / anchor, epoch 20 | fc3 norm / anchor, epoch 20 |
| --- | --- | ---: | ---: | ---: |
| Constant | 0.375 / 0.574 / 0.709 | 0.079 | 1.215 | 0.446 |
| Cosine | 0.357 / 0.474 / 0.444 | 0.030 | 1.066 | 0.457 |
| Conv2 norm cap | 0.374 / 0.542 / 0.690 | 0.085 | 0.998 | 0.445 |
| fc3-only | 0.141 / 0.242 / 0.324 | 0.010 | 1.000 | 0.602 |

At the anchor, 9.8% of fc3 units and 1.0% of conv3 units were never active on these images.

**Findings**

1. **The late collapse recurs across backbones.**
   - The unchanged recipe collapsed in 2 of 27 cells, on `bp_s1` and `bp_s3`; stage 2B's collapse was on `bp_s2`.
   - Both follow the design check's pattern: accuracy falls after epoch 6–12, conv2's norm passes 2.2 and fc3 goes almost entirely silent.
   - The rate (7%) is consistent with stage 2B's 1 in 9.
2. **Early stopping on held-out training data removed every failure of the unchanged recipe.** Its worst cell was +0.40 and its mean +8.01. It chose epoch 14 or later in 21 of 27 cells, and epoch 4 in the collapsed `bp_s1` cell.
3. **Cosine decay removed the late collapse but not early instability.**
   - No cosine cell collapsed late. conv2 grew only to 1.07 on average, and fc3 silencing fell to 0.44 at epoch 20 (0.71 for the unchanged recipe).
   - Its one failure was a crash at epoch 4, while the learning rate was still near its maximum, followed by partial recovery.
   - The unchanged recipe, whose early steps were almost identical, did not fail in that cell (+3.60), so the crash reflects sensitivity of the trajectory rather than the schedule.
4. **The conv2 norm cap prevented catastrophic collapses without reducing silencing.**
   - No capped cell fell more than 3.44 points below head-only.
   - fc3 and conv3 silencing matched the unchanged recipe (0.69 and 0.085 at epoch 20).
   - The cap bound on 864 of 6,240 steps on average (315–1,665).
   - The evidence that norm growth causes the collapse is still weak: at the unchanged recipe's observed rate, two collapses in 27, zero collapses in 27 cells would happen by chance with probability about 0.13.
5. **fc3-only OCF was the most reliable recipe, and its fc3 stayed mostly active.**
   - It had no failures, a worst cell of +6.44 and a standard deviation of 0.92, and it reached most of its gain by epoch 6.
   - Only 32% of its fc3 units were never active at epoch 20 (24% at epoch 10), against 71% for all-layer OCF. The arm therefore tested OCF on a largely active fc3.
   - Silencing is much stronger when the convolutions also adapt.
6. **Adapting the convolutions added no measurable gain at this scale.** The best all-layer means (cosine +8.56 and +8.61) exceed fc3-only by 0.2–0.3 point, well within the paired noise. On these backbones at 500 images per class, OCF's gain over head-only is almost entirely available from fc3 alone.
7. **Trajectory alignment.** Under cosine decay, convolutional alignment with the task gradient fell to +0.06–0.11 by epoch 20. For the unchanged and capped recipes it rose to +0.22–0.31.

**Per-cell gains (points; bold marks failures; early-stopping epoch in brackets)**

| Cell | Head-only (%) | Constant | Constant early | Cosine | Cosine early | Cap | Cap early | fc3-only | fc3-only early |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `bp_s1` t10 | 46.08 | +8.08 | +9.16 (14) | +9.28 | +10.08 (12) | +6.56 | +7.16 (18) | +7.80 | +7.52 (18) |
| `bp_s1` t11 | 46.24 | +7.48 | +7.48 (20) | +7.44 | +7.36 (18) | +7.40 | +9.84 (14) | +6.44 | +7.64 (8) |
| `bp_s1` t12 | 45.88 | +9.40 | +8.96 (18) | +7.84 | +7.60 (16) | **−3.44** | +1.84 (2) | +9.36 | +8.48 (12) |
| `bp_s1` t13 | 45.64 | **−23.04** | +0.40 (4) | +9.12 | +9.08 (18) | +9.84 | +9.84 (20) | +9.20 | +9.28 (16) |
| `bp_s1` t14 | 45.60 | +10.36 | +9.68 (16) | +8.08 | +8.08 (20) | +9.52 | +9.32 (12) | +7.40 | +8.04 (14) |
| `bp_s1` t15 | 45.44 | +8.84 | +8.84 (18) | +9.08 | +8.84 (12) | +4.84 | +6.92 (10) | +6.92 | +7.48 (18) |
| `bp_s1` t16 | 46.88 | +8.52 | +8.28 (14) | +9.00 | +9.12 (14) | +6.88 | +6.92 (16) | +7.08 | +7.08 (20) |
| `bp_s1` t17 | 46.92 | +0.88 | +6.72 (14) | +8.36 | +8.36 (20) | +7.72 | +7.20 (18) | +8.52 | +8.08 (8) |
| `bp_s1` t18 | 45.16 | +9.08 | +8.56 (18) | +10.32 | +10.92 (18) | +6.36 | +6.40 (10) | +9.92 | +8.24 (8) |
| `bp_s2` t10 | 45.52 | +8.20 | +10.16 (16) | +10.24 | +10.24 (18) | +7.76 | +6.96 (18) | +9.40 | +8.92 (18) |
| `bp_s2` t11 | 44.84 | +9.84 | +9.48 (14) | +11.00 | +11.00 (20) | +10.36 | +9.92 (12) | +9.04 | +8.76 (14) |
| `bp_s2` t12 | 46.28 | +0.44 | +5.60 (4) | +6.92 | +6.20 (16) | +4.40 | +4.60 (4) | +7.00 | +7.60 (12) |
| `bp_s2` t13 | 45.32 | +6.96 | +6.96 (20) | +9.32 | +9.60 (14) | +9.92 | +9.92 (20) | +9.16 | +9.16 (20) |
| `bp_s2` t14 | 45.84 | +10.40 | +10.40 (20) | +10.64 | +10.12 (16) | +6.64 | +6.64 (20) | +7.96 | +8.48 (14) |
| `bp_s2` t15 | 46.32 | +3.60 | +6.00 (18) | **−6.36** | **−4.84** (2) | +6.84 | +8.80 (14) | +6.92 | +7.20 (16) |
| `bp_s2` t16 | 45.20 | +7.60 | +8.96 (10) | +9.48 | +9.48 (20) | +10.32 | +11.08 (18) | +9.04 | +9.04 (20) |
| `bp_s2` t17 | 44.92 | +9.56 | +8.96 (18) | +10.36 | +9.52 (14) | +10.36 | +10.92 (18) | +8.56 | +8.72 (16) |
| `bp_s2` t18 | 46.32 | +8.80 | +9.00 (16) | +5.68 | +5.68 (20) | +7.64 | +7.64 (20) | +7.96 | +7.20 (18) |
| `bp_s3` t10 | 44.16 | +10.00 | +8.84 (18) | +10.00 | +9.92 (18) | +8.24 | +8.52 (8) | +8.60 | +9.76 (10) |
| `bp_s3` t11 | 43.92 | +7.48 | +9.48 (12) | +10.40 | +10.40 (16) | +8.20 | +7.00 (6) | +8.52 | +8.96 (10) |
| `bp_s3` t12 | 44.04 | +9.52 | +8.80 (12) | +9.20 | +9.12 (18) | +9.08 | +9.44 (18) | +8.28 | +8.64 (16) |
| `bp_s3` t13 | 45.08 | +8.60 | +9.12 (16) | +8.20 | +8.16 (14) | +7.84 | +8.52 (12) | +9.08 | +7.92 (18) |
| `bp_s3` t14 | 45.04 | +9.24 | +9.24 (20) | +9.52 | +9.52 (18) | +8.88 | +8.44 (16) | +7.96 | +7.88 (14) |
| `bp_s3` t15 | 44.96 | **−28.36** | +2.20 (10) | +8.04 | +8.56 (10) | +6.80 | +5.96 (6) | +7.96 | +7.72 (16) |
| `bp_s3` t16 | 43.80 | +8.52 | +7.64 (16) | +10.88 | +10.68 (18) | +7.52 | +8.80 (18) | +8.36 | +8.52 (12) |
| `bp_s3` t17 | 44.40 | +9.52 | +9.16 (18) | +9.92 | +10.28 (16) | +8.44 | +8.56 (12) | +9.48 | +8.88 (14) |
| `bp_s3` t18 | 43.60 | +8.68 | +8.28 (14) | +9.24 | +9.28 (18) | +12.08 | +12.08 (20) | +8.80 | +9.08 (10) |

**What this means for stage 3**

- **Declared outcome:** the protocol makes cosine-decayed all-layer OCF, fixed at epoch 20, stage 3's OCF recipe. Its +8.56 is not carried forward; stage 3 re-estimates it against head-only on the development partition with fresh target seeds before the assessment comparison.
- **Decided 14 September:** stage 3 keeps cosine OCF as its primary recipe and adds fc3-only OCF as a declared secondary arm, recorded as an addition to the declared selection. See the [stage-3 protocol](OCF_STAGE3_PROTOCOL.md).
- **Contribution claim:** at this scale, most of OCF's measurable benefit over head-only comes from adapting fc3. Claims about local adaptation of convolutional layers need evidence beyond this study.

**Limits**

- **Nesting:** the 27 cells are nested in three backbones, so failure counts are coarse and clustered.
- **Validation split:** it is held-out training-partition data, and every recipe mean in this study is selection-biased.
- **Tolerance:** the 2.3-point tolerance was estimated from stage-2B OCF; every failure listed is beyond it.
- **Tie margin:** the 0.25-point margin was declared in advance, and the recipes it separated are within noise of each other.
- **Health measures:** computed on the first 500 validation images.
- **Scope:** one architecture and dataset pair, and BP backbones only.

**Records**

- [`selection.json`](../runs/ocf_stability/selection.json): the declared selection.
- [`analysis.json`](../runs/ocf_stability/analysis.json): descriptive analyses from [`scripts/analyze_ocf_stability.py`](../scripts/analyze_ocf_stability.py).
- [`audit.json`](../runs/ocf_stability/audit.json): the audit.
- Launch provenance: the [launch record](../configs/transfer/ocf_stability_launch_record.json) and the [protocol](OCF_STABILITY_PROTOCOL.md).
