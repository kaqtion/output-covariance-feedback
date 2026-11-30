**OCF stage 3A — post-selection re-estimation, 15 September 2026**

Stage 3A ran the [hashed configuration](../configs/transfer/ocf_stage3a.json) without deviation: 108 arm runs over 27 BP-backbone cells (three backbones × fresh target seeds 19–27) at 500 images per class, evaluated on the complete CIFAR-10 development partition. It launched at 13:10 UTC on 14 September, 24 seconds after its [launch record](../configs/transfer/ocf_stage3a_launch_record.json), and finished at 20:24 UTC (7.2 hours) with no resume. The [protocol](OCF_STAGE3_PROTOCOL.md) is unchanged since launch.

**What this evaluation is.** A post-selection re-estimation, not an independent holdout.
- The development partition was not used to choose among the stability study's candidates, so this estimate avoids that selection's winner's-curse bias.
- It was used for stage-2A selection and stage-2B replication, and earlier choices depended on it.
- Only the assessment partition is an independent holdout. It remains untouched.

**Checks**

- **Hashes:** the manifest's protocol and code hashes match the launch record, as do the protocol document and the analysis script.
- **Audit:** the [audit](../runs/ocf_stage3a/audit.json) verified 36 code files and three backbone checkpoints, confirmed training-only stratified subsets, and recomputed all 108 final metrics from saved scores. No run failed.
- **Protected data:** the assessment and official test partitions were not evaluated.
- **Analysis:** the declared script wrote [`analysis.json`](../runs/ocf_stage3a/analysis.json) once.

**Declared endpoints (development accuracy at each arm's final epoch, paired by cell, points)**

| Endpoint | Contrast | Mean | 95% interval | Positive | By backbone (`bp_s1` / `bp_s2` / `bp_s3`) | Outcome |
| --- | --- | ---: | ---: | ---: | --- | --- |
| Primary | Cosine OCF − head-only | **+8.37** | [+7.94, +8.81] | **27/27** | +8.78 / +7.95 / +8.40 | **Supported** |
| Reliability | Failures more than 1.6 points below head-only | cosine 0, fc3-only 0 | | | 0 / 0 / 0 | Both meet the cap of 1 |
| Secondary | fc3-only OCF − head-only | +8.32 | [+8.08, +8.57] | 27/27 | +8.59 / +8.52 / +7.85 | |
| Secondary | Cosine OCF − fc3-only OCF | +0.05 | [−0.41, +0.52] | 15/27 | +0.18 / −0.58 / +0.55 | Inconclusive (declared reading) |
| Secondary | BP − cosine OCF | +0.84 | [+0.39, +1.29] | 20/27 | +0.49 / +1.45 / +0.58 | Descriptive |
| Secondary | BP − head-only | +9.22 | [+8.95, +9.48] | 27/27 | +9.27 / +9.40 / +8.98 | Descriptive |

The condition for declaring stage 3B (primary supported) is met. As planned, stage 3B still runs last, on the final claim.

**Mean development accuracy (%)**

| Arm | 0 | 2 | 4 | 6 | 8 | 10 | 12 | 14 | 16 | 18 | 20 | 25 | 30 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Head-only | 45.76 | 45.85 | 45.85 | 45.83 | 45.82 | **45.81** | — | — | — | — | — | — | — |
| BP | 45.76 | 52.16 | 52.78 | 52.64 | 53.04 | 53.35 | 53.47 | 53.63 | 54.04 | 54.00 | 54.30 | 54.72 | **55.02** |
| Cosine OCF | 45.76 | 45.20 | 49.32 | 51.02 | 52.19 | 52.97 | 53.56 | 53.75 | 53.97 | 54.18 | **54.18** | — | — |
| fc3-only OCF | 45.76 | 50.04 | 52.14 | 53.28 | 53.62 | 53.96 | 53.91 | 53.90 | 53.94 | 54.09 | **54.13** | — | — |

Bold marks each arm's final (declared) epoch.

**Health on development images (mean over cells)**

| Arm | fc3 units never active: anchor / epoch 2 / epoch 10 / final | conv3 never active, final | conv2 norm / anchor, final | fc3 norm / anchor, final |
| --- | --- | ---: | ---: | ---: |
| Head-only (epoch 10) | 0.110 / 0.110 / 0.110 / 0.110 | 0.010 | 1.000 | 1.000 |
| BP (epoch 30) | 0.110 / 0.092 / 0.094 / 0.090 | 0.010 | 1.030 | 1.193 |
| Cosine OCF (epoch 20) | 0.110 / 0.401 / 0.518 / 0.484 | 0.025 | 1.079 | 0.448 |
| fc3-only OCF (epoch 20) | 0.110 / 0.147 / 0.242 / 0.317 | 0.010 | 1.000 | 0.599 |

**Findings**

1. **The selected recipe's gain holds on fresh cells.**
   - Cosine OCF beat head-only by +8.37 points, positive in every cell and similar across the three backbones.
   - The stability study's selection-time estimate was +8.56, measured on a different partition (the training-partition scoring half), so the two are consistent but not directly comparable.
2. **No failures on fresh cells.**
   - Neither OCF recipe fell more than 1.6 points below head-only anywhere. The worst gains were +5.96 for cosine and +7.28 for fc3-only.
   - No cosine cell ended more than 1.70 points below its own peak, and conv2's final norm never exceeded 1.21. Collapsed cells in the stability study passed 2.2.
   - Zero failures in 27 cells does not rule out a rate of a few percent: at the stability study's cosine rate (1 in 27), zero failures would occur with probability about 0.36.
3. **fc3-only OCF matched all-layer cosine OCF.**
   - The difference was +0.05 point (95% interval −0.41 to +0.52), with cosine ahead in 15 of 27 cells. The declared reading is "inconclusive" only because the upper bound exceeds the 0.5-point margin by 0.02.
   - An average benefit from adapting the convolutions of more than about half a point is not supported.
   - fc3-only was more consistent (per-cell gains +7.28 to +10.34 against +5.96 to +10.34) and had most of its gain by epoch 6. Cosine OCF climbed gradually to epoch 18.
4. **BP remains ahead, by under a point.**
   - BP beat cosine OCF by +0.84 point (20 of 27 cells) and was still improving at epoch 30: it rose from epoch 25 to 30 in 20 of 27 cells, by 0.31 point on average.
   - Both OCF recipes recover about 90% of BP's gain over head-only: 8.37 and 8.32 of 9.22 points.
5. **The rules change fc3 in opposite ways.**
   - BP kept fc3 active (9% never active) and grew its norm (1.19).
   - Cosine OCF silenced about half of fc3 (48%) and shrank it to 45% of its norm.
   - fc3-only OCF silenced less (32%). conv3 barely changed under any rule.
6. **Alignment.** Cosine OCF's convolutional updates stayed positively aligned with the task gradient (conv2 +0.24 and conv3 +0.17 at epoch 20; fc3 +0.21), yet adapting the convolutions added no measurable accuracy.

**Per-cell development accuracy (%) and gain over head-only (points)**

| Cell | Head-only | BP | Cosine OCF | fc3-only OCF | Cosine − head | fc3-only − head | BP − head |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `bp_s1` t19 | 45.50 | 54.28 | 54.10 | 53.50 | +8.60 | +8.00 | +8.78 |
| `bp_s1` t20 | 46.28 | 55.38 | 53.84 | 54.72 | +7.56 | +8.44 | +9.10 |
| `bp_s1` t21 | 45.68 | 55.30 | 55.66 | 53.76 | +9.98 | +8.08 | +9.62 |
| `bp_s1` t22 | 46.18 | 55.54 | 55.50 | 54.74 | +9.32 | +8.56 | +9.36 |
| `bp_s1` t23 | 46.28 | 55.04 | 55.60 | 54.88 | +9.32 | +8.60 | +8.76 |
| `bp_s1` t24 | 45.50 | 55.18 | 52.26 | 54.58 | +6.76 | +9.08 | +9.68 |
| `bp_s1` t25 | 45.86 | 54.88 | 53.98 | 54.46 | +8.12 | +8.60 | +9.02 |
| `bp_s1` t26 | 45.32 | 55.70 | 55.66 | 55.28 | +10.34 | +9.96 | +10.38 |
| `bp_s1` t27 | 46.18 | 54.88 | 55.16 | 54.18 | +8.98 | +8.00 | +8.70 |
| `bp_s2` t19 | 45.76 | 54.96 | 53.16 | 54.92 | +7.40 | +9.16 | +9.20 |
| `bp_s2` t20 | 45.98 | 55.10 | 53.88 | 54.86 | +7.90 | +8.88 | +9.12 |
| `bp_s2` t21 | 45.38 | 55.62 | 55.30 | 53.98 | +9.92 | +8.60 | +10.24 |
| `bp_s2` t22 | 45.46 | 54.68 | 53.56 | 54.50 | +8.10 | +9.04 | +9.22 |
| `bp_s2` t23 | 46.02 | 55.10 | 52.82 | 53.68 | +6.80 | +7.66 | +9.08 |
| `bp_s2` t24 | 46.10 | 54.48 | 54.72 | 54.80 | +8.62 | +8.70 | +8.38 |
| `bp_s2` t25 | 46.04 | 55.90 | 54.72 | 54.14 | +8.68 | +8.10 | +9.86 |
| `bp_s2` t26 | 46.14 | 55.70 | 53.94 | 54.70 | +7.80 | +8.56 | +9.56 |
| `bp_s2` t27 | 45.06 | 54.98 | 51.36 | 53.06 | +6.30 | +8.00 | +9.92 |
| `bp_s3` t19 | 46.08 | 54.04 | 52.04 | 53.72 | +5.96 | +7.64 | +7.96 |
| `bp_s3` t20 | 45.96 | 56.18 | 54.32 | 53.86 | +8.36 | +7.90 | +10.22 |
| `bp_s3` t21 | 45.86 | 55.36 | 55.34 | 54.20 | +9.48 | +8.34 | +9.50 |
| `bp_s3` t22 | 45.66 | 55.72 | 53.98 | 54.38 | +8.32 | +8.72 | +10.06 |
| `bp_s3` t23 | 45.48 | 53.94 | 54.84 | 53.00 | +9.36 | +7.52 | +8.46 |
| `bp_s3` t24 | 45.56 | 53.36 | 53.36 | 53.22 | +7.80 | +7.66 | +7.80 |
| `bp_s3` t25 | 45.54 | 54.82 | 54.30 | 53.72 | +8.76 | +8.18 | +9.28 |
| `bp_s3` t26 | 46.30 | 55.10 | 54.76 | 53.70 | +8.46 | +7.40 | +8.80 |
| `bp_s3` t27 | 45.64 | 54.42 | 54.74 | 52.92 | +9.10 | +7.28 | +8.78 |

**What this means**

- **For the claim:** at this scale, OCF's benefit over head-only fine-tuning is real, reliable on fresh cells and within about a point of BP. It is essentially all available from adapting fc3. At fc3, OCF's feedback is essentially the readout weights times fc3's activity covariance, so these results do not yet show useful local credit assignment deeper in the network.
- **Most informative next test:** layer-matched BP with depth-selective OCF under matched schedules.
  - If BP restricted to fc3 matches full BP, every rule's gain at this scale lives in fc3.
  - If full BP beats fc3-only BP by about the 0.84-point gap, OCF's convolutional updates are missing the benefit BP gets from those layers.
- **Stage 3B:** its condition is met, but it stays last, after the later studies settle the final claim. The assessment partition remains untouched.

**Limits**

- **Not an independent holdout:** this is a post-selection re-estimation on a partition used in stages 2A and 2B.
- **Nesting:** the 27 cells are nested in three backbones, and the intervals treat cells as independent.
- **Recipe contrast:** fc3-only uses a constant learning rate and cosine OCF a cosine schedule, so their contrast compares recipes, not layers alone.
- **BP undertrained:** BP had not converged by epoch 30, so the BP gap may be understated.
- **Scope:** one small CNN, one transfer pair (CIFAR-100 to CIFAR-10) and 500 images per class.

**Records**

- [`analysis.json`](../runs/ocf_stage3a/analysis.json): the declared analysis.
- [`audit.json`](../runs/ocf_stage3a/audit.json): the audit.
- Launch provenance: the [launch record](../configs/transfer/ocf_stage3a_launch_record.json) and the [protocol](OCF_STAGE3_PROTOCOL.md).
