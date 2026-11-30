**Stage 3A follow-up: fc3-only BP — results, 15 September 2026**

The follow-up ran the [hashed configuration](../configs/transfer/ocf_fc3_bp_followup.json) without deviation: 27 arm runs of fc3-only BP on the stage-3A cells (the three BP backbones × target seeds 19–27, 500 images per class), evaluated on the complete CIFAR-10 development partition. fc3-only BP is the locked BP recipe (constant `1e-4`, epoch 30) with conv1–conv3 frozen.

**Run history.**
- **Launch:** 02:34 UTC on 15 September, 20 seconds after the [launch record](../configs/transfer/ocf_fc3_bp_followup_launch_record.json).
- **Interruption:** 26 of 27 arm runs finished by 04:01 UTC. At 04:02 UTC a Windows Update restart stopped the last cell (`bp_s3` t27) after it had written only its anchor.
- **First resume attempt (10:59 UTC):** failed at `import torch`. After the update, Smart App Control blocked the GPU PyTorch libraries (WinError 4551). The runner never started, and no file in the run changed.
- **Second resume (12:27 UTC):** the runner checked that the protocol and code were identical, skipped the 26 finished cells, and trained the last cell from scratch. It finished at 12:30 UTC.
  - The last cell's anchor reproduced exactly (the runner refuses a mismatch).
  - Its accuracy (52.86%) lies within the range of the other 26 cells (52.68% to 55.86%).
  - The stdout log records both attempts.

**What this evaluation is.** An exploratory post-hoc follow-up, not a confirmation.
- The question arose after the stage-3A results were seen. The contrasts, the 0.5-point margin, the readings and the answer rule were fixed in the configuration before the fc3-only BP arm ran.
- The development partition is on its fourth use (stages 2A, 2B, 3A and this follow-up), so this is not an independent holdout. The assessment partition remains untouched.
- **Disclosure:** during the interruption, the declared contrasts were computed in memory on the 26 finished cells, using the analysis script's own functions. Nothing was written. The readings were already fixed, and the last cell could not change the two main readings.

**Checks**

- **Hashes:** the manifest's protocol and code hashes match the launch record. All 50 recorded hashes (configuration, protocol, runner code, analysis and audit scripts, stage-3A records, smoke records) were re-verified before resuming.
- **Audit:** the [audit](../runs/ocf_fc3_bp_followup/audit.json) verified 37 code files and three backbone checkpoints, confirmed training-only stratified subsets, and recomputed all 27 final metrics from saved scores. No run failed.
- **Pairing:** the analysis script verified that every cell's anchor and subset are identical to stage 3A's.
- **Protected data:** the assessment and official test partitions were not evaluated.
- **Analysis:** the declared script wrote [`analysis.json`](../runs/ocf_fc3_bp_followup/analysis.json) once.

**Declared contrasts (development accuracy, paired by cell, points)**

| Contrast | Epochs | Mean | 95% interval | Positive | By backbone (`bp_s1` / `bp_s2` / `bp_s3`) | Declared reading |
| --- | --- | ---: | ---: | ---: | --- | --- |
| Layer effect: full BP − fc3-only BP | 30 / 30 | **+1.44** | [+1.18, +1.70] | 25/27 | +1.22 / +1.62 / +1.47 | **Full BP ahead by at least the margin** |
| Rule effect: fc3-only BP − fc3-only OCF | 20 / 20 | **−0.97** | [−1.29, −0.64] | 3/27 | −1.14 / −1.19 / −0.56 | **fc3-only OCF ahead** |
| Stage-3A gap: full BP − cosine OCF | 30 / 20 | +0.84 | [+0.39, +1.29] | 20/27 | +0.49 / +1.45 / +0.58 | Descriptive |
| fc3-only BP − cosine OCF | 30 / 20 | −0.60 | [−1.04, −0.15] | 7/27 | −0.73 / −0.17 / −0.88 | Cosine OCF ahead |
| fc3-only BP − head-only | 30 / 10 | +7.78 | [+7.51, +8.05] | 27/27 | +8.04 / +7.77 / +7.52 | 84% of full BP's gain |

**Declared answer:** BP gains at least the margin from adapting the convolutions, which OCF does not capture.

**Decomposition.** In every cell, the stage-3A gap equals the layer effect plus the fc3-only BP − cosine OCF difference: +0.84 = +1.44 − 0.60 on average (largest identity error 0).

**Mean development accuracy (%)**

| Arm | 0 | 2 | 4 | 6 | 8 | 10 | 12 | 14 | 16 | 18 | 20 | 25 | 30 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Head-only | 45.76 | 45.85 | 45.85 | 45.83 | 45.82 | **45.81** | — | — | — | — | — | — | — |
| Full BP | 45.76 | 52.16 | 52.78 | 52.64 | 53.04 | 53.35 | 53.47 | 53.63 | 54.04 | 54.00 | 54.30 | 54.72 | **55.02** |
| fc3-only BP | 45.76 | 51.37 | 52.30 | 52.48 | 52.62 | 52.71 | 52.80 | 52.86 | 52.88 | 53.10 | 53.16 | 53.35 | **53.59** |
| Cosine OCF | 45.76 | 45.20 | 49.32 | 51.02 | 52.19 | 52.97 | 53.56 | 53.75 | 53.97 | 54.18 | **54.18** | — | — |
| fc3-only OCF | 45.76 | 50.04 | 52.14 | 53.28 | 53.62 | 53.96 | 53.91 | 53.90 | 53.94 | 54.09 | **54.13** | — | — |

Bold marks each arm's final (declared) epoch. All rows except fc3-only BP come from [stage 3A](OCF_STAGE3A_RESULTS.md).

**fc3 health on development images (mean over cells)**

| Arm (final epoch) | fc3 units never active: anchor / epoch 2 / epoch 10 / final | fc3 rows below a tenth of their anchor norm | fc3 norm / anchor | fc3 relative displacement |
| --- | --- | ---: | ---: | ---: |
| Full BP (30) | 0.110 / 0.092 / 0.094 / 0.090 | 0.017 | 1.193 | 0.790 |
| fc3-only BP (30) | 0.110 / 0.100 / 0.114 / 0.165 | 0.022 | 1.161 | 0.745 |
| fc3-only OCF (20) | 0.110 / 0.147 / 0.242 / 0.317 | 0.470 | 0.599 | 0.973 |

conv2's norm ratio is exactly 1.000 in both frozen arms, as expected. At epoch 20, fc3-only BP had 0.148 never-active units and a norm ratio of 1.120.

**Findings**

1. **BP does gain from adapting the convolutions.**
   - Full BP beat fc3-only BP by +1.44 points, in 25 of 27 cells and on all three backbones.
   - Under the declared rule, BP's advantage does not come only from fc3.
   - OCF's convolution updates capture none of this benefit: in stage 3A, cosine OCF was only +0.05 point ahead of fc3-only OCF.
2. **Under the locked recipes, OCF trained fc3 better than BP.**
   - At the matched epoch 20, fc3-only OCF beat fc3-only BP by 0.97 point (BP ahead in only 3 of 27 cells).
   - fc3-only BP at its own epoch 30 (53.59%) was still below fc3-only OCF at epoch 20 (54.13%).
   - This fc3 advantage offsets most of BP's layer advantage, which is why stage 3A's gap was only 0.84 point.
3. **fc3 alone carries most of each rule's gain.** fc3-only BP reached 84% of full BP's gain over head-only (+7.78 of +9.22 points); fc3-only OCF reached 90% (+8.32).
4. **fc3-only BP was still improving at epoch 30.**
   - Its best evaluated epoch was 30 in 15 of 27 cells, and 25 in 5 more.
   - It rose from epoch 20 to 30 in 23 of 27 cells (+0.42 point on average) and from 25 to 30 in 19 (+0.23).
5. **The two rules reshape fc3 in opposite ways.**
   - fc3-only OCF left 32% of fc3 units never active, shrank 47% of fc3 rows below a tenth of their anchor norm, and reduced fc3's norm to 0.60.
   - fc3-only BP kept 83% of units active, shrank 2% of rows, and grew fc3's norm to 1.16, much like full BP.

**Why the fc3 rule effect is not yet a clean comparison**

All three differences between the fc3-only recipes favour OCF.

- **Weight decay.**
  - Both arms use Adam with coupled weight decay `1e-5`. Adam normalizes each update, so a row whose gradient is zero (a silent unit) is driven only by the decay term and moves in steps of about the learning rate. The runner's tests check this behaviour.
  - OCF silences many more fc3 units, so decay prunes far more of fc3 under OCF (47% of rows against 2%). That is an implicit regularization BP did not receive.
  - The two rules' fc3 gradients also differ in scale: OCF uses the 0.1 hidden coefficient times the activity covariance, BP the MSE factor 0.2. This changes how much decay matters on active rows too. There is no fixed factor, so the "about 10×" estimate given informally after the 26-cell preview is withdrawn.
- **Learning rate.** fc3-only BP reused the `1e-4` selected for all-layer BP in stage 2A, and fc3-only OCF reused all-layer OCF's `1e-4`. Neither was tuned for fc3-only training, and BP at `1e-4` had not converged.
- **Stopping.** The rule effect compares both arms at fc3-only OCF's locked epoch 20, while fc3-only BP was still improving through epoch 30.

**What this means**

- **The declared question is answered:** BP's advantage over OCF comes partly from adapting the convolutions (+1.44 points), and OCF's convolution updates do not capture it.
- **"OCF trains fc3 better than BP" is not established.** It holds only under locked recipes with three confounds in OCF's favour.
  - If the confounds explain it, the true BP − OCF gap at this scale is closer to the layer effect plus BP's fc3 advantage, larger than stage 3A's 0.84 point.
  - If it survives, OCF's fc3 update is a real strength that partly compensates for its inactive convolution updates.
- **Next, in order:**
  1. **fc3 confound controls**, cheap with the convolutions frozen:
     - weight decay equalized or zeroed in both arms;
     - a learning-rate sweep for each fc3-only rule;
     - one validation-based stopping rule for both.
  2. **Depth design check:** OCF on fc3, on fc3 + conv3, and on all layers under one shared schedule, plus a whitened OCF variant, to find why OCF misses the convolution benefit.
  3. **ResNet design check**, then **training to convergence**, then **stage 3B** last.

**Limits**

- **Not an independent holdout:** post hoc, on a development partition used three times before.
- **Nesting:** the 27 cells are nested in three backbones, and the intervals treat cells as independent.
- **Recipe confounds:** weight decay, learning rate and stopping epoch, as described above.
- **Interruption:** the last cell was trained after a Windows update, with the same GPU, PyTorch build and code. Its anchor reproduced exactly; its training could not be compared bit for bit with an uninterrupted run.
- **Scope:** one small CNN, one transfer pair (CIFAR-100 to CIFAR-10) and 500 images per class.

**Per-cell development accuracy (%) and contrasts (points)**

| Cell | Head-only | Full BP | fc3-only BP (30) | fc3-only BP (20) | fc3-only OCF (20) | Cosine OCF (20) | Layer effect | Rule effect |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `bp_s1` t19 | 45.50 | 54.28 | 54.34 | 54.04 | 53.50 | 54.10 | −0.06 | +0.54 |
| `bp_s1` t20 | 46.28 | 55.38 | 54.04 | 53.42 | 54.72 | 53.84 | +1.34 | −1.30 |
| `bp_s1` t21 | 45.68 | 55.30 | 54.00 | 52.86 | 53.76 | 55.66 | +1.30 | −0.90 |
| `bp_s1` t22 | 46.18 | 55.54 | 53.74 | 53.20 | 54.74 | 55.50 | +1.80 | −1.54 |
| `bp_s1` t23 | 46.28 | 55.04 | 53.26 | 52.92 | 54.88 | 55.60 | +1.78 | −1.96 |
| `bp_s1` t24 | 45.50 | 55.18 | 53.68 | 53.34 | 54.58 | 52.26 | +1.50 | −1.24 |
| `bp_s1` t25 | 45.86 | 54.88 | 53.28 | 52.82 | 54.46 | 53.98 | +1.60 | −1.64 |
| `bp_s1` t26 | 45.32 | 55.70 | 54.32 | 53.42 | 55.28 | 55.66 | +1.38 | −1.86 |
| `bp_s1` t27 | 46.18 | 54.88 | 54.52 | 53.78 | 54.18 | 55.16 | +0.36 | −0.40 |
| `bp_s2` t19 | 45.76 | 54.96 | 53.12 | 53.08 | 54.92 | 53.16 | +1.84 | −1.84 |
| `bp_s2` t20 | 45.98 | 55.10 | 53.24 | 52.94 | 54.86 | 53.88 | +1.86 | −1.92 |
| `bp_s2` t21 | 45.38 | 55.62 | 53.86 | 52.98 | 53.98 | 55.30 | +1.76 | −1.00 |
| `bp_s2` t22 | 45.46 | 54.68 | 53.20 | 52.14 | 54.50 | 53.56 | +1.48 | −2.36 |
| `bp_s2` t23 | 46.02 | 55.10 | 53.22 | 53.68 | 53.68 | 52.82 | +1.88 | +0.00 |
| `bp_s2` t24 | 46.10 | 54.48 | 52.98 | 52.60 | 54.80 | 54.72 | +1.50 | −2.20 |
| `bp_s2` t25 | 46.04 | 55.90 | 53.74 | 53.44 | 54.14 | 54.72 | +2.16 | −0.70 |
| `bp_s2` t26 | 46.14 | 55.70 | 55.86 | 54.08 | 54.70 | 53.94 | −0.16 | −0.62 |
| `bp_s2` t27 | 45.06 | 54.98 | 52.68 | 52.96 | 53.06 | 51.36 | +2.30 | −0.10 |
| `bp_s3` t19 | 46.08 | 54.04 | 52.80 | 52.76 | 53.72 | 52.04 | +1.24 | −0.96 |
| `bp_s3` t20 | 45.96 | 56.18 | 53.92 | 54.12 | 53.86 | 54.32 | +2.26 | +0.26 |
| `bp_s3` t21 | 45.86 | 55.36 | 53.28 | 52.54 | 54.20 | 55.34 | +2.08 | −1.66 |
| `bp_s3` t22 | 45.66 | 55.72 | 53.76 | 53.58 | 54.38 | 53.98 | +1.96 | −0.80 |
| `bp_s3` t23 | 45.48 | 53.94 | 52.94 | 51.96 | 53.00 | 54.84 | +1.00 | −1.04 |
| `bp_s3` t24 | 45.56 | 53.36 | 52.86 | 52.50 | 53.22 | 53.36 | +0.50 | −0.72 |
| `bp_s3` t25 | 45.54 | 54.82 | 53.10 | 53.36 | 53.72 | 54.30 | +1.72 | −0.36 |
| `bp_s3` t26 | 46.30 | 55.10 | 54.22 | 54.16 | 53.70 | 54.76 | +0.88 | +0.46 |
| `bp_s3` t27 | 45.64 | 54.42 | 52.86 | 52.68 | 52.92 | 54.74 | +1.56 | −0.24 |

The layer effect compares epoch 30 with epoch 30; the rule effect compares epoch 20 with epoch 20.

**Records**

- [`analysis.json`](../runs/ocf_fc3_bp_followup/analysis.json) (sha256 `47ef3b57…`): the declared analysis.
- [`audit.json`](../runs/ocf_fc3_bp_followup/audit.json) (sha256 `8effbced…`): the audit.
- Launch provenance: the [launch record](../configs/transfer/ocf_fc3_bp_followup_launch_record.json) and the [configuration](../configs/transfer/ocf_fc3_bp_followup.json).
- Run log: `runs/ocf_fc3_bp_followup.stdout.log`, including the interruption and both resume attempts.
