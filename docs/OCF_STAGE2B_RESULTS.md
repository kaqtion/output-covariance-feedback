**OCF stage 2B — locked replication, 13 September 2026**

Stage 2B ran the [amended locked configuration](../configs/transfer/ocf_stage2b_amended.json) without deviation: 135 arm runs over nine BP-backbone, nine EBD-backbone and three random-backbone cells, with 500 CIFAR-10 images per class and target seeds 7–9. It launched at 19:33 UTC on 12 September, after the pre-launch hash check against the [amendment record](OCF_STAGE2B_AMENDMENT.md), and finished at 03:47 UTC on 13 September (8.2 hours).

- **Hashes:** the manifest's protocol and code hashes match the amendment record, and no file under the runner's code hash changed during the run.
- **Audit:** the [audit](../runs/ocf_stage2b/audit.json) verified 34 code files, seven backbone checkpoints and training-only stratified subsets, and recomputed all 135 locked-epoch metrics from saved development scores. No arm failed.
- **Protected data:** neither the assessment nor the official test partition was evaluated.

**The primary endpoint is supported.** Locked OCF (`1e-4`, epoch 20) exceeded locked head-only (epoch 10) by **+4.48 ± 9.93 points, positive in 8/9 BP cells**; the rule required a mean of at least +1.0 point and at least 7/9 positive cells.

- **One collapse:** in `bp_s2` target seed 8, OCF ended at 23.98%, 21.82 points below head-only. The other eight cells gained +5.18 to +8.84 points, and the median over all nine was +8.12.
- **Seed blocks:** means of +7.88, −2.69 and +8.25.
- **Scope:** stage-2A selection used the same development partition. This is a locked replication with fresh subsets and seeds, not a holdout confirmation.

**BP backbones: development accuracy at locked epochs (anchor 45.57%)**

| Arm | Locked epoch | Mean (sd) | Range | Minus head-only (points) | Cells above head-only |
| --- | ---: | ---: | ---: | ---: | ---: |
| `head_locked` | 10 | 45.59 (0.44) | 44.96–46.44 | — | — |
| `bp_locked` (`1e-4`) | 30 | **54.54 (0.46)** | 53.90–55.24 | +8.95 ± 0.60 | 9/9 |
| `ocf_locked` (`1e-4`) | 20 | 50.07 (9.84) | 23.98–54.36 | +4.48 ± 9.93 | 8/9 |
| `jacfb_locked`, E[J] (`1e-4`) | 20 | 18.97 (16.10) | 9.46–50.96 | −26.62 ± 16.05 | 1/9 |
| `jacfb_preconditioned_locked`, E[J]Σ (`1e-5`) | 10 | 43.70 (2.43) | 37.96–46.96 | −1.89 ± 2.31 | 1/9 |
| `ebd_native_lr3e-5` | 10 | 31.96 (2.80) | 26.88–36.24 | −13.63 ± 2.58 | 0/9 |
| `dfa_lr1e-5` | 10 | 16.24 (3.01) | 11.42–19.28 | −29.36 ± 3.10 | 0/9 |

**Mean accuracy by epoch, BP backbones**

| Arm | 2 | 4 | 5 | 6 | 10 | 20 | 30 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `head_locked` | 45.55 | 45.57 | 45.59 | 45.55 | 45.59 | — | — |
| `bp_locked` | 51.73 | 52.22 | 52.32 | 52.36 | 52.79 | 53.79 | 54.54 |
| `ocf_locked` | 45.04 | 47.49 | 48.31 | 49.26 | 50.31 | 50.07 | — |
| `jacfb_locked` | 46.82 | 36.74 | 34.94 | 30.26 | 25.15 | 18.97 | — |
| `jacfb_preconditioned_locked` | 46.98 | 47.54 | 47.61 | 45.99 | 43.70 | — | — |
| `ebd_native_lr3e-5` | 24.67 | 26.07 | 26.80 | 28.22 | 31.96 | — | — |
| `dfa_lr1e-5` | 36.54 | 16.00 | 16.75 | 17.62 | 16.24 | — | — |

**Declared contrasts (points, paired by cell; BP backbones unless stated)**

| Endpoint | Contrast | Mean ± sd | Median | Cells positive | Outcome |
| --- | --- | ---: | ---: | ---: | --- |
| Primary | OCF (20) − head-only (10) | +4.48 ± 9.93 | +8.12 | 8/9 | **Supported** |
| Secondary | OCF (20) − BP (30) | −4.47 ± 9.89 | −0.90 | 1/9 | BP ahead; descriptive, no noninferiority endpoint |
| Secondary | E[J]Σ (10) − OCF (20) | −6.37 ± 10.36 | −9.38 | 1/9 | Oracle recipe below OCF |
| Secondary | E[J] (20) − E[J]Σ (10) | −24.73 ± 17.94 | −33.44 | 1/9 | E[J] diverged in 7/9 cells |
| Secondary | OCF (20) − head-only (10), random backbone | +7.17 ± 1.62 | +7.06 | 3/3 | Gain from random initialization |
| Update-matched | OCF epoch 4 − head-only epoch 2 | +1.94 ± 2.90 | +2.00 | 7/9 | Descriptive |
| Update-matched | OCF epoch 4 − BP epoch 6 | −4.87 ± 3.15 | −4.28 | 0/9 | Descriptive |

Secondary and update-matched contrasts carry no decision threshold. The Jacobian contrasts compare locked recipes that differ in rate and epoch, not estimators at matched settings.

**Per-cell accuracy at locked epochs (%)**

| Cell | Head-only | BP | OCF | E[J] | E[J]Σ | Native EBD | DFA |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `bp_s1` t7 | 45.32 | 55.24 | 53.44 | 15.78 | 43.02 | 28.84 | 11.42 |
| `bp_s1` t8 | 45.22 | 54.76 | 54.06 | 10.14 | 43.58 | 32.02 | 19.22 |
| `bp_s1` t9 | 44.96 | 54.04 | 51.64 | 10.02 | 43.74 | 30.84 | 18.90 |
| `bp_s2` t7 | 46.44 | 54.98 | 51.62 | 10.02 | 46.96 | 33.72 | 14.16 |
| `bp_s2` t8 | 45.80 | 54.64 | **23.98** | 42.92 | 44.06 | 36.24 | 16.30 |
| `bp_s2` t9 | 45.38 | 54.86 | 53.96 | 10.02 | 44.58 | 26.88 | 13.14 |
| `bp_s3` t7 | 45.62 | 53.90 | 53.60 | 9.46 | 45.00 | 33.76 | 14.70 |
| `bp_s3` t8 | 45.62 | 54.34 | 53.98 | 50.96 | 37.96 | 32.28 | 19.00 |
| `bp_s3` t9 | 45.96 | 54.12 | 54.36 | 11.44 | 44.42 | 33.06 | 19.28 |
| `ebd_s1` t7 | 45.36 | 47.76 | 51.08 | 48.08 | 44.96 | 40.66 | 39.54 |
| `ebd_s1` t8 | 44.30 | 48.86 | 50.28 | 47.58 | 45.44 | 40.78 | 39.26 |
| `ebd_s1` t9 | 45.22 | 48.80 | 51.96 | 48.16 | 46.04 | 39.74 | 39.76 |
| `ebd_s2` t7 | 45.68 | 48.64 | 50.12 | 48.68 | 42.90 | 36.44 | 36.06 |
| `ebd_s2` t8 | 46.26 | 48.54 | 50.28 | 47.98 | 46.10 | 36.80 | 39.70 |
| `ebd_s2` t9 | 44.80 | 48.48 | 50.00 | 49.06 | 45.26 | 36.14 | 37.02 |
| `ebd_s3` t7 | 45.50 | 47.68 | 49.82 | 47.20 | 43.88 | 37.74 | 37.20 |
| `ebd_s3` t8 | 42.86 | 47.18 | 50.66 | 46.78 | 44.84 | 38.76 | 38.58 |
| `ebd_s3` t9 | 44.72 | 46.60 | 50.64 | 48.54 | 44.18 | 36.78 | 37.76 |
| `random_s1` t7 | 39.76 | 49.72 | 45.36 | — | — | — | — |
| `random_s1` t8 | 40.00 | 48.50 | 47.06 | — | — | — | — |
| `random_s1` t9 | 39.92 | 49.20 | 48.76 | — | — | — | — |

**OCF per BP cell (descriptive; no stability criterion was declared)**

| Cell | Epoch 2 | 4 | 6 | 10 | 20 | Minus head-only | conv2 relative displacement | fc3 zero fraction | Mean squared output | Alignment at epoch 10, conv2 / conv3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `bp_s1` t7 | 48.34 | 51.12 | 49.80 | 50.52 | 53.44 | +8.12 | 0.55 | 0.953 | 0.041 | +0.39 / +0.28 |
| `bp_s1` t8 | 44.84 | 46.66 | 49.46 | 52.36 | 54.06 | +8.84 | 0.56 | 0.948 | 0.040 | −0.09 / +0.08 |
| `bp_s1` t9 | 45.82 | 49.54 | 51.80 | 50.12 | 51.64 | +6.68 | 0.69 | 0.978 | 0.044 | −0.13 / −0.09 |
| `bp_s2` t7 | 45.92 | 43.28 | 45.10 | 46.96 | 51.62 | +5.18 | 0.71 | 0.982 | 0.037 | +0.25 / +0.16 |
| **`bp_s2` t8** | 40.38 | 44.08 | 45.40 | 44.02 | **23.98** | **−21.82** | **2.26** | **0.998** | **0.020** | +0.06 / −0.06 |
| `bp_s2` t9 | 45.38 | 46.92 | 49.66 | 51.82 | 53.96 | +8.58 | 0.58 | 0.967 | 0.044 | +0.45 / +0.47 |
| `bp_s3` t7 | 44.58 | 49.96 | 50.60 | 51.88 | 53.60 | +7.98 | 0.60 | 0.952 | 0.046 | +0.31 / +0.38 |
| `bp_s3` t8 | 43.66 | 48.02 | 50.06 | 51.88 | 53.98 | +8.36 | 0.57 | 0.959 | 0.042 | +0.40 / +0.40 |
| `bp_s3` t9 | 46.46 | 47.86 | 51.48 | 53.20 | 54.36 | +8.40 | 0.57 | 0.959 | 0.046 | +0.48 / +0.41 |

For reference, over the same nine cells locked BP averaged conv2 relative displacement 0.28, fc3 zero fraction 0.940 and mean squared output 0.052; head-only averaged 0.957 and 0.043.

**Findings**

1. **OCF's gain is large when it stays stable, but the locked recipe collapsed once.**
   - In eight BP cells OCF reached 51.6–54.4%. Seven were at their best at epoch 20, and `bp_s1` t9 was within 0.16 point of its epoch-6 peak, so the locked epoch did not overshoot in those cells.
   - In `bp_s2` t8 OCF never exceeded head-only and fell from 44.0% at epoch 10 to 24.0% at epoch 20. The run's conv2 relative displacement was 2.26 (0.55–0.71 elsewhere), fc3 was 99.8% silent and output magnitude roughly halved. The failure suppressed activity rather than exploding it.
   - No OCF run collapsed on the EBD or random backbones.
2. **BP remains ahead on BP features.**
   - Locked BP reached 54.54% and led OCF in 8/9 cells. The median gap was 0.90 point, and within `bp_s3` it was −0.30, −0.36 and +0.24.
   - BP gains most of its improvement in the first two epochs (51.73% at epoch 2), whereas OCF climbs gradually. At update-matched checkpoints BP therefore leads by 4.87 points in every cell.
3. **More updates helped OCF overall.** At the stage-2A update budget, OCF led head-only by +1.94 points (7/9). The five-times-longer locked schedule raised the median gain to +8.12, and the one collapse developed within it, between epochs 10 and 20.
4. **Fixed Jacobian oracles fail at these budgets; OCF does not.**
   - The fixed mean-Jacobian oracle at `1e-4` stayed near 42% at 100 images per class in stage 2A, close to BP. Here it peaked at epoch 2 (46.82%) and then diverged in 7/9 cells (9.5–15.8%, mean squared output up to 100).
   - The fixed preconditioned oracle at `1e-5` peaked at epoch 5 (47.61%) and was below head-only by epoch 10 in 8/9 cells.
   - OCF estimates the same E[J]Σ target: anchor feedback similarity was 0.88–1.00 on BP backbones and 0.92–1.00 on EBD backbones. Unlike the oracles, OCF keeps updating its covariance during training. This screen does not isolate whether that is why it survives.
5. **EBD failure controls.** Native EBD and DFA fell below head-only in every cell on both backbone types: 31.96% and 16.24% on BP backbones, 38.20% and 38.32% on EBD backbones.
6. **Random initialization.** OCF gained +7.17 points over head-only and BP +9.25, each in 3/3 cells. In stage 2A at 100 images per class, OCF led BP on the random backbone (40.43% against the best BP rate's 36.83%). With locked recipes at 500 images per class, BP led (49.14% against 47.06%).
7. **EBD backbones (secondary).**
   - OCF was the best arm on EBD features: 50.54%, +5.57 points over head-only and +2.48 over locked BP, both in 9/9 cells.
   - Locked BP's recipe was selected on BP backbones. On EBD features it peaked at epoch 10 (49.12%) and declined to 48.06% at epoch 30, with development MSE (0.090) above head-only's (0.078).

**Source-rule interaction D (secondary)**

For target rule T:

- D_T = [L(BP→T) − L(BP→BP)] − [L(EBD→T) − L(EBD→BP)].
- L is development MSE at locked epochs, averaged over target seeds within each seed block.
- The accuracy version uses the penalty A(P→BP) − A(P→T).
- Positive D means T's penalty relative to BP is larger after BP pretraining.

| Target rule T | Seed block | L(BP→T) | L(BP→BP) | L(EBD→T) | L(EBD→BP) | D (MSE) | Accuracy penalty after BP | Accuracy penalty after EBD | D (accuracy points) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Native EBD | s1 | 0.1049 | 0.0679 | 0.0822 | 0.0907 | +0.0455 | +24.11 | +8.08 | +16.03 |
| Native EBD | s2 | 0.1196 | 0.0676 | 0.0880 | 0.0889 | +0.0530 | +22.55 | +12.09 | +10.45 |
| Native EBD | s3 | 0.1019 | 0.0689 | 0.0864 | 0.0917 | +0.0383 | +21.09 | +9.39 | +11.69 |
| OCF | s1 | 0.0647 | 0.0679 | 0.0673 | 0.0907 | +0.0202 | +1.63 | −2.63 | +4.27 |
| OCF | s2 | 0.0712 | 0.0676 | 0.0681 | 0.0889 | +0.0244 | +11.64 | −1.58 | +13.22 |
| OCF | s3 | 0.0645 | 0.0689 | 0.0676 | 0.0917 | +0.0196 | +0.14 | −3.22 | +3.36 |

- **Sign:** D is positive in all three seed blocks for both target rules, in MSE and in accuracy. The means are +0.0456 MSE and +12.73 points for native EBD, and +0.0214 MSE and +6.95 points for OCF. The OCF `s2` accuracy value includes the collapse.
- **Native EBD:** it trails BP by 21–24 points after BP pretraining but by 8–12 after EBD pretraining, consistent with the motivating incompatibility.
- **OCF:** its positive D comes mainly from BP's weak adaptation of EBD features. OCF's MSE is similar on both backbone types (0.065–0.071), while BP's rises from 0.068 to 0.089–0.092 on EBD backbones.
- **What D cannot isolate:** representation compatibility, for three reasons.
  - The EBD backbones are much weaker sources: 15.5–16.5% CIFAR-100 development accuracy against 34.8–35.4%, and 44% of BP's frozen-feature gain at the [gate](OCF_STAGE2_GATE_RESULTS.md).
  - Every recipe was locked on BP backbones.
  - There are only three seed blocks.

**Alignment (mean cosine with the task gradient)**

| Signal at the anchor | BP backbones: conv1 / conv2 / conv3 / fc3 | EBD backbones: conv1 / conv2 / conv3 / fc3 |
| --- | --- | --- |
| OCF | +0.09 / +0.07 / +0.02 / +0.33 | +0.31 / +0.28 / +0.25 / +0.06 |
| EBD label term | −0.09 / −0.08 / +0.01 / −0.33 | −0.22 / −0.22 / −0.22 / −0.10 |
| Mean Jacobian E[J] | +0.27 / +0.24 / +0.23 / +1.00 | +0.84 / +0.92 / +0.97 / +1.00 |
| Preconditioned Jacobian E[J]Σ | +0.06 / +0.11 / +0.05 / +0.33 | +0.29 / +0.28 / +0.26 / +0.06 |

| Arm trajectory, epoch 0 → 10 | BP backbones: conv1 / conv2 / conv3 / fc3 | EBD backbones: conv1 / conv2 / conv3 / fc3 |
| --- | --- | --- |
| OCF | +0.09→+0.23 / +0.04→+0.24 / −0.07→+0.23 / +0.34→+0.30 | +0.27→+0.10 / +0.25→+0.26 / +0.23→+0.32 / +0.06→+0.18 |
| E[J] | +0.32→+0.39 / +0.23→+0.28 / +0.11→+0.33 / +1.00→+0.61 | +0.84→+0.37 / +0.92→+0.29 / +0.97→+0.40 / +1.00→+1.00 |
| E[J]Σ | +0.08→+0.18 / +0.05→+0.20 / −0.07→+0.21 / +0.34→+0.15 | +0.25→+0.08 / +0.26→+0.15 / +0.24→+0.16 / +0.06→+0.09 |

- **Rising alignment:** on BP backbones, OCF's convolutional alignment rose to about +0.23 by epoch 10. In stage 2A, at 100 images per class, it decayed to about zero.
- **No collapse warning:** alignment at epoch 10 did not single out the collapse. Conv2 alignment was lower in two stable cells (`bp_s1` t8 and t9: −0.09 and −0.13) than in the collapsed one (+0.06).
- **One invalid cosine:** E[J] in `bp_s3` t7 at epoch 10 stored −2.6 × 10⁹¹ for fc3, from a diverged network. It is excluded, so the E[J] fc3 mean on BP backbones covers eight cells.

**Tooling changes after the run**

None of these files belongs to the runner or its code hash.

- **Audit and report scripts:** `scripts/audit_transfer_screen.py` and `scripts/report_transfer_screen.py` assumed every arm runs the protocol's 30 epochs, so they failed on stage 2B's per-arm locked epochs. Both now read each arm's locked epoch. The audit also checks `epochs_completed` and records the locked epochs when arms define their own. Re-auditing stage 1, the gate screen and stage 2A without writing reproduced their stored audit records exactly, so records hashed in the amendment record are unaffected.
- **Analysis script:** `scripts/analyze_ocf_stage2b.py` implements the declared analysis and writes `runs/ocf_stage2b/analysis.json`. Medians, the per-cell OCF table and the reference displacement and activity values are descriptive additions.

**Limits**

- **Shared development partition:** stage-2A selection and stage-2B replication both evaluate on it.
- **Nested seeds:** target seeds are nested within three backbone seeds, so per-cell spread is not independent replication.
- **Scope:** one architecture, loss and dataset pair, with backbones trained for 25,000 updates.
- **Comparators:** locked oracle and control recipes at different rates and epochs. There is no faithful DKP or feedback-weight-matching comparator.
- **Stability:** no stability criterion was declared. The collapse rate (1 of 9 OCF runs on BP backbones, 1 of 21 overall) is an observation, not a tested property.

**Implications**

- **Claim:** the locked evidence supports OCF as a useful local rule for fine-tuning BP-pretrained features at this scale, with a reliability caveat. BP remains the stronger adapter of BP features.
- **Before stage 3:** a declared stability study, choosing recipes on a validation split of the training partition rather than the development partition.
- **Candidates:** learning-rate decay or shorter schedules, per-layer step control, feedback recalibration, and fc3-only OCF as a conservative variant. Displacement balls already hurt in stage 2A.
- **Keep the tracked covariance:** the fixed-oracle failures argue for OCF's tracked estimate.
