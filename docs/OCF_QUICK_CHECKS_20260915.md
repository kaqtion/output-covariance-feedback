**Quick checks after the stage-3A follow-up — 15 September 2026**

Three short exploratory checks, run to decide the next step instead of multi-hour declared screens. Neither has a protocol. Both use only the CIFAR-10 training partition; the development and assessment partitions were not loaded. Each run folder archives its script and raw results.

**Check 1: can whitening fix OCF's convolution feedback? No.**

- **Why it matters:** in stage 3A, OCF's convolution updates added nothing (+0.05 point), while BP gained +1.44 points from its convolutions. A ResNet is almost all convolutions, so this decides whether OCF can do more than adapt the layer below the readout.
- **What was measured:**
  - Three anchors: the stage-3A anchors for target seed 19 on each BP backbone. All three rebuilt anchors matched stage 3A's hashes.
  - Feedback statistics came from each 5,000-image training subset.
  - Metric: the cosine between each rule's summed update and the BP gradient over 1,024 training examples.
- **Variants:**
  - plain OCF, Cov(ŷ, h);
  - three whitened versions: diagonal, per channel for the convolutions, and full for conv3 and fc3, each with a relative ridge;
  - the mean Jacobian E[J]. It is the ideal target of whitened OCF, and an oracle, since it uses downstream derivatives.
- **Rule fixed before running:** a training run would follow only if a whitened variant reached about 0.5 mean cosine in both conv2 and conv3.

| Feedback (mean over three anchors) | conv1 | conv2 | conv3 | fc3 |
| --- | ---: | ---: | ---: | ---: |
| Plain OCF | +0.10 | +0.19 | −0.20 | +0.33 |
| Diagonal-whitened | +0.16 | +0.21 | −0.20 | +0.54 |
| Channel-whitened, ridge 0.001 | +0.07 | +0.14 | −0.01 | — |
| Channel-whitened, ridge 0.1 | +0.16 | +0.20 | −0.04 | — |
| Full-whitened, ridge 0.001 | — | — | +0.15 | +1.00 |
| Full-whitened, ridge 0.1 | — | — | +0.12 | +0.97 |
| Mean Jacobian (oracle) | +0.31 | +0.31 | −0.04 | +1.00 |

- **The rule was not met.** The best convolution values were +0.21 in conv2 and +0.15 in conv3, so no training run followed.
- **The whitening is implemented correctly.** At fc3 the readout is linear, so full whitening recovers the exact backward matrix: +1.00. Diagonal whitening gave +0.54, matching an earlier probe (+0.53).
- **Even the oracle fails in the convolutions:** +0.31 in conv2 and −0.04 in conv3.
  - Stage 2B's saved anchors show the same ceiling on BP backbones (+0.27 / +0.24 / +0.23).
  - Training with that oracle diverged in 7 of 9 cells there.
- **Whitened OCF is not even close to the oracle in the convolutions** (feedback cosine 0.04 to 0.42). With ReLU activity, Cov(ŷ, h) Σ⁻¹ is a regression coefficient, not the mean Jacobian.
- **What it means:**
  - On BP-pretrained features, one fixed feedback matrix per convolution layer cannot follow the example-dependent paths through the downstream ReLUs. The limit is the direct-broadcast form itself, not OCF's covariance scaling.
  - On EBD-pretrained backbones the oracle ceiling is much higher (+0.84 / +0.92 / +0.97 in stage 2B), consistent with OCF doing relatively better there.
- **Limits:** three anchors, alignment at the start of adaptation only, one architecture.

**Check 2: does fc3-only OCF still beat fc3-only BP once the recipe confounds are removed? No; they are level.**

- **Why it matters:** in the [follow-up](OCF_FC3_BP_FOLLOWUP_RESULTS.md), fc3-only OCF beat fc3-only BP by 0.97 point. But three recipe choices favoured OCF:
  - coupled weight decay, which pruned OCF's silent fc3 rows;
  - learning rates chosen for all-layer training;
  - a comparison at OCF's epoch 20, while BP was still improving.
- **What was run:**
  - Cells: 9 fresh cells (three BP backbones × target seeds 28–30), 500 images per class.
  - Validation split: 1,000 images per class from the training partition, excluded from the subsets and divided into a stopping half and a scoring half of 5,000 images each.
  - Cached features: with the convolutions frozen, conv3's output was computed once per cell. Both rules trained fc3 and the readout on it for 40 epochs (batch 16), evaluated every 2 epochs. On a real batch per backbone, the cached BP gradients matched the full model exactly and the OCF fc3 update matched the library to 6 × 10⁻¹⁵.
  - Recipes: both rules with no weight decay at five learning rates (`3e-5` to `3e-3`), plus both locked recipes (coupled decay `1e-5`, `1e-4`).
  - Stopping and selection: each run stops at its best stopping-half epoch. Each rule's rate is the one with the best mean stopping-half accuracy, and all estimates use the scoring half.

| Rule, no weight decay | Rate | Stopping half at stop (%) | Scoring half at stop (%) | Scoring half at epoch 40 (%) | Mean stop epoch | Stops at 40 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| fc3-only BP | `3e-5` | 51.18 | 51.80 | 51.79 | 13.1 | 0/9 |
| fc3-only BP | **`1e-4`** (selected) | 52.94 | 53.71 | 53.81 | 33.3 | 3/9 |
| fc3-only BP | `3e-4` | 52.90 | 53.28 | 53.16 | 18.0 | 0/9 |
| fc3-only BP | `1e-3` | 50.80 | 52.16 | 47.91 | 5.3 | 0/9 |
| fc3-only BP | `3e-3` | 48.77 | 49.64 | 45.36 | 8.0 | 0/9 |
| fc3-only OCF | `3e-5` | 50.52 | 51.22 | 48.91 | 13.1 | 0/9 |
| fc3-only OCF | `1e-4` | 51.89 | 52.96 | 52.91 | 29.3 | 2/9 |
| fc3-only OCF | **`3e-4`** (selected) | 52.87 | 53.72 | 52.14 | 8.9 | 0/9 |
| fc3-only OCF | `1e-3` | 50.83 | 51.89 | 46.92 | 5.8 | 0/9 |
| fc3-only OCF | `3e-3` | 47.24 | 48.32 | 43.58 | 5.6 | 0/9 |

No run was non-finite, and neither selected rate lies at the edge of the grid.

| fc3-only BP − fc3-only OCF (scoring half, points) | Mean | 95% interval | BP ahead | By backbone (`bp_s1` / `bp_s2` / `bp_s3`) |
| --- | ---: | ---: | ---: | --- |
| Locked recipes (coupled decay, `1e-4`, epochs 30 vs 20) | −0.23 | [−0.69, +0.23] | 3/9 | −0.13 / −0.49 / −0.07 |
| Locked recipes, both early-stopped | −0.36 | [−0.90, +0.18] | 4/9 | +0.10 / −0.58 / −0.60 |
| No weight decay, `1e-4` for both, early-stopped | +0.76 | [−0.02, +1.54] | 7/9 | −0.03 / +1.33 / +0.97 |
| **All three controls:** no weight decay, each rule's selected rate, early-stopped | **−0.00** | **[−0.67, +0.66]** | 4/9 | −0.45 / +0.84 / −0.41 |
| Sensitivity: each rule's best scoring-half rate in each cell | −0.02 | [−0.69, +0.65] | 4/9 | −0.49 / +0.84 / −0.41 |

- **OCF's fc3 advantage does not survive the controls, and BP does not overtake it.**
  - With all three controls, the difference is 0.00 point.
  - Against the 0.5-point margin the reading is inconclusive: with 9 cells, the interval cannot rule out a half-point difference either way.
- **Weight decay was helping OCF.**
  - Removing decay at the shared `1e-4` put BP 0.76 point ahead (7 of 9 cells).
  - OCF regains parity only at its own best rate, `3e-4`, where it peaks early (epoch 9 on average).
- **The locked-recipe gap was smaller here than in the follow-up** (−0.23 against −0.97), on different cells and a different evaluation set. Part of the follow-up's gap may be sampling variation.
- **fc3 health at each selected recipe's stopped epoch:**
  - Without weight decay, no fc3 rows collapse under either rule. The 47% row pruning in the follow-up came from decay.
  - OCF still leaves far more fc3 units silent (61% against 21%) at the same accuracy, and grows fc3's norm more (1.46 against 1.30).
- **Limits:**
  - 9 cells.
  - Rate selection and estimation use two halves of one validation split.
  - BP's selected rate stopped at the 40-epoch horizon in 3 of 9 cells, so BP may have a little more to gain.

**Check 3: can feedback conditioned on forward information capture the missing credit? Partly for the oracle, not for OCF.**

- **Why it matters:** checks 1 and 2 leave one explanation open. A single feedback matrix may fail in the convolutions because it averages over examples whose downstream Jacobians differ. If a few forward-selected matrices captured those differences, a conditional form of OCF would be worth building.
- **What was measured:**
  - **Anchors:** the three BP anchors for target seed 19, matching stage 3A's hashes, and three EBD anchors for seed 7, matching stage 2B's.
  - **Held-out split:** each 5,000-image training subset was split into 4,000 images for estimating feedback and 1,000 for scoring it. Scoring on the estimation images would inflate conditional feedback trivially: one group per example reproduces BP.
  - **Metrics:** the cosine of each feedback's summed update with the BP gradient on the held-out images, plus Jacobian statistics.
  - **Groupings:**
    - none (global);
    - the predicted class;
    - k-means on the layer's own activity, 4 and 16 groups;
    - 16 random groups, as a control;
    - 16 k-means groups of fc3's gate pattern, as a downstream-state reference;
    - for conv3 only, the 50 nearest estimation images in activity space.
  - **Feedback within each group:**
    - the mean Jacobian, an oracle;
    - OCF's covariance, plain and diagonal-whitened.
  - **Sanity checks:** per-example exact Jacobians reproduced the BP update (cosine 1.00) in every layer, and every mean-Jacobian variant gave 1.00 at fc3.
- **Rule fixed before running.** A training test would follow only if, on the BP anchors, all three held:
  1. the predicted class or own-activity k-means reached a mean held-out cosine of at least 0.5 in both conv2 and conv3;
  2. that was at least double the global mean Jacobian's;
  3. conditional OCF with the same grouping reached at least 0.4 in both layers.

| Held-out update cosine with the BP gradient, conv2 / conv3 (mean over anchors) | BP anchors | EBD anchors |
| --- | ---: | ---: |
| Mean Jacobian, global | +0.31 / −0.00 | +0.94 / +0.98 |
| Mean Jacobian, 16 random groups (control) | +0.35 / −0.01 | +0.94 / +0.98 |
| Mean Jacobian, predicted class | **+0.52 / +0.48** | +0.96 / +0.99 |
| Mean Jacobian, own-activity k-means, 4 groups | +0.41 / +0.29 | +0.97 / +0.99 |
| Mean Jacobian, own-activity k-means, 16 groups | +0.49 / +0.46 | +0.98 / +0.99 |
| Mean Jacobian, fc3-gate k-means, 16 groups (reference) | +0.47 / +0.46 | +0.98 / +0.99 |
| Mean Jacobian, 50 nearest neighbours (conv3 only) | — / +0.60 | — / +1.00 |
| OCF covariance, global, plain | +0.23 / −0.15 | +0.24 / +0.24 |
| OCF covariance, global, diagonal-whitened | +0.22 / −0.13 | +0.25 / +0.18 |
| OCF covariance, predicted class, plain | +0.22 / −0.18 | +0.29 / +0.27 |
| OCF covariance, predicted class, diagonal-whitened | +0.17 / −0.07 | +0.28 / +0.22 |
| OCF covariance, own-activity k-means 16, plain | +0.33 / −0.12 | +0.33 / +0.30 |
| OCF covariance, own-activity k-means 16, diagonal-whitened | +0.29 / −0.11 | +0.33 / +0.25 |

| Jacobian statistics on held-out images | BP anchors | EBD anchors |
| --- | ---: | ---: |
| fc3 units off per example | 95.7% | 24.9% |
| Share of Jacobian variance left by the global mean, conv2 / conv3 | 0.96 / 0.91 | 0.48 / 0.28 |
| Same, given the predicted class | 0.93 / 0.85 | 0.44 / 0.25 |
| Same, 50 nearest neighbours (conv3 only) | — / 0.77 | — / 0.16 |
| Per-example cosine of the global mean Jacobian with the true Jacobian, conv2 / conv3 | 0.21 / 0.30 | 0.72 / 0.85 |

- **The rule was not met, so no training test follows.**
  - The best grouping was the predicted class. It reached +0.52 at conv2, below double the global +0.31, and +0.48 at conv3, below 0.5.
  - Conditional OCF was negative at conv3 under every grouping (−0.18 to −0.07).
- **Conditioning recovers part of the credit, though little of the Jacobian itself.**
  - On BP features, grouping by predicted class lifted conv3 update alignment from about zero to +0.48, while random groups did nothing.
  - Yet it cut the unexplained share of the Jacobian's variance only from 0.91 to 0.85. The class-related part of the variation is the part the batch update needs.
  - A 50-nearest-neighbour lookup reached +0.60 at conv3: finer conditioning keeps helping, but slowly.
  - Spread across anchors is wide; for the predicted class at conv3: +0.63, +0.43 and +0.37.
- **OCF's covariance statistics are the binding problem.**
  - Conditioned the same way, covariance feedback did not approach the conditional mean Jacobian.
  - On EBD features, where the plain mean Jacobian already aligns at +0.94 / +0.98, covariance feedback aligned at only +0.24 / +0.24.
  - Full-rank whitening within groups was not tried: a few hundred images per group cannot estimate a 1,024-dimensional covariance.
- **Sparse gating accounts for the BP/EBD contrast at conv3.**
  - conv3's Jacobian is exactly the gated path through fc3: W4 · diag(fc3 gates) · W3. The gate-covariance formula matched the per-example Jacobians to 16 digits.
  - BP features switch on about 4% of fc3 units per image and EBD features about 75%, leaving 91% against 28% of the Jacobian's variance example-specific.
  - A model with independent gates of density p predicts a per-example cosine of about √p: 0.21 and 0.87, against the measured 0.30 and 0.85.
- **What it means:**
  - Averaging over examples does discard usable credit, so the conditionality hypothesis holds in part for the oracle.
  - But OCF's covariance estimator does not recover even the conditional credit, and the oracle gain falls short of the bar. Conditional OCF is not pursued.
  - The gating measurements strengthen claim 3's mechanism; see [Claims and theory](OCF_CLAIMS_AND_THEORY.md).
- **Limits:**
  - Six anchors, with statistics measured only at the start of adaptation, in one CNN.
  - The EBD contrast is confounded with backbone quality (15.5–16.5% against about 35% CIFAR-100 accuracy). No BP backbone at matched accuracy was saved; only steps 0 and 25,000 exist.
- **Records:** `runs/ocf_conditional_feedback_check_20260915/` (`results.json`, `conditional_feedback_check.py`) and `runs/ocf_conditional_feedback_check_20260915.stdout.log`.

**What the checks mean**

- **The picture is now consistent.**
  - OCF matches BP at the layer directly below the linear readout. There, OCF's feedback equals the readout weights times the activity covariance.
  - It cannot adapt the convolutions of BP-pretrained features, and neither can any fixed direct feedback we tried, including the mean-Jacobian oracle.
  - BP's remaining advantage, +1.44 points in the follow-up, comes from adapting the convolutions.
- **Implication for a ResNet:**
  - A standard CIFAR ResNet has no hidden fully connected layer. Its only layer in OCF's working regime is the last convolution feeding the pooled linear readout.
  - Everything else is convolutional credit assignment, where these checks show the approach fails on BP features.
  - A ResNet study would most likely reproduce this picture at high engineering cost. It is not needed to establish or test the current claim.

**Records**

- Check 1: `runs/ocf_conv_whitening_check_20260915/` (`results.json`, `conv_whitening_check.py`) and `runs/ocf_conv_whitening_check_20260915.stdout.log`.
- Check 2: `runs/ocf_fc3_quick_check_20260915/` (per-backbone results and `fc3_quick_check.py`) and one stdout log per backbone.
