**Regime check: does OCF beat fairly tuned BP anywhere? — 17 September 2026**

An exploratory check with no protocol, extended twice after its first results (see check A), run to decide whether "OCF more accurate than BP in a defined regime" is worth building a study on. It used only the CIFAR-10 training partition; the development, assessment and official test partitions were not loaded. The run folder [`runs/ocf_regime_check_20260917`](../runs/ocf_regime_check_20260917) archives the script, raw records and summaries.

**The hypothesis being tested**

OCF differs from BP in two ways that might act as regularisers:
1. **Covariance weighting.** At fc3, OCF is BP with the backpropagated vector multiplied by the activity covariance ([Claims and theory](OCF_CLAIMS_AND_THEORY.md), Proposition 1).
2. **Credit averaged over examples.** Below fc3, a direct broadcast rule uses one feedback matrix for all examples. This keeps useful credit only when downstream gating is shared across examples: on EBD features, fc3 is 25% off per example and 28% of conv3's Jacobian is example-specific; on BP features, 96% and 91% ([conditional feedback check](OCF_QUICK_CHECKS_20260915.md)).

Earlier hints came from runs where BP was not tuned for the setting: on EBD backbones in [stage 2B](OCF_STAGE2B_RESULTS.md), OCF beat locked BP by 2.48 points (9/9 cells), while BP peaked at epoch 10 and declined.

**Rule fixed before running:** a lead is real if the selected OCF recipe minus the selected BP recipe is at least +1.0 point with the 95% interval above zero.

**Shared design**

- **Validation split:** 1,000 images per class from the training partition (seed label `regime-check-validation-v1`), excluded from every subset, split into stopping and scoring halves of 5,000 images.
- **Target seeds:** 43–48, unused by earlier stages; seeds 31–42 stay reserved for stage 3B.
- **Anchors:** the usual 30-epoch head warmup at `1e-3`.
- **Stopping and selection:** each run stops at its best stopping-half evaluation after the start (earliest on ties). Each rule's recipe is the one with the best mean stopping-half accuracy. All contrasts use the scoring half, paired by cell, with 95% t intervals.

**Check A: EBD backbones, all layers, 500 images per class. No lead by the rule; OCF level with tuned BP**

- **Cells:** three EBD backbones × seeds 43–45 (9 cells), trained with the transfer runner's own `run_arm`, horizon 20 epochs, evaluation every 2 epochs.
- **Recipes:** head-only (`1e-4`, coupled decay `1e-5`); BP at `3e-5` and `1e-4` with no weight decay; OCF with its stability-selected cosine recipe (`1e-4`, coupled decay) and at a constant `1e-4` with no weight decay.

| Arm | Weight decay | Stopping half at stop (%) | Scoring half at stop (%) | Mean stop epoch | Stops at epoch 20 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Head-only `1e-4` | `1e-5` | 45.55 | 44.19 | 13.1 | 0/9 |
| BP `3e-5` | none | 48.96 | 47.14 | 14.4 | 1/9 |
| BP `1e-4` (selected) | none | 49.97 | 48.33 | 9.3 | 0/9 |
| OCF cosine (locked recipe) | `1e-5` | 48.93 | 47.29 | 18.2 | 6/9 |
| OCF `1e-4` (selected) | none | 50.46 | 48.79 | 18.4 | 5/9 |

| Contrast (scoring half, points) | Mean | 95% interval | Positive cells |
| --- | ---: | ---: | ---: |
| **Selected OCF − selected BP** | **+0.46** | **[−0.16, +1.09]** | 6/9 |
| OCF's locked cosine recipe − selected BP | −1.04 | [−1.58, −0.50] | 0/9 |
| Selected OCF − head-only | +4.60 | [+4.03, +5.17] | 9/9 |
| Selected BP − head-only | +4.14 | [+3.68, +4.60] | 9/9 |
| BP `1e-4`: stopped − epoch 20 | +1.16 | [+0.89, +1.43] | 9/9 |

Mean validation accuracy over both halves (%):

| Epoch | 2 | 4 | 6 | 8 | 10 | 12 | 14 | 16 | 18 | 20 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BP `1e-4` | 45.70 | 47.31 | 48.64 | 48.59 | 48.93 | 48.61 | 48.42 | 48.33 | 47.76 | 47.80 |
| OCF `1e-4`, no decay | 43.84 | 44.45 | 44.79 | 46.15 | 47.20 | 47.54 | 48.35 | 49.16 | 49.33 | 49.56 |

- **The rule was not met.** OCF led by 0.46 point, and the interval includes zero. Per backbone: −0.10, +0.35 and +1.13.
- **Stage 2B's 2.48-point lead mostly came from BP's recipe.** Once BP stops early, it recovers 1.16 points it otherwise loses after its epoch-10 peak. Against tuned BP, OCF's locked cosine recipe is 1.04 points behind; only OCF without weight decay is level or slightly ahead.
- **Two limits could move the result in opposite directions:**
  - OCF was still improving at epoch 20 (5 of 9 selected runs stopped there), so a longer horizon could raise its lead.
  - BP's selected rate `1e-4` was the top of its two-rate grid; `3e-4`, which was dropped for time, might raise BP's peak.

**Check A extension: longer training and a wider BP grid. OCF leads tuned BP by 2.39 points**

Both limits were addressed in two further rounds on the same nine cells. Each round's candidates and rule were fixed before its runs; the script's docstring records each version.

1. **Extension (version 3):** BP at `3e-4` (20 epochs) and OCF at `1e-4` without decay to 40 epochs. It met the rule, +3.18 [+2.43, +3.93], but OCF had 40 epochs against BP's 20, and BP's accuracy was still rising with rate.
2. **BP controls (version 4):** BP at `3e-4` and `1e-3`, both to 40 epochs.

Every rerun reproduced the shorter run's epochs 0–20 exactly, in all nine cells, for both OCF and BP.

| Arm, no weight decay | Horizon | Stopping half at stop (%) | Scoring half at stop (%) | Mean stop epoch | Stops at horizon | conv2 norm ratio at stop |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BP `3e-5` | 20 | 48.96 | 47.14 | 14.4 | 1/9 | 1.02 |
| BP `1e-4` | 20 | 49.97 | 48.33 | 9.3 | 0/9 | 1.05 |
| BP `3e-4` (selected) | 40 | 51.33 | 49.82 | 33.3 | 3/9 | 1.46 |
| BP `1e-3` | 40 | 48.91 | 47.20 | 17.8 | 0/9 | 1.76 |
| OCF `1e-4` (selected) | 40 | 53.53 | 52.21 | 37.1 | 3/9 | 1.06 |
| Head-only `1e-4` (reference) | 20 | 45.55 | 44.19 | 13.1 | 0/9 | 1.00 |

| Contrast (scoring half, points) | Mean | 95% interval | Positive cells | Per backbone |
| --- | ---: | ---: | ---: | --- |
| **Selected OCF − selected BP** | **+2.39** | **[+2.05, +2.74]** | **9/9** | +2.19 / +2.06 / +2.93 |
| Selected OCF − head-only | +8.02 | [+7.19, +8.85] | 9/9 | |
| Selected BP − head-only | +5.63 | [+5.05, +6.21] | 9/9 | |

- **The rule is met against BP with a matched 40-epoch horizon and a rate grid that brackets its best rate.** BP peaks at `3e-4`; `1e-3` is 2.6 points worse. Taking each rule's best variant per cell gives the same +2.39.
- **Longer training helped OCF much more than BP.** From 20 to 40 epochs, OCF's scoring accuracy rose from 48.79% to 52.21% and BP's at `3e-4` from 49.03% to 49.82%.
- **BP moves the convolutions far more.** Its conv2 weight norm grew 1.46 times at `3e-4` and 1.76 times at `1e-3`, against 1.06 for OCF.
- **OCF's gain over head-only is similar to its gain on BP backbones; BP's is not.** On EBD features OCF gains +8.02 over head-only and BP +5.63. In [stage 3A](OCF_STAGE3A_RESULTS.md), on BP backbones, the gains were +8.37 for OCF and +9.22 for BP. That comparison is only rough: it used the development partition and locked recipes.
- **Limits:**
  - **Adaptive sequence:** this is the fourth version of an exploratory check, and the OCF horizon was extended after seeing its curve still rising. The paired effect is large relative to its interval, but it needs replication on fresh cells before being cited.
  - **OCF was not tuned:** only `1e-4` without decay and the cosine recipe were tried; this can only understate its best result.
  - **Horizon:** both selected recipes stopped at epoch 40 in 3 of 9 cells.
  - **Mechanism:** the check does not show where OCF's advantage comes from. It could come from adapting the convolutions, where dense gating lets averaged credit stay informative, or from fc3 alone.
  - **Weak backbones:** EBD sources reach 15.5–16.5% CIFAR-100 accuracy against about 35% for BP backbones.

**Check C: where does the EBD-backbone lead come from? Mostly the convolutions**

- **Design (version 5, fixed before its runs):**
  - **Cells:** the same nine EBD cells; all nine anchors matched check A's hashes.
  - **Training:** fc3 and the readout on cached conv3 features, BP and OCF with no weight decay at `3e-5` to `1e-3`, 40 epochs, evaluation every 2 epochs, the same stopping and selection.
  - **Self-check:** exact for BP; OCF matched the library to 6 × 10⁻¹⁵ or better.
- **Readings fixed in advance:**
  - "From the convolutions" if the fc3-only contrast's 95% upper bound is below +1.0 and the all-layer lead minus the fc3-only lead is above zero.
  - "Already present at fc3" if the fc3-only lower bound is above +1.0.
  - "Mixed" otherwise.

| fc3 only, no weight decay | Rate | Stopping half at stop (%) | Scoring half at stop (%) | Mean stop epoch |
| --- | ---: | ---: | ---: | ---: |
| BP (selected) | `3e-5` | 47.98 | 46.06 | 27.3 |
| BP | `1e-4` | 47.30 | 45.39 | 20.7 |
| BP | `3e-4` | 47.59 | 45.78 | 23.8 |
| OCF (selected) | `1e-4` | 48.58 | 46.74 | 27.3 |
| OCF | `3e-4` | 47.81 | 46.36 | 19.8 |

| Contrast (scoring half, points) | Mean | 95% interval | Positive cells |
| --- | ---: | ---: | ---: |
| fc3 only: OCF − BP | +0.68 | [+0.33, +1.04] | 9/9 |
| All layers: OCF − BP (check A) | +2.39 | [+2.05, +2.74] | 9/9 |
| **All-layer lead − fc3-only lead** | **+1.71** | **[+1.39, +2.04]** | **9/9** |
| OCF: all layers − fc3 only | +5.47 | [+4.93, +6.01] | 9/9 |
| BP: all layers − fc3 only | +3.76 | [+3.23, +4.28] | 9/9 |

- **Reading: "mixed", by 0.04 point.** The second condition was met, but the fc3-only upper bound (+1.04) just exceeded +1.0.
- **In substance, about 70% of the lead comes from the convolutions.** OCF gains 1.71 points more than BP from adapting them; the remaining 0.68 point is already present at fc3.
- **This reverses the BP-backbone pattern.** On BP backbones, BP gained +1.44 points from its convolutions and OCF nothing measurable ([follow-up](OCF_FC3_BP_FOLLOWUP_RESULTS.md), [stage 3A](OCF_STAGE3A_RESULTS.md)). On EBD features, where fixed feedback aligns with the convolution gradients, OCF gains more from them than BP does. This is the pattern the averaged-credit hypothesis predicts.
- **Limits:**
  - fc3-only BP's selected rate was the bottom of its grid, but its three lowest rates were within 0.7 point on the stopping half.
  - The cells are check A's, so this inherits its adaptive history.

**Check B: BP backbones, fc3 only, few images. BP wins at every size**

- **Cells:** three BP backbones × seeds 46–48 at 10, 50 and 100 images per class (9 cells per size), fc3 and the readout trained on cached conv3 features for 4,000 updates, about 20 evaluations.
- **Self-check:** on one batch per backbone, the cached BP gradients matched the full model exactly and the OCF fc3 update matched the library to 2 × 10⁻¹⁵ or better.
- **Recipes:** BP and OCF with no weight decay at `3e-5`, `1e-4`, `3e-4` and `1e-3`; head-only at `1e-4` and `1e-3`.

| Images per class | Selected rates (BP / OCF) | Selected OCF − selected BP | OCF ahead | Best rate per cell, OCF − BP | BP − head-only | OCF − head-only |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 10 | `3e-4` / `1e-4` | −1.03 [−1.52, −0.53] | 0/9 | −1.21 | +1.25 | +0.22 |
| 50 | `3e-4` / `1e-3` | −1.78 [−2.47, −1.10] | 0/9 | −1.42 | +3.63 | +1.85 |
| 100 | `3e-4` / `1e-3` | −1.44 [−1.92, −0.97] | 0/9 | −0.74 | +5.02 | +3.58 |
| 500 ([15 September](OCF_QUICK_CHECKS_20260915.md), 40 epochs) | `1e-4` / `3e-4` | 0.00 [−0.67, +0.66] | 5/9 | +0.02 | — | — |

- **The rule was not met at any size, and the sign is the opposite of the hypothesis.** With few images, covariance weighting cost OCF 1–2 points against tuned BP; the rules draw level only at 500 images per class.
- **The limits do not change this:**
  - At 50 and 100 per class, OCF's selected rate was the top of the grid, but its stopping-half accuracy was nearly flat between `3e-4` and `1e-3`. At 10 per class its selected rate was mid-grid, and it still trailed.
  - The 4,000-update budget works against BP: its selected runs stopped at the last evaluation in 2, 5 and 1 cells.
  - Taking each rule's best rate per cell, which is optimistic for both, OCF still trails at every size.

**What it means**

- **Covariance weighting is not a useful regulariser when data are few.** On BP features it costs accuracy, with the gap largest at 50 images per class.
- **On densely gated (EBD) features with 40 epochs, all-layer OCF beats tuned BP by 2.39 points.** This is the first comparison in the project where OCF beats BP with BP's horizon matched and its rate grid bracketing its best rate. It is exploratory and adaptive, so it needs a fresh-cell replication before being cited.
- **At 20 epochs the two were level.** Stage 2B's earlier 2.48-point lead was mostly BP's untuned recipe; the new lead comes from OCF continuing to improve with longer training while BP plateaus.
- **About 70% of that lead comes from adapting the convolutions (check C).** On these features OCF gains more than BP from its convolutions, the reverse of the BP-backbone result.
- **The practical case is not made.** The EBD backbones are weak sources, and BP backbones fine-tuned with BP remain the more accurate combination overall. The question that decides whether this is a research direction is whether the lead holds on a strong backbone whose gating is also dense.

**Design check: can a strong backbone keep densely shared gating? Alignment yes; the accuracy rule missed by 0.29 point**

- **Question:** EBD features let fixed feedback align with the convolution gradients, but they are weak. Does a BP-pretrained backbone with a leaky ReLU keep that alignment at close to normal source accuracy?
- **Backbone:** [`runs/bp_leaky03_backbone_cifar100_s1`](../runs/bp_leaky03_backbone_cifar100_s1), the BP backbone s1 recipe and seeds with hidden-activation slope 0.3. Trained for 25,000 updates in 13 minutes; checkpoint replay was exact at both checkpoints.
- **Diagnostic:** [`scripts/check_gate_sharing.py`](../scripts/check_gate_sharing.py), run as [`runs/ocf_gate_sharing_check_20260917`](../runs/ocf_gate_sharing_check_20260917) with one procedure for all three backbones. It uses a CIFAR-10 anchor (target seed 49, 500 images per class, usual head warmup), estimates on 4,000 images and scores on the 1,000 held out.
- **Rule fixed before pretraining:** a full OCF-versus-BP transfer comparison follows only if both hold:
  - source accuracy is at least the ReLU BP backbones' mean minus 2 points (35.05 − 2 = 33.05%);
  - held-out conv3 mean-Jacobian update alignment is at least 0.8.

| Backbone | CIFAR-100 development accuracy (%) | Share of units active per image, conv2 / conv3 / fc3 | Mean Jacobian: share unexplained, conv2 / conv3 | Held-out update cosine, mean Jacobian, conv2 / conv3 | Held-out update cosine, OCF, conv2 / conv3 |
| --- | ---: | --- | --- | --- | --- |
| BP, ReLU (s1) | 35.40 | 0.52 / 0.29 / 0.04 | 0.96 / 0.91 | +0.24 / −0.06 | +0.34 / −0.02 |
| EBD (s1) | 15.60 | 0.60 / 0.51 / 0.77 | 0.48 / 0.25 | +0.91 / +0.98 | +0.21 / +0.22 |
| BP, leaky ReLU 0.3 (s1) | 32.76 | 0.44 / 0.39 / 0.20 | 0.48 / 0.32 | +0.94 / +0.95 | +0.26 / +0.49 |

- **Sanity:** broadcasting through each example's exact Jacobian reproduced the BP update (cosine 1.0000) in every block for all three backbones, including the leaky one.
- **Reproduction:** the ReLU and EBD values match the [conditional feedback check](OCF_QUICK_CHECKS_20260915.md) of 15 September, which used different anchors:
  - unexplained shares 0.96 / 0.91 and 0.48 / 0.28;
  - fc3 active shares 0.043 and 0.751.
- **The rule was not met.** Conv3 alignment passed (+0.95), but source accuracy was 32.76%, 0.29 point below the 33.05% threshold, and 2.64 points below the ReLU backbone with the same seeds.
- **What was established:**
  - A slope of 0.3 gives a BP-pretrained backbone EBD-level fixed-feedback alignment in the convolutions: +0.94 / +0.95 against +0.91 / +0.98 for EBD and +0.24 / −0.06 for ReLU BP.
  - The cost is about 2.6 points of source accuracy, against about 20 for EBD pretraining.
  - Its per-example Jacobians are about as shared as EBD's (0.48 / 0.32 unexplained), even though only 20% of fc3 units are active per image. With a leaky ReLU, inactive units still pass 0.3 of the signal.
  - OCF's own conv3 alignment was +0.49, higher than on EBD features (+0.22).
- **Its training accuracy on the source probe was lower** (44.4% against 60.4% for ReLU), so the leaky backbone fits its training data less.
- **Limits:**
  - one backbone seed and one slope;
  - alignment is measured at the transfer anchor only, not during adaptation;
  - alignment is a ceiling for fixed feedback; it does not show that OCF would beat BP in training.

**Transfer on the leaky backbone: OCF does not work well; head-only is 14 points higher than on the ReLU backbone**

- **Why run it, despite the missed rule:** the user asked for a small test of whether OCF works on the leaky backbone.
- **Design:** [`runs/ocf_leaky_transfer_check_20260917`](../runs/ocf_leaky_transfer_check_20260917), the script archived there.
  - **Cells:** target seeds 43–45 with the regime check's subsets and validation split.
  - **All-layer arms, through the transfer runner** (extended to carry the slope; it reproduced a ReLU check-A anchor, curve and health exactly):
    - head-only (`1e-4`, coupled decay, 20 epochs);
    - OCF with its cosine recipe (20 epochs), and at `1e-4` without decay (40 epochs);
    - full BP at `1e-4` and `3e-4` without decay (40 epochs).
  - **fc3-only arms, on cached features:** OCF and BP at `1e-4` and `3e-4`, 40 epochs. The cached updates matched the full leaky model exactly and the library to 1.3 × 10⁻¹⁵.
  - **Selection:** each arm type keeps the variant with the best stopping-half accuracy.
  - **Interruption:** the run was stopped once by the user and resumed; anchors were re-verified by hash, and the interrupted arm reran from the start.
- **ReLU reference:** head-only on BP backbone s1 for the same three cells ([`runs/ocf_relu_head_reference_20260917`](../runs/ocf_relu_head_reference_20260917), identical subsets and validation split).

| Arm (selected variant) | Scoring half at stop (%) | Mean stop epoch | fc3 units active per image | conv2 norm ratio |
| --- | ---: | ---: | ---: | ---: |
| ReLU backbone, head-only | 44.35 | — | — | — |
| Leaky backbone, head-only | 58.16 | 12.0 | 0.20 | 1.00 |
| fc3-only OCF (`1e-4`) | 59.13 | 9.3 | 0.20 | — |
| fc3-only BP (`1e-4`) | 60.21 | 16.0 | 0.20 | — |
| All-layer OCF (`1e-4`, no decay, 40 epochs) | 57.77 | 22.0 | 0.26 | 1.01 |
| Full BP (`1e-4`, no decay, 40 epochs) | 60.39 | 27.3 | 0.21 | 1.38 |

| Contrast (scoring half, points; 3 cells) | Mean | 95% interval | Positive | Per cell |
| --- | ---: | ---: | ---: | --- |
| All-layer OCF − head-only | −0.39 | [−2.52, +1.75] | 1/3 | −1.38, −0.10, +0.32 |
| fc3-only OCF − head-only | +0.97 | [+0.05, +1.88] | 3/3 | +0.60, +0.94, +1.36 |
| All-layer OCF − fc3-only OCF | −1.35 | [−2.66, −0.05] | 0/3 | −1.98, −1.04, −1.04 |
| Full BP − head-only | +2.23 | [+0.51, +3.94] | 3/3 | +1.92, +1.72, +3.04 |
| Full BP − fc3-only BP | +0.18 | [−0.42, +0.78] | 2/3 | −0.08, +0.20, +0.42 |
| All-layer OCF − full BP | −2.61 | [−4.41, −0.82] | 0/3 | −3.30, −1.82, −2.72 |
| fc3-only OCF − fc3-only BP | −1.08 | [−2.14, −0.02] | 0/3 | −1.40, −0.58, −1.26 |
| Leaky − ReLU backbone, head-only | +13.81 | [+13.08, +14.54] | 3/3 | +13.76, +14.14, +13.54 |

- **Readings stated before running:**
  - All-layer OCF did not beat head-only in every cell (1/3).
  - Adapting the convolutions subtracted from OCF (−1.35, 0/3).
  - All-layer OCF trailed full BP in every cell (−2.61).
- **The EBD-backbone result does not carry over.** High mean-Jacobian alignment at the anchor (+0.95 at conv3) did not make OCF's convolution updates useful, and OCF's fc3 updates also trailed BP's.
- **On this backbone the convolutions matter little even for BP (+0.18);** almost all of BP's gain is at fc3. On EBD features, adapting the convolutions gave BP +3.76 and OCF +5.47. OCF's EBD win therefore appears tied to weak features that need much convolution adaptation, not to dense gating alone.
- **The largest effect is in head-only transfer.**
  - With only a new readout, the leaky backbone scored 58.2% against 44.4% for the ReLU backbone with the same seeds, on identical cells, despite lower CIFAR-100 accuracy (32.8% against 35.4%).
  - The ReLU backbone's fc3 has about 4% of units active per image.
  - **Not established: why.** The ReLU backbone's fc3 is sparse per image, but that is not the same as dead units: different images activate different units. In stage 3A only 11% of fc3 units never activated on the measured development images at the anchor.
  - **Fine-tuning does not revive units.** OCF gained +8.3 points while raising the never-active fraction to 32% (fc3 only) and 48% (all layers), so a simple "reviving dead units" account does not fit.
  - **Also not established:** the leaky and ReLU backbones differ in their whole pretrained trunk, not only in fc3's activation, so the gap cannot yet be attributed to fc3.
  - **Hypothesis to test:** the pretrained fc3 transformation restricts access to target-useful information, and adaptation changes that restriction. Same-backbone probes before and after fc3, with a directly solved ridge readout, and targeted fc3 interventions are the tests.
- **Limits:** one leaky backbone seed, one slope, three cells, and one ReLU backbone for the reference; exploratory and after a missed rule.

**Version note**

A first version also included BP at `3e-4`, BP with its locked recipe, OCF at `3e-4` without decay, a 30-epoch horizon and 8,000 fc3 updates, run as six parallel processes. One process already keeps the GPU at about 97%, so the six only queued (a projected 8–9 hours). It was stopped after only the three head-only arms of its first cells had finished, before any BP or OCF result existed, and the design was cut to the version above. Those head-only arms are identical under both versions and were kept; the anchors were re-verified by hash. The stopped script and logs are archived with a `v1_stopped` suffix.
