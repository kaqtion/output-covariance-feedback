**Locked prediction before the uniform outcome run — 20 September 2026**

This document is written **before** the outcome protocol below is launched, and before any adaptation outcome exists for the new backbones. It fixes the predictor, the functional form, the protocol and the pass/fail readings. Nothing in it may be revised once the run starts; a revision means the test is abandoned and reported as abandoned.

**The predictor.** The single quantity that survived [P0](P0_ANCHOR_PREDICTORS_20260920.md): how far the activity covariance turns the mean credit direction, measured at conv2 as

  rotation = cos( Cov(ŷ, h), E[J] )

at the common anchor, with no access to any outcome. Measured values, all from anchor passes already completed:

| Backbone | CIFAR-100 source accuracy | conv2 rotation | conv3 rotation | Outcome known? |
| --- | ---: | ---: | ---: | --- |
| ebd_s1 | 16.0% | **0.072** | 0.129 | under other protocols |
| bp_tiny_s1 | 16.4% | **0.143** | 0.261 | **no** |
| bp_leaky01_s1 | 36.8% | **0.223** | 0.356 | **no** |
| bp_short_s1 | 26.0% | **0.234** | 0.364 | **no** |
| bp_s1 | ~35% | **0.274** | 0.408 | under other protocols |
| bp_long_s1 | pending | pending | pending | **no** |

`bp_tiny_s1` is the control that matters: a BP-pretrained network at the EBD backbones' accuracy. Its rotation is about twice EBD's and about half BP's, so representation quality and pretraining rule each account for part of the spread and neither accounts for all of it.

**Excluded before the run.** `bp_decay_s1` collapsed during pretraining — 1.0% CIFAR-100 accuracy, which is chance, with zero activity and numerical rank 0 at every block. It is excluded by a viability criterion declared here: a backbone enters the study only if its source accuracy exceeds chance and every block has nonzero activity. The exclusion is on pre-adaptation grounds only and no outcome for it was computed. `bp_narrow_s1` is excluded for a separate reason: its width differs from the shared target architecture and transferring it would require changing a code path that all previous results depend on.

**The outcome protocol.** One protocol for every backbone, differing only in the convolutional rule:

- Arms: OCF on conv1–conv3 with BP on fc3, against BP on conv1–conv3 with BP on fc3. fc3 trains at `1e-4` and the readout takes its exact gradient in **both** arms, so only convolutional credit differs.
- Convolutional rate grid, shared by both rules: `3e-5`, `1e-4`, `3e-4`, `1e-3`, `3e-3`.
- CIFAR-10 training partition, target seed 43, 500 images per class, 40 epochs, the `regime-check-validation-v1` stopping/scoring split, no weight decay.
- Each rule selects its rate and epoch on the **stopping** half. The outcome is

  Δ(backbone) = OCF's scoring accuracy at its selected recipe − BP's scoring accuracy at its selected recipe.

  Scoring never selects anything. A selected grid edge is reported and not extended.

**Predictions, in decreasing order of how much they would tell us**

1. **Sign flip.** Δ(bp_tiny_s1) > 0. OCF has never beaten backpropagation on any BP-pretrained backbone; the predictor says a sufficiently weak one should flip the sign. This is the claim most likely to be wrong and most informative if right.
2. **Ordering.** Δ is monotone decreasing in conv2 rotation across all backbones run: ebd_s1 > bp_tiny_s1 > bp_leaky01_s1 > bp_short_s1 > bp_s1, with bp_long_s1 placed by its rotation once measured. Scored as Spearman correlation between rotation and Δ; the prediction is ρ ≤ −0.7.
3. **Local ordering.** Δ(bp_tiny_s1) > Δ(bp_short_s1) and Δ(bp_tiny_s1) > Δ(bp_s1). This is the weakest form and the one that survives if the absolute scale is off.
4. **Point estimate.** Linear interpolation in rotation between ebd_s1 and bp_s1, anchored on whatever those two produce under this protocol, predicts Δ(bp_tiny_s1) ≈ +0.6 points. Recorded for calibration, not as a pass condition.

**Readings, fixed now**

- **Passes** if prediction 1 and prediction 3 both hold, and ρ ≤ −0.7. The predictor survives to a larger prospective test on fresh target seeds and source seeds.
- **Fails** if Δ(bp_tiny_s1) ≤ 0, or if Δ(bp_tiny_s1) is not above both Δ(bp_short_s1) and Δ(bp_s1). The predictor is then a description of the EBD-versus-BP contrast and not a predictor, and the phase ends as [the plan](FEEDBACK_COMPATIBILITY_PHASE_PLAN.md) specifies.
- **Partial** if the ordering holds but the sign does not flip. That would mean the rotation ranks representations without locating the crossing point, which is worth reporting but is a weaker claim and needs the crossing calibrated on more backbones before anything is locked.

**Scope, stated in advance.** One target seed, one source seed per condition, one architecture, one target task. Four of the six backbones are variants of a single BP source recipe, so they are not independent draws. The validation examples are the ones earlier work reused. This is a prospective test of a predictor on backbones whose outcomes did not exist when the prediction was written; it is not an estimate of an effect size, and it does not touch the assessment partition.
