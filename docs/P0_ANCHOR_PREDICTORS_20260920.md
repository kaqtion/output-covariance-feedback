**P0 — do any anchor predictors rank the measured outcomes? — 20 September 2026**

The [phase plan](FEEDBACK_COMPATIBILITY_PHASE_PLAN.md)'s gate. Nine candidate quantities were measured at one common anchor on all seven CNN backbones and screened against the convolutional outcomes already published. **The gate passes, for one quantity.** This eliminates most of the candidate list and leaves a single surviving family to test prospectively; it establishes nothing on its own.

**Setup.** One anchor per backbone: CIFAR-10 training partition, target seed 49, 500 images per class, the usual 30-epoch head warm-up, 4,000 calibration examples, 512 examples for the covariance spectrum. Measurement is at an unchanged anchor — the script asserts the parameter hash is unmoved — and reads no adaptation outcome. Run: [`runs/anchor_predictors_20260920`](../runs/anchor_predictors_20260920) via [`measure_anchor_predictors.py`](../scripts/measure_anchor_predictors.py); gate by [`rank_anchor_predictors.py`](../scripts/rank_anchor_predictors.py).

**Implementation check.** At fc3 the Stein cosine is exactly 1.000 and the residual is at machine precision (≤ 6.4 × 10⁻¹⁵) on all seven backbones, which is what `Cov(Wh, h) = W Σ` requires at a linear readout. The measurement reproduces the identity it should.

**Outcome variable.** The convolutional contribution, how much each rule gains from adapting conv1–conv3 rather than fc3 alone:

| Backbone | OCF conv gain | BP conv gain | Δ_conv | Source |
| --- | ---: | ---: | ---: | --- |
| EBD s1/s2/s3 | +5.47 | +3.76 | **+1.71** | [regime check C](OCF_REGIME_CHECK_20260917.md) |
| BP s1/s2/s3 | +0.05 | +1.44 | **−1.39** | [fc3 follow-up](OCF_FC3_BP_FOLLOWUP_RESULTS.md) |
| leaky03 s1 | −1.35 | +0.18 | **−1.53** | [compatibility diagnostics](OCF_COMPATIBILITY_DIAGNOSTICS_20260917.md) |

These come from different protocols and horizons, and the BP and leaky values are group-level. They are adequate to *eliminate* a predictor, not to fit one; P1 re-measures them under a single protocol.

**Declared criterion.** A predictor separates at a block if all three EBD values fall strictly on one side of all four non-EBD values, and survives if it separates at conv2 and conv3. Written before any value from this run was read.

**Result at the two required blocks**

| Predictor | EBD s1/s2/s3 | BP s1/s2/s3 | leaky03 | conv2 | conv3 |
| --- | --- | --- | --- | :-: | :-: |
| Preconditioning rotation, cos(E[J], E[J]Σ) | .083 / .082 / .077 | .325 / .327 / .321 | .192 | **sep** | **sep** |
| Cross-path mass, 1 − that | .917 / .918 / .923 | .675 / .673 / .679 | .808 | **sep** | **sep** |
| OCF vs mean Jacobian, cos(C, E[J]) | .072 / .075 / .071 | .274 / .261 / .270 | .180 | **sep** | **sep** |
| Stein cosine, cos(C, E[J]Σ) | .851 / .889 / .909 | .807 / .807 / .803 | .931 | — | — |
| Stein residual | .526 / .458 / .418 | .590 / .591 / .596 | .366 | — | — |
| Effective rank of Σ | 59.1 / 65.2 / 61.1 | 58.2 / 60.0 / 54.8 | 75.7 | — | sep |
| Stable rank of Σ | 6.17 / 7.37 / 6.26 | 7.78 / 8.29 / 7.11 | 8.25 | — | sep |
| Condition number of Σ | 1.1e4 / 7.7e3 / 8.5e3 | 9.7e7 / 7.5e7 / 2.2e4 | 4.9e10 | sep | — |
| Top-eigenvalue share | .162 / .136 / .160 | .129 / .121 / .141 | .121 | — | sep |

**The three survivors are one quantity.** Cross-path mass is exactly one minus the preconditioning rotation. `cos(C, E[J])` is the same rotation measured through OCF's own estimate rather than through the oracle, and at fc3 the two are numerically identical, as `Cov(Wh, h) = WΣ` forces. So P0 leaves **one surviving predictor: how far the activity covariance turns the true mean credit direction.**

**Its direction is the counterintuitive one.** OCF does better where its feedback is *least* aligned with the true credit direction: rotation .08 on EBD features where OCF gains, .32 on BP features and .19 on leaky where it does not. That is consistent with the earlier finding that [a more accurate replacement feedback optimized better and generalized worse](OCF_COMPATIBILITY_DIAGNOSTICS_20260917.md), and with the contribution screen, where the rules that tracked the true direction most closely were the ones that merely reproduced backpropagation. The coherence is encouraging and is also a reason for suspicion: a predictor that agrees with everything already believed is the kind that fails first on held-out data.

**What P0 eliminated.** The Stein residual and Stein cosine do not separate at either required block, so how far real ReLU activity departs from the Gaussian argument does not track the outcome. Neither does the condition number. Effective rank, stable rank and top-eigenvalue share separate at conv1, conv3 and fc3 but **not at conv2**, so they fail the declared criterion; they are not eliminated as ideas, but they cannot be the predictor as defined here.

**Three reasons this is a screen and not a finding**

- **The comparison is really one pretraining rule against another.** The three EBD backbones are seed replicates, so "separates EBD from the rest" is satisfied by *any* quantity that differs between EBD-trained and BP-trained networks. The surviving predictor may be detecting the pretraining rule rather than a mechanism. The leaky backbone is the one point that argues otherwise — it is BP-trained, OCF fails on it, and the predictor places it on the failing side — but that is a single backbone.
- **EBD backbones are much weaker networks**, reaching 15.5–16.5% CIFAR-100 accuracy against about 35% for BP. Representation quality is confounded with pretraining rule throughout, and could drive the rotation, the spectra, or both.
- **The criterion was blind only with respect to the leaky backbone.** Non-uniform `cos(C, E[J])` values for the BP and EBD backbones were visible in earlier `alignment.json` artifacts before the criterion was written, so for that predictor the BP-versus-EBD separation was partly known in advance. No value from this uniform run had been read when the criterion was fixed, and the leaky value was unknown.

With three against four, perfect separation alone would arise by chance about 6% of the time for a single predictor, and nine were screened.

**What follows**

P1 and P2 as planned, with one emphasis added by this result: the new backbones must **break the confound between pretraining rule and representation quality**. BP-family variants that vary training length, width and regularization span a range of representation quality at a fixed pretraining rule, and the surviving predictor has to order *those* before it can be locked at P3. If the rotation only ever separates EBD from BP, it is a detector for the pretraining rule and the phase ends.
