**Locked prediction: covariance concentration — 21 September 2026**

Written while `runs/broadcast_comparator_20260921` is running and **before any of its results have been read**. The screen's three Δ values at target seed 53 do not exist yet.

**Where this came from, stated plainly.** After the [rotation predictor failed prospectively](P3_RESULTS_20260921.md), four spectral quantities were screened post-hoc against the six Δ values already measured at seed 43. Two of them — stable rank and top-eigenvalue share, which are the same quantity mirrored — ranked those outcomes at Spearman −0.89 and +0.89 at conv3. **That is an in-sample fit on outcomes already seen, after screening, and the immediately preceding phase demonstrated that exactly this kind of fit (ρ = −0.93 in sample) can collapse to −0.43 out of sample.** This document exists so the quantity gets one blind reading rather than none.

**The quantity.** Stable rank of the activity covariance at conv3, `trace(Σ) / λ₁`, measured at the common anchor from the example Gram matrix. Low stable rank means the covariance is concentrated in few directions.

**The mechanism it implies.** OCF's feedback is approximately `E[J]Σ`. When Σ is concentrated, the broadcast update is the true mean credit projected onto a few dominant directions — a low-rank constraint rather than a better credit estimate. That predicts the signature this project keeps finding where OCF wins: much smaller weight displacement, higher training error, better validation accuracy. The claim is that OCF's advantage is a confinement effect, not an estimation effect.

**Measured values for the three backbones in the running screen**

| Backbone | conv3 stable rank | conv2 stable rank | predicted Δ rank |
| --- | ---: | ---: | :-: |
| bp_tiny_s1 | 3.905 | 4.279 | 1 (largest Δ) |
| ebd_s1 | 5.280 | 6.169 | 2 |
| bp_s1 | 10.205 | 7.229 | 3 (smallest Δ) |

**Predictions, fixed now**

1. **Ordering.** Δ(bp_tiny_s1) > Δ(ebd_s1) > Δ(bp_s1) at target seed 53 under the corrected grid, where Δ is OCF minus BP on the scoring half at each rule's stopping-selected recipe.
2. **Sign.** Δ(bp_s1) < 0 and Δ(bp_tiny_s1) > 0.
3. **Not predicted, recorded for contrast.** The failed rotation predictor orders these three ebd_s1 > bp_tiny_s1 > bp_s1. The two predictors disagree on the top pair, so this screen separates them.

**Readings**

- **Survives** if both 1 and 2 hold. It then earns an interventional test — deliberately reshaping a backbone's activity spectrum and checking whether OCF's advantage moves with it — which is a causal test rather than another correlation.
- **Fails** if the ordering breaks. Two consecutive predictors failing out of sample would mean the anchor-measurable family is exhausted for now, and the method paper should rest on the measured regime alone with no mechanism claim.

**Weakness of this test, stated in advance.** These are the same three backbones whose Δ was already seen at seed 43, re-measured at a new target seed with a corrected rate grid. It tests seed and grid robustness of the ordering, **not** generalization to unseen representations. Passing does not establish the predictor; it only keeps it alive for the interventional test. Three points also cannot produce a meaningful rank correlation, which is why the reading is an explicit ordering rather than a ρ threshold.
