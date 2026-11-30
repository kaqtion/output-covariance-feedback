**Isolated contribution-module screen — results, 19–20 September 2026**

The [architecture plan](OCF_ARCHITECTURE_PROJECT_PLAN.md)'s first prototype is complete: three trainable nonlinear modules on a frozen BP-pretrained ResNet-20, each with a direct linear route into one summed prediction, trained by five matched rules. The [implementation record](OCF_CONTRIBUTION_IMPLEMENTATION_20260919.md) documents the locked protocol; this document reports what it produced.

Runs: the [declared screen](../runs/contribution_isolated_screen_20260919) (rates `1e-5`, `1e-4`, `1e-3`) and the [declared rate extension](../runs/contribution_rate_extension_20260920) (rates `1e-3`, `3e-3`, `1e-2`). **Everything here is exploratory**, on one source checkpoint, one target seed, one module initialization and the training-partition stopping/scoring split. The assessment partition is untouched.

**Why the extension ran.** The first screen selected the top rate `1e-3` for both BP and corrected contribution feedback, so their near-equality sat at a grid edge. The extension was declared before launch, applies the same three-rate structure to all five rules, and repeats `1e-3` as a reproducibility check. The screen is therefore adaptive as well as exploratory. Its shared arms reproduced the first run's curves exactly ([audit](../runs/contribution_rate_extension_20260920/audit.json), `shared_arms_match_reference`). No further extension is authorized; `1e-2` collapsed every rule to "no adaptation", so no edge remains selected.

**Reference points**

| Reference | Stopping | Scoring |
| --- | ---: | ---: |
| Common anchor (warmed heads, modules untouched) | 70.38 | 68.08 |
| Base-head ridge readout | 69.60 | 67.64 |
| Three-stage linear (multistage) ridge readout | 71.74 | 70.28 |
| **Frozen random modules + ridge readout (strongest control)** | **72.30** | **71.64** |

The frozen-module control has the identical architecture with the nonlinear module weights left at initialization, so it measures what random nonlinear features plus a fitted readout already provide.

**Stopping-half accuracy by rule and rate** (selected epoch in parentheses; epoch 0 means the stopping half selected the anchor, i.e. no adaptation)

| Rule | `1e-5` | `1e-4` | `1e-3` | `3e-3` | `1e-2` |
| --- | ---: | ---: | ---: | ---: | ---: |
| BP | 71.66 (34) | 74.26 (32) | **76.28 (34)** | 72.70 (38) | 70.38 (0) |
| Global-output covariance, raw | 70.44 (2) | 70.38 (0) | 70.38 (0) | 70.38 (0) | 70.38 (0) |
| Global-output covariance, corrected | 70.38 (0) | 70.38 (0) | 70.38 (0) | 70.38 (0) | 70.38 (0) |
| Contribution-specific, raw | 71.08 (26) | **72.60 (30)** | 70.38 (0) | 70.38 (0) | 70.38 (0) |
| Contribution-specific, corrected | 71.68 (36) | 74.32 (40) | **75.94 (38)** | 70.96 (40) | 70.38 (0) |

**Selected recipes**

| Rule | Rate | Epoch | Stopping | Scoring | Training MSE | Module path length | Endpoint distance |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BP | `1e-3` | 34 | 76.28 | 74.54 | 0.0389 | 69.3 | 6.79 |
| Contribution-specific, corrected | `1e-3` | 38 | 75.94 | 74.30 | 0.0381 | 77.1 | 7.27 |
| Contribution-specific, raw | `1e-4` | 30 | 72.60 | 69.44 | 0.0497 | 9.8 | 1.62 |
| Global-output, raw | `1e-5` | 2 | 70.44 | 68.46 | 0.0543 | 0.09 | 0.05 |
| Global-output, corrected | `1e-5` | 0 | 70.38 | 68.08 | 0.0551 | 0 | 0 |

**What the four declared questions returned**

- **Does BP train these modules usefully?** Yes. The [capacity gate](../runs/contribution_isolated_screen_20260919/capacity_gate.json) passed on its declared terms: lower training loss than the anchor, and stopping accuracy above the anchor (+5.90) and above all six frozen-feature controls (+3.98 over the strongest). BP's selected rate is now interior, since `3e-3` and `1e-2` are both worse. The architecture therefore has adaptation capacity to explain.
- **Does isolating each module's contribution help?** Yes, decisively, and it is the difference between learning and not learning. Global-output covariance never beat the anchor by more than 0.06 points at any of the five rates, and at four of them the stopping half preferred no adaptation at all. Contribution-specific covariance reaches 72.60.
- **Does covariance correction close the remaining gap?** Yes, almost entirely: 75.94 against BP's 76.28 on the stopping half and 74.30 against 74.54 on the scoring half, with a very similar module path length. **This is the expected positive control, not a new capability** — with fixed readouts and an invertible code covariance the corrected contribution rule should reproduce each module's BP gradient, and the point of running it was to check that the implementation does what the algebra says on real features.
- **Does the effect persist during training?** Yes. Feedback quality is stable across the evaluated epochs rather than decaying.

**Feedback quality along BP's selected trajectory** (cosine to each module's true direct readout matrix \(A_l\), and to its BP gradient; three modules × five diagnostic epochs)

| Rule | Operator cosine to \(A_l\) | Operator norm ÷ ‖\(A_l\)‖ | Gradient cosine to BP |
| --- | --- | ---: | --- |
| Global-output, raw | +0.03 … +0.30 (median +0.21) | 0.019 | −0.45 … +0.40 (median +0.12) |
| Global-output, corrected | +0.05 … +0.56 (median +0.11) | 17.4 | −0.11 … +0.69 (median +0.14) |
| Contribution-specific, raw | +0.32 … +0.55 (median +0.49) | 0.007 | +0.03 … +0.68 (median +0.48) |
| Contribution-specific, corrected | +0.97 … +1.00 (median +0.99) | 0.979 | +0.97 … +1.00 (median +1.00) |

- **The cross-path term dominates the global estimate.** Covariance of the full prediction with a module's code points mostly somewhere other than that module's own readout, exactly the \(B\operatorname{Cov}(s,u)\) contamination the design anticipated. Whitening does not repair it: correction applied to the contaminated estimate multiplies its norm by about 17 while leaving its direction at median +0.11, which is why the corrected global rule is the one rule that never moved at any rate.
- **Isolation alone fixes direction only partly and scale not at all.** The raw contribution operator sits at median cosine +0.49 with 0.7% of the correct norm, so its updates are directionally half-right and tiny. That matches its behaviour: real but modest gains at small rates and immediate failure at `1e-3`.
- **The residual mismatch is conditioning.** Module 1's code covariance has condition number ~3 × 10⁴ and the worst raw alignment (+0.35); module 3's is ~5 × 10² with +0.50. After correction all three reach ≥ +0.97 despite the ridge.

**Replication on three fresh target seeds**

The screen was repeated in full at target seeds 50, 51 and 52 over the union grid (`1e-5` … `1e-2`, 25 arms each), selection redone within each seed. Runs: [t50](../runs/contribution_replication_t50_20260920), [t51](../runs/contribution_replication_t51_20260920), [t52](../runs/contribution_replication_t52_20260920); all three audits pass. This replicates the screen and its ordering; it is **not** a locked-recipe confirmation, and it reuses the same source checkpoint, module initialization and validation examples, so it tests repeatability under target-subset and batch-order resampling only.

Stopping / scoring accuracy by rule:

| Rule | t43 | t50 | t51 | t52 |
| --- | --- | --- | --- | --- |
| BP | 76.28 / 74.54 | 76.18 / 74.82 | 76.74 / 74.88 | 76.32 / 74.72 |
| Contribution-specific, corrected | 75.94 / 74.30 | 76.50 / 74.26 | 76.46 / 74.52 | 76.20 / 74.80 |
| Contribution-specific, raw | 72.60 / 69.44 | 72.54 / 70.36 | 72.92 / 70.24 | 72.20 / 70.18 |
| Global-output, raw | 70.44 / 68.46 | 70.74 / 68.78 | 69.92 / 67.80 | 70.32 / 68.24 |
| Global-output, corrected | 70.38 / 68.08 | 70.48 / 68.66 | 69.60 / 67.84 | 70.52 / 67.66 |
| *Frozen random modules + ridge (strongest control)* | *72.30 / 71.64* | *73.16 / 71.42* | *71.90 / 71.10* | *72.36 / 71.74* |

- **Every rule selected the same learning rate in all four seeds**, and the rule ordering is identical in all four. The capacity gate passed each time.
- **Corrected contribution feedback sits on top of BP, not above it.** Across the three fresh seeds the paired difference is −0.03 points on the stopping half, 95% interval [−0.80, +0.75], and −0.28 on the scoring half, [−1.09, +0.53]. Three blocks is weak uncertainty estimation, and the intervals are conditional on the fixed source and the reused validation examples. The result is consistent with the algebra and supports no accuracy preference in either direction.
- **Raw contribution feedback buys nothing on held-out data.** It is level with the strongest frozen-module control on the stopping half (+0.08 mean, sign inconsistent across seeds) and **below it in 3 of 3 seeds on the scoring half** (−1.16 mean). Isolation without conditioning does not beat random nonlinear features with a fitted readout.
- **Neither global rule exceeded the anchor by more than 0.4 points in any seed.**

**What this establishes**

- In this architecture, on these features, **contribution isolation and covariance conditioning are each necessary** for broadcast feedback to train the modules, and together they recover BP's module gradient numerically (cosine ≥ 0.97) and BP's accuracy to within 0.34 points on the selection metric.
- The corresponding **negative result is about the rule we had been studying**: OCF's own estimator — covariance of the whole output with a hidden layer's activity — is not merely weaker here, it is unusable at every learning rate tried, and the diagnostics identify the cross-path term as the reason.

**What this does not establish**

- **Not a learning-rule advantage.** Corrected contribution feedback matches BP; it does not beat it, and matching was predicted algebraically. Nothing here shows a reason to prefer it on accuracy.
- **Not yet an efficiency claim.** BP on modules hanging off a frozen backbone already avoids backpropagating through the backbone, so the comparison that matters is cost at nonzero coupling, and the corrected rule pays for a per-module covariance solve. No timing comparison is reported.
- **Not generality.** One source checkpoint, one target seed, one module initialization, one architecture, no fresh-seed confirmation, no interval. The screen is post-selection and adaptive.
- **Not the research question.** The isolated prototype was built to be easy for credit assignment. Whether the direct prediction routes still carry usable credit once modules influence later feature computation — the coupling experiment — is untested, and the runner currently rejects nonzero coupling for scientific runs.

**Artifacts**

[Screen report](../runs/contribution_isolated_screen_20260919/report.json) · [screen audit](../runs/contribution_isolated_screen_20260919/audit.json) · [extension report](../runs/contribution_rate_extension_20260920/report.json) · [extension audit](../runs/contribution_rate_extension_20260920/audit.json) · [extension protocol](../configs/contribution/isolated_rate_extension.json) · [audit script](../runs/contribution_rate_extension_20260920/audit_contribution_run.py)

Both audits pass with no issues: identical initial module states across arms, frozen backbone and readouts in every saved state, stopping-only epoch selection, saved predictions matching the reported curves exactly, and no assessment or official-test access.
