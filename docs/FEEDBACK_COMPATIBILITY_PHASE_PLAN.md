**Feedback-compatibility phase — plan, 20 September 2026**

**Research question.** Given a pretrained network, can a quantity measured *before any hidden-layer adaptation* predict how well a shared-feedback rule will adapt it, relative to backpropagation?

Formally, for a pretrained backbone \(b\), a target task and an adapted layer set \(k\), let the outcome be
\[
\Delta(b,k) = \text{accuracy}\big(\text{OCF at its own selected rate}\big) - \text{accuracy}\big(\text{BP at its own selected rate}\big),
\]
measured on the scoring half. The claim under test is that some anchor-measurable \(\pi(b,k)\), computed with no access to \(\Delta\), predicts \(\Delta\)'s sign and ordering on backbones generated after \(\pi\) is locked.

**Working title.** *When Is Shared Feedback Enough? Predicting Local-Rule Compatibility from a Pretrained Representation.* Alternates: *Feedback Compatibility of Pretrained Representations*; *Predicting Where Broadcast Credit Assignment Fails*.

**Why this framing.** Every previous phase terminated in one of two ways: the rule matched BP because it reduced to BP, or it failed and the failure was specific to one representation. Both are data about *when* shared feedback suffices. Under this framing the accumulated negatives become validation points rather than dead ends, and the contribution is a prediction rather than a horse race.

**Candidate predictors, all measured at the anchor** (pretrained backbone, warmed head, target data, before adapting any hidden layer)

| Predictor | Meaning | Status |
| --- | --- | --- |
| Shared-feedback residual \(\rho_k\) | Held-out residual of the best shared matrix \(F^*_k\) against the true per-example credit \(J_k^\top e\). High \(\rho\) means no shared matrix can work. | Implemented ([`check_shared_feedback.py`](../scripts/check_shared_feedback.py)) |
| Estimator gap | Cosine between OCF's tracked \(\operatorname{Cov}(\hat y, h_k)\) and \(F^*_k\) / the mean Jacobian. | Implemented (same script) |
| **Cross-path mass** | Fraction of \(\operatorname{Cov}(\hat y, h_k)\) not attributable to the direct path out of \(h_k\) — the \(B\operatorname{Cov}(s,u)\) term that [decided the contribution screen](OCF_CONTRIBUTION_RESULTS_20260920.md). | **Not implemented for convolutional layers** |
| Conditioning of \(\operatorname{Cov}(h_k)\) | Condition number and effective rank. | Trivial; reuse the contribution-study code |
| Gate dispersion | Across-example variance of the effective per-unit derivative. | Implemented ([`check_gate_sharing.py`](../scripts/check_gate_sharing.py)) |
| Accessible target information | Ridge-probe accuracy from \(h_k\) against the trained head. | Implemented ([`probe_fc3_access.py`](../scripts/probe_fc3_access.py)) |

**Stages**

**Outcome, 21 September 2026.** The phase is closed. The locked prediction was scored and [did not pass](P3_RESULTS_20260921.md): the sign flip it called held (+4.58 on a weak BP backbone, the first time shared feedback has beaten backpropagation on BP-pretrained features here), but the ordering failed at Spearman −0.43 against a required −0.70. Per the falsification clause below, the predictive-quantity framing is dropped rather than refitted. A narrower regime claim survives and is described in the results.

**Progress, 20 September 2026.** P0 is complete and [passed for one quantity](P0_ANCHOR_PREDICTORS_20260920.md): how far the activity covariance turns the mean credit direction. The Stein residual, the condition number and the rank measures were eliminated. That result also reordered what follows: **P2 now runs before P1**, because re-measuring outcomes on the same seven backbones does nothing about the confound between pretraining rule and representation quality, while widening the backbone set does. The uniform outcome protocol is then defined once and run over the widened set instead of twice. Five BP-family variants were declared and trained on 20 September: `bp_short` (5,000 updates), `bp_long` (50,000), `bp_narrow` (quarter width), `bp_leaky01` (slope 0.1) and `bp_decay` (100x weight decay).

- **P0 — retrospective ranking (decision gate, complete).** Implement the convolutional cross-path measure, unify the six predictors into one anchor pass emitting a fixed vector per (backbone, layer), run it on the seven existing CNN backbones, and check whether any predictor ranks the outcomes already measured. Exploratory and post-hoc by construction. **If nothing ranks, the phase stops here** and no further compute is spent. Cost: implementation plus a few GPU-hours.
- **P1 — uniform outcome pass.** Existing \(\Delta\) values come from different protocols run on different dates. Re-measure them once under a single protocol: both rules rate-screened over the same grid on the same cells. Roughly 10 min per arm on this GPU; 12 arms per backbone-cell.
- **P2 — widen the backbone population.** Generate BP-family variants spanning the predictor range: activation slope, weight decay, augmentation, width, training length, label smoothing. A CNN source run costs about 40 minutes, an EBD source run about 4 hours, so 10–16 new backbones is roughly one unattended day.
- **P3 — lock and predict.** Declare one predictor, one functional form and a per-backbone sign prediction for a held-out set, hashed before those outcomes are run. Then run them. The headline is the held-out sign accuracy and rank correlation, not an in-sample fit.
- **P4 — architecture generality.** ResNet-20 and the contribution modules supply two further points. **Their outcomes are already known, so they are retrospective checks, not blind predictions**, and must be reported as such.
- **P5 — positioning, assessment, writing.** Verify the closest comparators against primary sources — in particular whether covariance-based recovery of a forward matrix duplicates weight mirrors (Akrout et al., NeurIPS 2019) — then the single locked assessment evaluation.

**Statistical scope.** With roughly 16 development and 8 held-out backbones, the claim is a rank correlation plus a per-backbone sign prediction. No effect-size or equivalence claim is available at this scale. Backbones sharing a target task and validation examples are not independent, and intervals must be blocked accordingly, as in the [BP control screen](OCF_BP_CONTROLS_20260918.md).

**What would falsify the phase.** No anchor predictor ranks the existing outcomes at P0; or a predictor ranks them in-sample but fails on the locked held-out set at P3. Either outcome is reportable and ends the line of work.

**Not in scope for now.** Controlled coupling of the contribution modules is paused: it is the most expensive remaining item and its best case is a boundary on an architecture whose novelty is contested. It resumes only if P3 succeeds and the boundary becomes the natural follow-up.
