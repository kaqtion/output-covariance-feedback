**Claims and theory — 15 September 2026**

**Status.** This document fixes the claims the paper will make and the theory behind them, before stage 3B. Stage 3B, the single comparison on the protected assessment partition, is designed to test only the contrasts named here; its [draft protocol](OCF_STAGE3B_PROTOCOL.md) follows from this document.

Every number comes from the linked results documents, and each piece of evidence is labelled:
- **declared:** its analysis was fixed before the run;
- **exploratory:** it was not.

No result so far uses the assessment partition.

**Setting**

- **Network:** a CNN with three convolutional blocks, a hidden fully connected layer fc3 and a linear readout fc4.
  - conv1: 3 → 128 channels, 5×5.
  - conv2: 128 → 64 channels, 5×5.
  - conv3: 64 → 64 channels, 2×2 with stride 2.
  - fc3: 1,024 → 1,024.
  - fc4: 1,024 → 10.
  - Each hidden block has a ReLU, conv1 and conv2 are followed by 2×2 average pooling, biases are zero and frozen, and arithmetic is float64.
- **Transfer:**
  - Backbones: three pretrained with BP on CIFAR-100, reaching about 35% development accuracy.
  - Target: CIFAR-10, with a new readout warmed on frozen features.
  - Adaptation: 500 images per class unless stated, batch 16, mean squared error on one-hot targets, Adam.
- **Hidden-layer rules:**
  - backpropagation (BP);
  - native EBD;
  - direct broadcast rules: OCF, random direct feedback (DFA) and a DKP-style port;
  - fixed Jacobian oracles.
  The readout always receives its exact local gradient.
- **Partitions:**
  - CIFAR-10 training partition: target subsets, head warmup, validation splits.
  - Development partition: stages 1–3A and the follow-up.
  - Assessment partition: protected, and not yet loaded by any run.

**Claim 1: EBD does not fine-tune pretrained features in this setting, and fails most severely on BP-pretrained features**

*Proposed wording.* On BP-pretrained features, native EBD adaptation ends far below continued head-only training: 13.6 to 21.3 points below it in two declared screens, and below it in every cell. Part of the failure traces to EBD's broadcast matrix, whose label term −Cov(y, h) points against the task gradient in three of the four hidden blocks at BP-pretrained anchors. This motivates OCF, which keeps only the model term Cov(ŷ, h).

| Evidence | Type | Result |
| --- | --- | --- |
| [Stage 1](OCF_REPLICATION_STAGE1_RESULTS.md): 100 images per class, 9 cells | Declared | Native EBD 18.7–23.5% at three learning rates, against head-only 40.0%; below head-only in 9/9 cells at every rate. conv2 zero fraction 0.74–0.83, against 0.48. Exact restoration of EBD's own surrogate gradient still ended 3.41 points below head-only (9/9) |
| [Stage 2B](OCF_STAGE2B_RESULTS.md): 500 images per class, 9 cells | Declared | Native EBD 31.96%, against head-only 45.59% (−13.63 ± 2.58 points, 0/9 cells above) |
| Stage 2B, EBD-pretrained backbones | Declared | Native EBD 38.20%, against head-only 44.97%: also below head-only in 9/9 cells. Its shortfall against BP was 21–24 points after BP pretraining and 8–12 after EBD pretraining; the source-rule interaction was positive in 3/3 seed blocks |
| Stage-1 anchor alignment, 9 cells | Declared diagnostic | Label term −Cov(y, h): cosine −0.30 / −0.17 / +0.06 / −0.37 with the task gradient (conv1 / conv2 / conv3 / fc3). Centered EBD matrix = OCF matrix + label term, to 2.1 × 10⁻¹⁴ |
| [Probes](EBD_EXPLORATORY_TRANSFER_PROBES.md): one seed | Exploratory | Long-memory histories make updates overshoot. The surrogate objective rewards suppressed activity |

*Not claimed.*
- That EBD adapts EBD-pretrained features well: it also fell below head-only there, by less.
- That BP features are uniquely incompatible with EBD. The EBD backbones are much weaker sources (15.5–16.5% CIFAR-100 accuracy against about 35%), and every recipe was locked on BP backbones.
- Anything beyond this CNN, loss and transfer pair.

*Stage 3B.* Not retested. The shortfall is 13–21 points in two declared stages, and no cell came near head-only.

**Claim 2: at the last hidden layer, OCF and BP are practically equivalent once each is tuned fairly**

*Proposed wording.*
- For the hidden layer directly below the linear readout, OCF's feedback matrix equals the readout weights times the layer's activity covariance (Proposition 1). Its update is therefore BP's update with the backpropagated vector multiplied by that covariance.
- *[Becomes a declared result only if stage 3B's equivalence test supports it:]* When each rule's learning rate is tuned, weight decay is removed and both rules stop by the same validation rule, fc3-only OCF and fc3-only BP reach practically the same accuracy.

| Evidence | Type | Result |
| --- | --- | --- |
| Proposition 1 | Theory | Exact identity: Cov(ŷ, h_fc3) = W Σ_fc3 |
| [Whitening check](OCF_QUICK_CHECKS_20260915.md): 3 anchors | Exploratory | Full whitening recovers BP's fc3 update direction: cosine +1.00. Plain OCF +0.33, diagonal whitening +0.54 |
| [fc3 quick check](OCF_QUICK_CHECKS_20260915.md): 9 cells, validation split; tuned rates, no weight decay, early stopping | Exploratory | fc3-only BP − fc3-only OCF: 0.00 points [−0.67, +0.66]. Selected rates: `1e-4` for BP, `3e-4` for OCF |
| [Stage 3A](OCF_STAGE3A_RESULTS.md): 27 cells | Declared | fc3-only OCF +8.32 points [+8.08, +8.57] over head-only, 27/27 cells, no failures; within 0.05 point of all-layer cosine OCF |
| [Stage-3A follow-up](OCF_FC3_BP_FOLLOWUP_RESULTS.md): 27 cells, locked recipes | Declared, post hoc | fc3-only OCF ahead of fc3-only BP by 0.97 point [0.64, 1.29], under recipes that favoured OCF (coupled decay, untuned rates, OCF's locked epoch). On the quick check's cells the same locked recipes gave only 0.23, and removing decay at a shared rate put BP 0.76 ahead |

*Not claimed.*
- That OCF is better than BP at fc3.
- That equivalence is already established. The only fair-tuning evidence is 9 exploratory cells, and their interval is wider than a 0.5-point margin; stage 3B tests it.
- That OCF uses no readout information at fc3: its feedback carries W Σ.
- Anything about broadcast outputs that are not linear in the layer's activity, such as softmax probabilities.

*Stage 3B.* Hypothesis H2: an equivalence test of fc3-only OCF against fc3-only BP.

**Claim 3: that equivalence does not extend to the convolutional layers**

*Proposed wording.*
- **Accuracy:** letting BP also adapt the convolutional layers adds accuracy beyond fc3-only BP, while letting OCF adapt them adds nothing measurable.
- **Alignment:** at BP-pretrained anchors, the fixed-feedback constructions we tested gave little alignment with the gradient in the convolutional layers. They were OCF; its diagonal-, channel- and full-whitened versions; and the mean-Jacobian and preconditioned-Jacobian oracles.
- **Training:** training all layers with fixed random feedback, a DKP-style port, or either Jacobian oracle degraded the network.

| Evidence | Type | Result |
| --- | --- | --- |
| Stage-3A follow-up: 27 cells | Declared, post hoc | Full BP − fc3-only BP: +1.44 points [+1.18, +1.70], 25/27 cells, with matched recipes |
| Stage 3A: 27 cells | Declared | All-layer cosine OCF − fc3-only OCF: +0.05 point [−0.41, +0.52]. The two recipes differ in schedule |
| Stage-2B anchors: 9 cells | Declared diagnostic | Mean cosine with the task gradient, conv1 / conv2 / conv3: OCF +0.09 / +0.07 / +0.02; mean Jacobian +0.27 / +0.24 / +0.23; preconditioned Jacobian +0.06 / +0.11 / +0.05. At fc3: +0.33, +1.00 and +0.33 |
| Whitening check: 3 anchors | Exploratory | Best whitened OCF: +0.16 / +0.21 / +0.15. Mean Jacobian: +0.31 / +0.31 / −0.04 |
| Training all layers with fixed feedback | Declared | Mean-Jacobian oracle (`1e-4`): diverged in 7/9 cells at 500 images per class (stage 2B), though it stayed near 42% at 100 per class (stage 2A). Preconditioned oracle: below head-only by epoch 10 in 8/9 cells (stage 2B). Random feedback: 11–22% (stage 1) and 16.2% (stage 2B). DKP-style port: 10–15% (stage 2A); this is our port, not the published method |
| OCF alignment during training | Declared diagnostic | Convolutional alignment rose to about +0.23 by epoch 10 (stage 2B) and was +0.24 / +0.17 for conv2 / conv3 at epoch 20 (stage 3A), without a measurable accuracy benefit |
| EBD-pretrained anchors (stage 2B) | Declared diagnostic | Mean-Jacobian alignment +0.84 / +0.92 / +0.97 in the convolutions. How well fixed feedback aligns depends on the features |
| [Conditional feedback check](OCF_QUICK_CHECKS_20260915.md): 3 BP and 3 EBD anchors, held-out images | Exploratory | On BP features, the mean Jacobian conditioned on the predicted class raised held-out update alignment from +0.31 / −0.00 to +0.52 / +0.48 (conv2 / conv3); random groups gave no gain. OCF's covariance feedback conditioned the same way stayed at +0.22 / −0.18, or +0.17 / −0.07 diagonal-whitened |

*Not claimed.*
- That no fixed feedback matrix can give useful convolutional updates. This is an empirical finding about the constructions tested, not a theorem.
- That local rules cannot assign credit in convolutional layers in general, or that the finding carries over to other architectures (a ResNet is untested).
- That OCF's convolutional updates are harmful: all-layer cosine OCF is stable and matches fc3-only OCF.
- That example-dependent Jacobians are the whole explanation. Their variability is measured at six anchors (see the theory section), but only at the start of adaptation and only in this CNN.

*Stage 3B.* Claim 3 rests on two hypotheses:
- **H3a:** full BP beats fc3-only BP.
- **H3b:** BP's gain from adapting the convolutions exceeds OCF's.

**H3c** (all-layer OCF against fc3-only OCF, read against a margin) is reported but does not decide the claim.

**Theory**

*Notation.*
- Hidden blocks k = 1, …, 4 are conv1, conv2, conv3 and fc3.
- Block k has incoming activity x_k, preactivation u_k, activity h_k = ReLU(u_k) and mask m_k = 1[u_k > 0].
- The readout gives ŷ = W h_4, where W is the fc4 weight (10 × 1,024).
- The error is e = ŷ − y, and the loss per example is ‖e‖²/10.
- J_k(x) = ∂ŷ/∂h_k, of size 10 × dim(h_k), is the Jacobian from block k's activity to the output.

*Backpropagation and broadcast rules.*
- **BP** updates block k with the backpropagated vector g_k(x) = (2/10) J_k(x)ᵀ e(x). The weight gradient is m_k ⊙ g_k pulled back through x_k, summed over the batch: an outer product for fc3, and a correlation with the incoming feature maps for a convolution.
- **A direct broadcast rule** keeps the mask and the pullback but replaces J_k(x) with one matrix F_k shared by all examples, so g_k^F(x) = c F_kᵀ e(x).
- **Locality:** each layer uses only its own mask, its incoming activity, the broadcast error and F_k.

*OCF and EBD.*
- **OCF** uses F_k = Cov(ŷ, h_k), with c = 0.1. It is estimated from training batches by exponential moving averages (decay 0.99) of E[ŷ h_kᵀ], E[ŷ] and E[h_k], starting from statistics at the post-warmup anchor.
- **EBD's** centered broadcast matrix is Cov(e, h_k) = Cov(ŷ, h_k) − Cov(y, h_k), so OCF is EBD with the label term −Cov(y, h_k) dropped. Native EBD also uses long-memory, uncentered histories and decorrelation objectives; see the [probes](EBD_EXPLORATORY_TRANSFER_PROBES.md).

*Proposition 1 (last hidden layer).* If ŷ = W h_4 with W constant over the statistics, then Cov(ŷ, h_4) = W Σ_4, where Σ_4 = Cov(h_4).

*Proof.* Cov(W h_4, h_4) = W Cov(h_4, h_4). ∎

Consequences at fc3:

1. **OCF is covariance-preconditioned BP.**
   - OCF's backpropagated vector is c Σ_4 Wᵀ e(x); BP's is (2/10) Wᵀ e(x).
   - Both use the same mask and incoming activity. OCF's fc3 update is BP's with the backpropagated vector multiplied by Σ_4, up to a constant.
2. **The two agree before the mask.** For every example the two vectors have a non-negative inner product, because vᵀ Σ_4 v ≥ 0. The mask and the sum over examples remove this guarantee; measured cosines of the summed updates at the anchors were +0.30 to +0.37.
3. **Whitening recovers BP.**
   - W Σ_4 Σ_4⁺ = W P, where P projects onto the directions in which fc3's activity varies.
   - When the only zero-variance directions are never-active units, whose mask is always zero, the whitened update equals BP's.
   - Measured: +1.00 with a ridge of 10⁻³ of the mean eigenvalue.
4. **Under Adam, direction matters and scale does not.** Adam removes constant factors, apart from its ε and any coupled weight decay, so c and 2/10 are irrelevant. Σ_4 changes the update's direction.
5. **Information.** OCF never reads W, but its feedback carries W Σ_4. At this layer OCF avoids weight transport as a mechanism, not the readout's information.
6. **Tracking.** W changes during training, and the moving averages mix its recent values. The identity therefore holds only up to the lag of the average, an effective window of about 100 batches.

*Proposition 2 (deeper layers; standard results).*
- For any block k, B_k = Cov(ŷ, h_k) Σ_k⁺ is the coefficient matrix of the best linear predictor of ŷ from h_k.
- If h_k were Gaussian and the map from h_k to ŷ Lipschitz, Stein's lemma would give Cov(ŷ, h_k) = E[J_k] Σ_k.
- Then B_k = E[J_k], and OCF's feedback would be the mean Jacobian preconditioned by the activity covariance.

Remarks:
- **Post-ReLU activity cannot be Gaussian.** It is non-negative with an atom at zero; at the stage-3A anchors, 23–30% of conv2 units never activated. The Stein reading of OCF in the convolutional layers is a heuristic from the start.
  - Measured in the convolutions: whitened OCF and the mean Jacobian had cosine 0.04 to 0.42 with each other.
  - At fc3, full whitening and the mean Jacobian had cosine 0.90 to 1.00.
- **At fc3, Proposition 1 needs no distributional assumption.** J_4(x) = W for every example, so B_4 = E[J_4] = W exactly.

*Why fixed broadcast feedback is limited in the convolutional layers (an argument, not a theorem).*
- **The Jacobian depends on the example.** Below fc3, J_k(x) depends on the example through the downstream ReLU masks; pooling and flattening are fixed linear maps. A broadcast rule must use one F_k for all examples. For a convolutional layer F_k has one entry per output, channel and position, so it can vary over positions but not over examples.
- **What any fixed matrix must miss.** Write J_k(x) = E[J_k] + R_k(x), with E[R_k] = 0.
  - Among fixed matrices, E[J_k] minimizes the mean squared Jacobian error E‖J_k(x) − F‖².
  - ρ_k = E‖R_k‖² / E‖J_k‖² is the part of the Jacobian that any example-independent matrix must leave out.
  - ρ_4 = 0 at fc3.
- **The mean Jacobian is a reference, not a proven best case.** The batch update also weights the Jacobian by e(x), the mask and the incoming activity, so the matrix that minimizes Jacobian error need not maximize alignment.
- **Measured at six anchors** (exploratory; check 3 in the [quick-check note](OCF_QUICK_CHECKS_20260915.md)).
  - **conv3's Jacobian is exactly gated.** J_3(x) = W4 · diag(d(x)) · W3, where d(x) is fc3's ReLU gate pattern.
    - Hence ρ_3 = ⟨Cov(d), G⟩ / ⟨E[d dᵀ], G⟩, with G = (W4ᵀW4) ∘ (W3W3ᵀ).
    - The formula matched per-example Jacobians to 16 digits.
  - **BP features gate sparsely.**
    - fc3 is 95.7% off per example at BP anchors, against 24.9% at EBD anchors.
    - On held-out images, ρ_3 = 0.91 against 0.28, and ρ_2 = 0.96 against 0.48.
  - **The mean Jacobian matches individual Jacobians poorly on BP features.**
    - Per-example cosine: 0.30 at conv3 and 0.21 at conv2, against 0.85 and 0.72 on EBD features.
    - Independent gates of density p would give about √p: 0.21 and 0.87 at conv3.
  - **Part of the variation is predictable from forward information.** On BP features, conditioning the mean Jacobian on the predicted class:
    - barely reduces ρ_3 (0.91 → 0.85);
    - but raises held-out update alignment from −0.00 to +0.48 at conv3, and from +0.31 to +0.52 at conv2.
    Random groups add nothing.
  - **OCF's covariance statistics do not recover it.**
    - Conditioned the same ways, covariance feedback stayed between −0.18 and −0.07 at conv3.
    - On EBD features, where the mean Jacobian aligns at +0.94 / +0.98, covariance feedback aligns at only +0.24 / +0.24.
    - So in the convolutions, the gap between covariance feedback and the Jacobian exists apart from gating.

| Update at the anchor (cosine with the BP gradient) | conv1 | conv2 | conv3 | fc3 | Source |
| --- | ---: | ---: | ---: | ---: | --- |
| OCF | +0.09 | +0.07 | +0.02 | +0.33 | Stage 2B, 9 anchors |
| OCF | +0.10 | +0.19 | −0.20 | +0.33 | Whitening check, 3 anchors |
| Best whitened OCF | +0.16 | +0.21 | +0.15 | +1.00 | Whitening check |
| Mean Jacobian | +0.27 | +0.24 | +0.23 | +1.00 | Stage 2B |
| Mean Jacobian | +0.31 | +0.31 | −0.04 | +1.00 | Whitening check |
| Mean Jacobian, EBD-pretrained backbones | +0.84 | +0.92 | +0.97 | +1.00 | Stage 2B |
| Mean Jacobian, held out | — | +0.31 | −0.00 | +1.00 | Conditional check, 3 BP anchors |
| Mean Jacobian given the predicted class, held out | — | +0.52 | +0.48 | +1.00 | Conditional check |
| Mean Jacobian over 50 nearest neighbours, held out | — | — | +0.60 | — | Conditional check |
| OCF given the predicted class, held out | — | +0.22 | −0.18 | — | Conditional check |
| Mean Jacobian, EBD-pretrained, held out | — | +0.94 | +0.98 | +1.00 | Conditional check, 3 EBD anchors |

*Assumptions and failure conditions.*
1. **Linear readout.** Proposition 1 needs ŷ to be linear in the last hidden activity. It fails if the broadcast output passes through a nonlinearity such as a softmax.
2. **Slowly moving statistics.** The identity holds for the tracked estimate only up to the lag of its moving average.
3. **Non-Gaussian activity** makes the Stein reading of the convolutional feedback a heuristic.
4. **Example-dependent Jacobians** limit any example-independent feedback. This is argued and measured, not proved.
5. **Covariance preconditioning changes which units learn.** This is observed, not explained by the theory.
   - OCF leaves more fc3 units silent than BP at equal accuracy: 61% against 21% never active without weight decay, and 32% against 17% with coupled decay.
   - With coupled decay, Adam then shrinks the silent rows: 47% of fc3 rows fell below a tenth of their anchor norm, against 2% under BP.
6. **Instability when all layers adapt.**
   - At a constant `1e-4`, all-layer OCF collapsed late in 1 of 9 cells (stage 2B) and 2 of 27 (stability study). conv2's weights drifted far from the anchor (relative displacement 2.26 in stage 2B; norms 2.26–2.33 times the anchor's in the stability study), and fc3 went almost silent.
   - In the stability study, early stopping on held-out training data removed every failure of that recipe. Cosine decay removed the late collapses but not an early crash in one cell.
   - Fixed-statistic oracles failed at step sizes where tracked OCF did not (stages 2A and 2B). Why tracking helps has not been isolated.
7. **Locality.** OCF broadcasts the output as well as the error, and at fc3 its feedback carries the readout weights.

**What stage 3B has to decide**

- **Claim 2, H2:** is fc3-only OCF equivalent to fc3-only BP within 0.5 point, each with its locked tuned recipe and the same validation stopping rule?
- **Claim 3, H3a:** does full BP beat fc3-only BP?
- **Claim 3, H3b:** does BP gain more than OCF from adapting the convolutions?
- **Reported without a threshold:** gains over head-only, full BP against all-layer OCF, failures and stopped epochs.

**Outside the claims**

- **Novelty:** a systematic literature review is still required before claiming it.
- **Generality:** nothing beyond this CNN and transfer pair.
- **Training from random initialization:** only the random-backbone arms exist.
- **Comparators:** no faithful direct Kolen–Pollack or feedback-weight-matching comparison.
- **Resources:** no resource advantage is claimed.
- **EBD-pretrained results** stay secondary.
