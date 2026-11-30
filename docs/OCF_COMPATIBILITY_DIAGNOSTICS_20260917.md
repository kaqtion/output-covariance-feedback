**Compatibility diagnostics: fc3 probes and shared-feedback oracles — 17 September 2026**

Two design checks that start the phase around one question: what makes a pretrained representation compatible with a different learning rule? They separate three explanations the earlier results mixed:
- **Representation limitation:** target information is poorly accessible where the readout sees the features.
- **Feedback limitation:** no single feedback matrix carries the example-dependent credit.
- **Estimator limitation:** a good shared matrix exists, but OCF's output covariance does not estimate it.

Both checks use only the CIFAR-10 training partition. Readings were fixed in each script's description before its run. Scripts and raw results are archived in the run folders.

**Experiment 1: is target information lost at fc3?**

- **Run:** [`runs/ocf_fc3_probe_check_20260917`](../runs/ocf_fc3_probe_check_20260917), script [`scripts/probe_fc3_access.py`](../scripts/probe_fc3_access.py).
- **Design:**
  - **Backbones:** seven frozen backbones (BP ReLU s1–s3, EBD s1–s3, leaky-ReLU BP s1).
  - **Cells:** target seeds 43–45, 500 images per class, the regime check's subsets and validation split.
  - **Probes:** ridge regressions onto one-hot targets at fc3's input, preactivation and output, solved directly, with and without an intercept. The ridge strength is chosen on the stopping half and scored on the scoring half.
  - **Reference:** the SGD head-only runs on identical subsets.
- **Sanity:** ridge solutions satisfied their normal equations to 6 × 10⁻¹³. No selected ridge strength lay at the edge of the grid.

| Backbone | SGD head (%) | Ridge, fc3 output (no intercept / intercept) | Ridge, fc3 preactivation | Ridge, fc3 input | Effective rank: input / preactivation / output | fc3 units active per image |
| --- | ---: | --- | ---: | ---: | --- | ---: |
| BP ReLU s1 | 44.35 | 46.10 / 46.91 | 52.23 | 51.93 | 81.9 / 16.7 / 112.4 | 0.044 |
| BP ReLU s2 | 44.01 | 46.27 / 46.73 | 51.46 | 51.78 | 77.0 / 15.7 / 94.9 | 0.042 |
| BP ReLU s3 | 44.09 | 46.00 / 46.51 | 51.48 | 51.17 | 78.2 / 15.7 / 94.2 | 0.044 |
| EBD s1 | 44.41 | 45.69 / 46.67 | 46.47 | 46.79 | 21.1 / 10.8 / 11.1 | 0.773 |
| EBD s2 | 44.58 | 45.94 / 46.51 | 45.93 | 46.82 | 23.9 / 8.7 / 10.2 | 0.747 |
| EBD s3 | 43.58 | 45.38 / 46.01 | 45.66 | 46.51 | 23.2 / 10.4 / 11.9 | 0.734 |
| Leaky BP s1 | 58.16 | 58.07 / 58.80 | 57.35 | 57.65 | 66.2 / 19.9 / 23.1 | 0.199 |

(Probe entries are scoring-half accuracy in %, means over three cells; the with-intercept probe is shown for the preactivation and input.)

- **Reading 1, optimization limit (threshold +2 points):**
  - Met only for BP s2 (+2.26); BP s1 +1.75, BP s3 +1.91, EBD +1.28 to +1.80, leaky −0.09.
  - The SGD head sits about 2 points below the ridge optimum on the ReLU and EBD backbones, a modest optimization shortfall.
- **Reading 2, fc3 activation bottleneck on all three ReLU backbones (threshold +6.9 points):**
  - Not met: the best pre-activation probe beat the output probe by 5.31, 5.05 and 4.97 points.
  - Missing the bar does not show the activation is irrelevant, nor that the gap belongs entirely to the trunk. The consistent 5-point difference below stands as a finding in its own right.
- **What the measurements show beyond the rule:**
  - **A consistent loss at fc3's ReLU.** On all three ReLU BP backbones it removes about 5 points of linearly accessible target information: probes before the ReLU reach 51–52%, after it about 47%.
  - **No such loss elsewhere.** On EBD backbones it is under 0.5 point; on the leaky backbone the output is the best site.
  - **The leaky–ReLU gap splits roughly in half.** It is +6.0 points at fc3's input, +5.6 at the preactivation and +12.1 at the output. About half is present before fc3 (a trunk difference) and about half arises at fc3's activation.
  - **Effective rank does not track access.** ReLU fc3 outputs have the highest effective rank (94–112) but the lowest probe accuracy.
- **Rough decomposition of fc3 adaptation on BP ReLU backbones.** This combines different cells and validation splits, so it is approximate only.
  - fc3-only BP reached 53.7% in the [fc3 quick check](OCF_QUICK_CHECKS_20260915.md), about 9.5 points above SGD head-only here (44.2%).
  - About 2 points of that matches the ridge optimum's advantage over SGD.
  - About 5 matches the information recovered below the ReLU.
  - About 2 exceeds any linear probe before fc3.

**Experiment 2: how well do fitted shared-credit oracles align held-out updates, and does OCF approach them?**

- **Run:** [`runs/ocf_shared_feedback_check_20260917`](../runs/ocf_shared_feedback_check_20260917), script [`scripts/check_shared_feedback.py`](../scripts/check_shared_feedback.py).
- **Anchors and sets:** as in the gate-sharing check (target seed 49, 500 images per class, usual head warmup). Feedback is fitted on 4,000 images and scored on 1,000 held out.
- **Oracles** (hidden credit g = Jᵀe, activation derivative d):
  - the mean Jacobian;
  - the task-weighted shared oracle E[eeᵀ]⁻¹E[egᵀ];
  - the derivative-weighted shared oracle, which minimizes E[Σⱼ dⱼ²(gⱼ − fⱼᵀe)²] unit by unit;
  - both oracles conditioned on the predicted class, shrunk toward the global oracle by 50 pseudo-examples. This shrinkage was added after a small smoke run showed unshrunk per-unit class fits overfitting, before the real run.
  - OCF, plain and diagonally whitened.

  All oracles use BP's Jacobians and are diagnostics, not local rules.
- **Sanity:**
  - exact per-example Jacobians reproduced the BP update (cosine 1.0000) everywhere;
  - on the fitting set, each oracle's error was no larger than any other matrix's at its best scale.

Held-out update cosine with the BP gradient; derivative-weighted credit explained in parentheses:

| Backbone | Block | Mean Jacobian | Shared oracle, derivative-weighted | Class-conditional oracle, derivative-weighted | OCF | OCF, diagonal-whitened |
| --- | --- | --- | --- | --- | --- | --- |
| BP ReLU s1 | conv2 / conv3 | +0.24 / −0.06 | +0.36 / +0.19 (0.08 / 0.15) | +0.55 / +0.68 (0.07 / 0.15) | +0.34 / −0.02 | +0.17 / −0.01 |
| BP ReLU s2 | conv2 / conv3 | +0.15 / −0.03 | +0.20 / +0.12 (0.08 / 0.15) | +0.31 / +0.52 (0.09 / 0.16) | +0.33 / −0.06 | +0.27 / −0.09 |
| BP ReLU s3 | conv2 / conv3 | +0.32 / +0.01 | +0.30 / +0.06 (0.08 / 0.15) | +0.43 / +0.63 (0.08 / 0.16) | +0.11 / −0.33 | +0.16 / −0.25 |
| EBD s1 | conv2 / conv3 | +0.91 / +0.98 | +0.95 / +0.99 (0.54 / 0.76) | +0.97 / +1.00 (0.55 / 0.77) | +0.21 / +0.22 | +0.18 / +0.27 |
| EBD s2 | conv2 / conv3 | +0.95 / +0.98 | +0.96 / +0.98 (0.56 / 0.72) | +0.97 / +0.99 (0.58 / 0.74) | +0.24 / +0.37 | +0.26 / +0.35 |
| EBD s3 | conv2 / conv3 | +0.89 / +0.98 | +0.96 / +0.99 (0.53 / 0.72) | +0.97 / +0.99 (0.55 / 0.73) | +0.41 / +0.34 | +0.43 / +0.25 |
| Leaky BP s1 | conv2 / conv3 | +0.94 / +0.95 | +0.94 / +0.95 (0.61 / 0.74) | +0.95 / +0.96 (0.63 / 0.77) | +0.26 / +0.49 | +0.24 / +0.41 |

- **fc3:**
  - Every oracle reaches 1.00, as Proposition 1 requires.
  - OCF reaches +0.30 to +0.37 on BP backbones (+0.50 to +0.53 diagonally whitened), about +0.06 on EBD and +0.23 on leaky.
- **What the oracles do and do not optimize.** Each oracle minimizes per-example hidden-credit error (derivative-weighted where stated). None directly maximizes the held-out alignment of summed weight updates after the incoming-activity pullback, so a poor oracle does not prove that no shared matrix aligns well.
- **Declared readings:**
  - **BP ReLU backbones:** the useful-shared-matrix reading was not met at conv2 or conv3 (derivative-weighted oracle ≤ 0.36).
    - The example-dependence reading needed the shared oracle below 0.4 and the class-conditional oracle at 0.7 or more.
    - conv3 met the first condition on all three backbones, but the conditional oracle reached only 0.52–0.68, so no reading applies.
  - **EBD backbones and the leaky backbone:** the useful-shared-matrix reading was met (≥ 0.94 at conv2 and conv3). OCF was more than 0.3 below, so the estimator-limitation reading applies on all four.
  - **Training dynamics:** the both-align reading did not apply anywhere.
- **What it means:**
  - **On BP ReLU features, the fitted shared-credit oracles gave poor held-out weight-update alignment in the convolutions,** so OCF's estimate is not the main limit there.
    - The best task-weighted shared oracle gave little conv3 alignment (+0.06 to +0.19).
    - Conditioning on the predicted class lifts conv3 alignment to 0.52–0.68 but explains little more per-example credit (0.15 either way).
    - Task-relevant aggregation, not total Jacobian variance, drives update alignment.
  - **On EBD and leaky features the fitted shared oracles give near-perfect aggregate update direction, but OCF's covariance points elsewhere.**
    - "Near-perfect" refers to the summed update over 1,000 held-out images.
    - The same oracles leave 24–47% of the derivative-weighted per-example credit unexplained (credit explained 0.53–0.76).
    - Adam operates on minibatches, so minibatch fidelity during training can be much lower than this aggregate figure.
  - **Alignment at the anchor does not predict training outcomes.** OCF's estimator was similarly poor on EBD features (conv alignment +0.21 to +0.41) and on the leaky backbone (+0.26 / +0.49). Yet all-layer OCF beat tuned BP on EBD backbones (+2.39) and fell below head-only on the leaky backbone (−0.39), with its convolution updates helping on EBD (+5.47) and hurting on leaky (−1.35).
  - **One visible difference is how much convolution adaptation each task could use:** BP gained +3.76 from the convolutions on EBD features and +0.18 on the leaky backbone. Whatever makes OCF's EBD updates useful is not their alignment at the anchor.
- **Limits:**
  - one anchor per backbone (target seed 49) and alignment at the start of adaptation only;
  - three independent backbones per source rule and one leaky backbone;
  - one architecture with frozen zero biases and a squared-error readout.

**Experiment 3: controlled test of convolutional feedback (18 September)**

- **Question:** does more accurate convolutional feedback change learning, with the downstream rule held fixed?
- **Design** (both arms train fc3 with BP and the readout with its exact gradient, so only conv1–conv3 differ):
  - **Control:** OCF's covariance feedback for the convolutions.
  - **Intervention:** the mean Jacobian, refreshed every epoch (an oracle using downstream derivatives).
  - **Cells:** target seed 43 with the regime check's subsets and validation split, on EBD s1–s3 and the leaky backbone. The starting points matched the earlier checks by hash.
  - **Recipes:** `3e-5` and `1e-4`, no weight decay on any parameter, 40 epochs, evaluation every 2 epochs; each rule keeps the rate with the better mean stopping-half accuracy.
  - **Diagnostics:** every 25 steps, the cosine between the rule's minibatch update and BP's minibatch gradient at the same weights, the cosine between the Adam step and −BP, and the step size; training loss per epoch and training-subset loss and accuracy at every evaluation; summed-update alignment at epochs 0, 1, 2, 5, 10, 20, 30 and 40, each at an epoch's end, just before the next refresh.
  - **Runs:** [`runs/ocf_conv_feedback_check_ebd_20260917`](../runs/ocf_conv_feedback_check_ebd_20260917) and [`runs/ocf_conv_feedback_check_leaky_20260917`](../runs/ocf_conv_feedback_check_leaky_20260917); summary by [`scripts/summarize_conv_feedback_check.py`](../scripts/summarize_conv_feedback_check.py).

| Backbones | Arm (selected rate) | conv2/conv3 minibatch alignment | Step-descent cosine | Train accuracy at stop | Train MSE at epoch 40 | Stopping half | Scoring half |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| EBD s1–s3 | OCF (`1e-4`) | +0.13 / +0.19 | +0.05 / +0.10 | 97.4 | 0.0170 | 53.06 | 51.95 |
| EBD s1–s3 | Mean Jacobian (`1e-4`) | +0.54 / +0.75 | +0.20 / +0.30 | 99.6 | 0.0088 | 50.75 | 48.83 |
| Leaky s1 | OCF (`3e-5`) | +0.22 / +0.26 | +0.06 / +0.10 | 95.8 | 0.0183 | 64.36 | 62.02 |
| Leaky s1 | Mean Jacobian (`3e-5`) | +0.73 / +0.92 | +0.23 / +0.36 | 98.9 | 0.0089 | 64.32 | 61.48 |

- **Reading, by the table fixed before the runs: the oracle improves training loss and worsens validation accuracy.** Feedback fidelity improves optimization, while OCF's different trajectory may benefit generalization. The next controls are regularized BP comparisons.
  - **EBD backbones:** mean Jacobian minus OCF was −3.13 points on the scoring half (−3.40, −2.66, −3.32; 0/3 cells positive) and −2.31 on the stopping half, with training MSE lower for the oracle in 3/3 cells at the horizon.
  - **Leaky backbone:** the same direction, much smaller: −0.54 on the scoring half and −0.04 on the stopping half, with training MSE 0.0089 against 0.0183.
- **The oracle kept its alignment, so the tracking reading does not apply.** Summed-update alignment at conv3 stayed between +0.82 and +0.97 on EBD backbones across all 40 epochs, dropping only mildly within an epoch before each refresh; minibatch alignment stayed near +0.75.
- **Displacement was not matched and is only partly measured.** conv2's endpoint distance from the pretrained weights at the stopped epoch was 0.37 for OCF and 0.44 for the oracle on EBD backbones, and 0.23 against 0.29 on the leaky backbone — a real difference, not a match. Endpoint distance is also not path length: the step sizes recorded every 25 steps sample the path rather than measure it. Displacement therefore remains a live explanation, to be tested by matching it.
- **What this does and does not establish:**
  - **Established:** replacing OCF's convolutional feedback with a refreshed mean Jacobian, under the recipes tested, lowered training loss and lowered validation accuracy.
  - **A prioritization decision, not a scientific conclusion:** improving the feedback estimator is not the first thing to pursue here. Better feedback combined with suitable regularization remains possible and untested.
  - **Open:** what about OCF's trajectory generalizes better. Matching outcomes cannot identify the mechanism; that needs BP controls with layer-wise learning rates, a penalty toward the pretrained weights, and measured displacement.
- **Post hoc observation on the saved curves** (already-inspected data, so hypothesis-generating only): comparing OCF's selected checkpoint with the oracle checkpoint nearest it in training loss still leaves OCF ahead by +3.92, +4.00 and +4.22 points on the three EBD backbones, so "the oracle simply trained further" is an incomplete explanation.
- **Limits:** one target cell per backbone, two rates, one architecture; the oracle uses downstream derivatives and is a diagnostic, not a local rule.

**Implications for the next checks**

1. **Causal fc3 interventions on the ReLU backbones:** change fc3's activation, recalibrate its thresholds or biases, or reinitialize it, then compare with fc3 fine-tuning. These test whether the 5-point loss at the ReLU explains part of the adaptation gain.
2. ~~Controlled test of convolutional feedback~~ — done as experiment 3: accurate convolutional feedback optimizes better and generalizes worse.
3. **BP controls on EBD backbones** with layer-wise learning rates, regularization toward the pretrained weights and matched displacement. Experiment 3 makes these the priority: they test what about OCF's trajectory generalizes better, which similar accuracies alone cannot identify.
4. **A standard backbone** (conventional initialization, trainable biases, cross-entropy) for whichever effect survives.
