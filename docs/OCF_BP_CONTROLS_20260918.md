**BP control screen on EBD backbones — 18 September 2026**

Can conventional BP recover OCF's accuracy by changing convolutional learning rates and regularizing toward the pretrained weights? The comparison holds the downstream rule fixed: in every arm fc3 trains with BP at `1e-4` and the readout with its exact gradient, exactly as in the [convolutional-feedback check](OCF_COMPATIBILITY_DIAGNOSTICS_20260917.md), so only the convolutional recipe differs.

- **Cells:** the three EBD backbones at target seed 43, with the regime check's subsets and validation split; anchors matched the earlier checks by hash.
- **Shared settings:** no weight decay on any parameter, 40-epoch horizon, evaluation every 2 epochs, stopping at the best stopping-half epoch, the same minibatch diagnostics and training-curve recording.
- **Reference arm:** `ocf_conv_bp_fc3_1e-4` from [`runs/ocf_conv_feedback_check_ebd_20260917`](../runs/ocf_conv_feedback_check_ebd_20260917) on the same cells.
- **Everything here is exploratory**, on the training partition; the assessment partition is untouched.

**Stage A: convolutional learning rate**

Runs: [`runs/bp_conv_rate_screen_20260918`](../runs/bp_conv_rate_screen_20260918) (`1e-5` to `3e-4`), then two documented extensions after the selected rate landed at the grid edge: [`runs/bp_conv_rate_extension_20260918`](../runs/bp_conv_rate_extension_20260918) (`1e-3`) and [`runs/bp_conv_rate_extension2_20260918`](../runs/bp_conv_rate_extension2_20260918) (`3e-3`, declared as the final extension). The extensions were decided after seeing stage A's results, so the screen is adaptive as well as exploratory.

| conv rate | Stopped epoch | Stopping half | Scoring half | Training MSE at stop | conv2 distance at stop |
| --- | ---: | ---: | ---: | ---: | ---: |
| `3e-3` | 11 | 46.93 | 45.69 | 0.0390 | 2.24 |
| **`1e-3` (selected)** | 30 | **52.57** | 50.29 | 0.0048 | 2.80 |
| `3e-4` | 7 | 51.37 | 49.75 | 0.0376 | 0.46 |
| `1e-4` | 7 | 50.03 | 48.28 | 0.0391 | 0.19 |
| `3e-5` | 12 | 49.33 | 46.97 | 0.0305 | 0.10 |
| `1e-5` | 13 | 48.54 | 46.91 | 0.0336 | 0.05 |
| OCF convolutions | 31 | 53.06 | 51.95 | 0.0233 | 0.37 |

- **Rate tuning closes most of the gap.** OCF's advantage over BP falls from +3.03 to +0.49 on the stopping half, and from +3.67 to +1.67 on the scoring half, when BP's convolutional rate moves from `1e-4` to `1e-3`.
- **The selected rate is interior**, since `3e-3` is far worse, so the rate search stopped there.
- **The selected BP checkpoint exhibits much larger displacement.** At `1e-3` conv2 ends 2.80 times its pretrained norm away, against 0.37 for OCF, and BP's training error is about 5 times lower. This does not establish that the larger movement is necessary.
- **How adaptation is distributed across layers therefore mattered** to the earlier BP comparisons: at a matched conv rate of `1e-4` the gap looks three times larger than at BP's own best rate.

**Stage B: penalty toward the pretrained convolutions**

At the selected rate, each convolutional layer gets a normalized anchor penalty, (λ/2)·Σ‖W−W⁰‖²/‖W⁰‖², applied to conv1–conv3 only, following [L2-SP](https://arxiv.org/abs/1802.01483).

- **Strength calibration** ([`runs/bp_anchor_penalty_smoke_20260918`](../runs/bp_anchor_penalty_smoke_20260918)): one cell, 10 epochs, λ from `1e-4` to `1`, with the restraint ratio defined as conv2's distance at epoch 10 divided by the unpenalized run's. Only training-side quantities were inspected.

| λ | conv2 restraint ratio | conv1/conv2/conv3 distance at epoch 10 | Training MSE at epoch 10 |
| --- | ---: | --- | ---: |
| 0 | 1.000 | 0.42 / 1.85 / 1.38 | 0.0224 |
| `1e-4` | 0.969 | 0.42 / 1.80 / 1.34 | 0.0223 |
| **`1e-3` (mild)** | 0.824 | 0.42 / 1.53 / 1.18 | 0.0245 |
| **`1e-2` (substantial)** | 0.418 | 0.34 / 0.77 / 0.71 | 0.0309 |
| `1e-1` | 0.136 | 0.13 / 0.25 / 0.24 | 0.0484 |
| `1` | 0.054 | 0.04 / 0.10 / 0.08 | 0.0610 |

  The bands fixed in advance were [0.50, 0.85] closest to 0.70 for "mild" and at most 0.45 closest to 0.30 for "substantial"; both were populated, so no grid extension was needed, and the two strengths were locked before any validation comparison.

- **Screen** ([`runs/bp_anchor_penalty_screen_20260918`](../runs/bp_anchor_penalty_screen_20260918)): both strengths on all three cells, with the unpenalized `1e-3` runs as control.

| Arm | Stopped epoch | Stopping half | Scoring half | Task MSE | Penalty | Total | conv1/conv2/conv3 distance |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| BP conv `1e-3`, no penalty | 30 | 52.57 | 50.29 | 0.0048 | — | 0.0048 | 0.52 / 2.80 / 2.08 |
| BP conv `1e-3` + λ `1e-3` | 27 | 52.16 | 50.89 | 0.0069 | 0.0019 | 0.0088 | 0.51 / 1.42 / 1.26 |
| BP conv `1e-3` + λ `1e-2` | 19 | 51.55 | 49.73 | 0.0157 | 0.0050 | 0.0207 | 0.35 / 0.67 / 0.65 |
| OCF convolutions | 31 | 53.06 | 51.95 | 0.0233 | — | 0.0233 | 0.15 / 0.37 / 0.27 |

- **The penalty does not close the remaining gap.** On the stopping half, the selection metric, OCF's advantage is +0.49 without a penalty, +0.90 with the mild strength and +1.51 with the substantial one, so neither strength closed any of it.
- **On the scoring half the mild strength narrows it** from +1.67 to +1.06, while the substantial strength widens it to +2.22. Per-cell values are +0.04, +2.52 and +0.62 for the mild strength.
- **Restraint costs training fit as expected:** task MSE rises from 0.0048 to 0.0069 and 0.0157 as λ increases, and stopping epochs come earlier.
- **At the selected rate, restrained BP fits the training set better than OCF** (task MSE 0.0069 for the mild penalty against OCF's 0.0233) while scoring lower, so the optimization–generalization separation survives this control. This statement does not hold for every BP recipe at its selected checkpoint.

**Declared follow-up: does the penalty interact with the rate? Not usefully**

Because the better anchored arm closed none of the stopping-half gap, the pre-declared check ran the substantial strength at the neighbouring rates ([`runs/bp_anchor_rate_interaction_20260918`](../runs/bp_anchor_rate_interaction_20260918)).

| BP recipe | Stopping half | Scoring half | Task MSE | conv2 distance | OCF − arm, stopping / scoring |
| --- | ---: | ---: | ---: | ---: | --- |
| conv `3e-4`, no penalty | 51.37 | 49.75 | 0.0376 | 0.46 | +1.69 / +2.20 |
| conv `3e-4` + λ `1e-2` | 51.07 | 49.91 | 0.0410 | 0.35 | +1.99 / +2.04 |
| **conv `1e-3`, no penalty** | **52.57** | 50.29 | 0.0048 | 2.80 | **+0.49** / +1.67 |
| conv `1e-3` + λ `1e-3` | 52.16 | **50.89** | 0.0069 | 1.42 | +0.90 / **+1.06** |
| conv `1e-3` + λ `1e-2` | 51.55 | 49.73 | 0.0157 | 0.67 | +1.51 / +2.22 |
| conv `3e-3`, no penalty | 46.93 | 45.69 | 0.0390 | 2.24 | +6.13 / +6.26 |
| conv `3e-3` + λ `1e-2` | 47.51 | 45.47 | 0.0342 | 0.73 | +5.55 / +6.48 |

- **The penalty's effect is small and rate-dependent:** mildly harmful at `3e-4` on the stopping half, mildly helpful at `3e-3`, and never enough to change the ranking.
- **No rate–penalty combination beat plain BP at `1e-3`.** Within the settings tried, regularizing toward the pretrained convolutions does not reproduce OCF's advantage. The mild strength at the neighbouring rates remains untested.

**Confirmation on fresh cells: OCF keeps a small, consistent advantage**

Both recipes were selected on the seed-43 cells, so they were rerun on nine fresh cells (the three EBD backbones at target seeds 50–52) in [`runs/ocf_vs_bp_confirmation_20260918`](../runs/ocf_vs_bp_confirmation_20260918), with the contrast fixed in advance: OCF minus BP on the scoring half, paired by cell, with a 95% interval.

| Arm | Stopped epoch | Stopping half | Scoring half | Task MSE at stop | conv2 distance |
| --- | ---: | ---: | ---: | ---: | ---: |
| OCF convolutions + BP fc3 (`1e-4`) | 34 | 53.42 | **51.89** | 0.0209 | 0.39 |
| BP, convolutions `1e-3` | 23 | 52.58 | 50.75 | **0.0126** | 2.40 |

- **Scoring half: +1.14 points, positive in 9 of 9 cells**, with source means +1.39, +1.07 and +0.95 for s1, s2 and s3. The originally reported nine-cell t interval was [+0.71, +1.57]. It treated the crossed source/target cells as independent.
- **Analysis amendment after review:** averaging across the three fixed sources within each target seed gives +0.8533, +1.0133 and +1.5533 points. A t interval across these three target-seed blocks is **[+0.23, +2.05]** (df = 2). This is a post-hoc correction to the uncertainty calculation, conditional on fixed sources and evaluation examples; three blocks remain limited evidence for estimating uncertainty.
- **Stopping half: +0.84**, positive in 8 of 9. Its originally reported [+0.30, +1.37] interval also treated the nine cells as independent and is not a block-aware interval.
- **The optimization–generalization separation repeats:** BP reaches lower training error and lower validation accuracy, with conv2 moving about six times further.
- **Scope:** new target seeds test repeatability conditional on these three source seeds and the reused validation examples. New pretraining seeds would be stronger evidence about EBD representations, and neither replaces the untouched assessment partition.

**Where the screen leaves the question**

- **Most of the earlier gap was a learning-rate effect.** With BP's convolutional rate tuned, OCF's advantage falls from about +3 points to about +1.
- **The tested anchoring settings did not reproduce the rest on the selection metric.** Both strengths were tested at `1e-3`; only the substantial strength was tested at `3e-4` and `3e-3`. Mild anchoring at `1e-3` improved scoring accuracy without improving stopping accuracy.
- **A small advantage survives on fresh target seeds**, alongside less convolutional displacement and a worse training fit than selected BP. The [feedback check](OCF_COMPATIBILITY_DIAGNOSTICS_20260917.md) found that its more aligned replacement did not improve accuracy under the tested recipes; feedback accuracy interacting with regularization remains open. A shared-rate screen and these penalties do not rule out layer-specific or time-varying update magnitudes.

**Limits**

- The discovery screen used one target cell per backbone and three source seeds; confirmation used three fresh target seeds per backbone. The screen is exploratory and partly adaptive.
- This is an anchoring control, not a displacement-matched experiment: the restraint targets are fractions of unregularized BP's conv2 distance at epoch 10, measured at one layer and one epoch, and endpoint distance is not path length. No causal claim about displacement follows.
- A negative result here rules out these penalties at the rates tried, not regularized BP in general.
