**Exploratory BP-to-EBD adaptation probes — 12 September 2026**

These probes were run outside the declared protocol system to decide what to replicate. Each uses one seed, short horizons, and held-out slices carved from the **training** partitions rather than the development split. **They generate hypotheses for the [OCF replication protocol](OCF_REPLICATION_PROTOCOL.md); they are not project results.** Scripts, logs and hashes are in `runs/exploratory_transfer_probes_20260912/`.

**Setup**

- BP backbone: CIFAR-100, 10 epochs, batch 16, constant learning rate `1e-4`, float32 forward/backward, frozen zero biases, mean MSE. Accuracy 34.3% on 2,000 held-out training images.
- Target: CIFAR-10, 100 training images per class. A new readout was warmed for 30 epochs on frozen features (Adam `1e-3`), then all arms ran 10 adaptation epochs, batch 16, Adam with coupled weight decay `1e-5`, float64. Scores use 2,000 held-out CIFAR-10 training images (binomial standard error about 1.1 points).
- Head warmup reached 42.0% on BP features and 37.7% on the same architecture's random initialization.

**Adaptation after 10 epochs**

Best values are over evaluated epochs only (epochs 0/2/5/10 for the first two probes, every epoch for the last two).

| Hidden-layer rule | History / statistic | Learning rate | Final | Best (epoch) |
| --- | --- | ---: | ---: | ---: |
| Head only (continued) | – | `1e-4` | 41.5 | 42.0 (0) |
| BP fine-tune | – | `1e-5` / `3e-5` / `1e-4` | 43.1 / 42.2 / 44.8 | – / 43.2 (1) / 44.8 (10) |
| EBD local | native random, memory .99999 | `1e-4` | 19.6 | – |
| EBD local | calibrated uncentered, memory .99999 | `1e-5` / `1e-4` | 26.0 / 20.3 | 44.4 (2) / – |
| EBD local | calibrated centered, memory .99999 | `1e-5` / `1e-4` | 22.8 / 10.0 | 44.8 (2) / – |
| EBD local, sign flipped (diagnostic) | calibrated uncentered, memory .99999 | `1e-5` | 27.1 | 44.2 (2) |
| Exact own-surrogate restoration (hybrid) | calibrated uncentered, memory .99999 | `1e-5` / `1e-4` | 14.9 / 10.0 | – |
| Exact restoration (hybrid) | native random, memory .99999 | `1e-5` | 10.0 | 32.6 (2) |
| EBD local | calibrated, memory .99 | `1e-5` | 25.7 | 43.5 (1) |
| Exact restoration (hybrid) | calibrated, memory .99 | `1e-5` / `1e-4` | 36.3 / 18.9 | 43.3 (1) / – |
| EBD local, hidden regularizers off | calibrated, memory .99999 / .99 | `1e-5` | 20.0 / 22.9 | – |
| Exact restoration, hidden regularizers off | calibrated, memory .99 | `1e-5` | 38.9 | 42.0 (0) |
| **Output-covariance feedback (OCF)** | **centered Cov(ŷ, h), tracked .99** | `1e-5` / `3e-5` / `1e-4` | **43.2** / 42.4 / 42.6 | 43.3 (5) / 43.7 (6) / 43.7 (2) |
| OCF | centered, frozen at anchor | `1e-5` / `1e-4` | 43.1 / 21.0 | 43.5 (6) / 42.7 (2) |
| OCF | uncentered, tracked .99 | `1e-4` | 33.5 | – |

**Alignment with the task gradient at the BP anchor**

Cosines of summed gradients over four training batches of 64, per hidden block. "Exact" differentiates the own EBD surrogate through both activity and error; "omitted" is exact minus local.

| Signal | conv1 | conv2 | conv3 | fc3 |
| --- | ---: | ---: | ---: | ---: |
| EBD local, native random history | 0.058 | −0.002 | 0.126 | −0.006 |
| EBD local, calibrated uncentered | −0.216 | −0.270 | 0.364 | −0.113 |
| EBD exact, calibrated uncentered | 0.621 | 0.506 | 0.556 | 0.155 |
| Omitted/local norm ratio, calibrated uncentered | 9.44 | 11.61 | 6.76 | 6.66 |
| EBD local, calibrated centered | −0.145 | −0.101 | 0.203 | −0.290 |
| OCF, centered | 0.245 | 0.265 | 0.249 | 0.329 |
| OCF, uncentered | 0.234 | 0.360 | −0.003 | 0.274 |

**Other measurements**

- Native upstream-style EBD from scratch on CIFAR-10 (float64, native readout scaling and regularizers) reached 23.7/32.6/33.3% after 250/1,000/2,000 updates; BP reached 40.1/47.7/52.4%. The implementation learns; the 100-update CIFAR-100 source screens were too short to judge learning.
- At the untrained CIFAR-100 source initialization, one local step with calibrated uncentered histories lowered 100% of active conv2/conv3 preactivations (79% conv1, 99.9% fc3); random histories lowered 48–50%; centered calibration 66–82%. Adam's first-step sign direction gave the same pattern.
- In the existing zero/calibrated source screens, coupled weight decay reached 1.4–3× the logged EBD gradient in conv2/conv3 and up to 50× (zero) or several hundred times (calibrated) in fc3, with 7–36% hidden weight-norm shrinkage.
- Contracting the error with the correlation before masking gives identical conv1 broadcast signals (relative difference 3.6e-16); at 100 classes it reduced that operation from 8.82 ms and 1,634 MiB extra allocation to 1.98 ms and 50 MiB.
- Upstream loss classes at batch 16, float64, 100 classes: BP 19.8 ms per step with 95 MiB extra peak; EBD 132 ms with 3,119 MiB (terminal output, not logged).

**Working interpretation, to be tested**

1. *Long memory.* With decay .99999 the history stays at its initial value during adaptation, so the per-layer objective behaves like a linear function of the current correlation and updates overshoot. Tracking memory removed the divergence.
2. *Truncation.* At the BP anchor the local EBD term opposes the task gradient in three blocks, while the exact own-surrogate gradient is aligned and dominated by the omitted term.
3. *Surrogate.* Even exact restoration with tracking memory ends below head-only, with MSE drifting toward the all-zero score: driving the error/activity correlation to zero rewards suppressed activity.
4. *Label term.* Native EBD's centered correlation is Cov(ŷ, h) − Cov(y, h). For a linear readout W with least-squares solution W*, the last hidden block's matrix is (W − W*)Σ_h. OCF keeps only Cov(ŷ, h), which Stein's lemma relates to (average Jacobian) × Σ_h, giving a positive semidefinite preconditioning of the backpropagated signal under a linear-Gaussian approximation.

**Limits**

One seed; differences of 1–2 points are near the noise level; float32 backbone; training-slice evaluation; 10 adaptation epochs; learning rates not tuned symmetrically across all rules; OCF requires broadcasting the output as well as the error.

**Follow-up completed:** the declared [stage-1 replication](OCF_REPLICATION_STAGE1_RESULTS.md) supported the primary OCF contrast (+1.46 ± 0.72 points over head-only, 9/9 cells) and the native-EBD failure; its alignment criterion failed in conv3. A focused literature search (DFA, direct Kolen–Pollack, feedback-weight matching, weight mirrors, noise-correlation methods) found no direct feedback built from natural output/activity covariance, but a systematic novelty review remains necessary before any claim.
