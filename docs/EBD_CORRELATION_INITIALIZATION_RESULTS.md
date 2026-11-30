**Empirical correlation initialization — 12 September 2026**

Training-only correlation calibration is implemented, independently verified and tested on CIFAR-100. **It did not repair early source learning under the fixed configuration.** Neither calibrated nor zero-history all-hidden EBD beat the matched head-only control. A subsequent exploratory probe found severe activation suppression in conv2, including entirely zero downstream signals for 107 of 500 development examples in the calibrated arm.

The [fixed protocol](EBD_CORRELATION_INITIALIZATION_PROTOCOL.md) crossed random, zero and empirical correlations with hidden weights updated/frozen. Six GPU trajectories used the same seed-301 weights, optimizer initialization, covariance histories, seed-302 batch order, float64 arithmetic, readout covariance coefficient `2e-9`, learning rate `1e-4` and correlation/covariance decay `0.99999`. Each ran 100 live updates of batch 16, or 0.04 training epochs. They form **one independent source seed block**, not six independent replications.

**Classification and task loss**

All results below use the same fixed 500-example development probe, with five examples per class.

| Initialization / hidden policy | MSE | Accuracy | Correct / 500 | Macro OvR AUC |
| --- | ---: | ---: | ---: | ---: |
| Shared initial network | 0.01013379 | 1.0% | 5 | 0.49638 |
| Random / updated | 0.01076140 | 1.0% | 5 | 0.55183 |
| Zero / updated | 0.00999621 | 1.4% | 7 | 0.51996 |
| Empirical / updated | 0.00999991 | 0.2% | 1 | 0.50519 |
| Random / head-only | 0.00992005 | 1.8% | 9 | 0.57332 |
| Zero / head-only | 0.00992005 | 1.8% | 9 | 0.57332 |
| Empirical / head-only | 0.00992005 | 1.8% | 9 | 0.57332 |

Zero and empirical initialization reduced MSE relative to the failing random-history all-hidden arm, but exceeded their head-only comparator by `7.61672e-5` and `7.98651e-5`. Empirical initialization improved MSE relative to random histories while reducing the correct count from five to one. These small counts do not establish a seed-general accuracy difference or practical equivalence.

On the fixed training probe, zero/all-hidden produced MSE `0.00999647` and 1.0% accuracy; empirical/all-hidden produced `0.00999992` and 0.6%. The head-only controls produced `0.00992244` and 0.6%. These checkpoints are not useful pretrained models for the main transfer matrix.

For one-hot targets, the zero-output predictor has mean MSE `0.01`. Empirical/all-hidden output energy was only `4.16922e-10`, and mean correct-class output was `4.46596e-6`. Zero/all-hidden output energy was `5.34705e-8`. Their low MSE largely reflects small outputs, rather than useful classification. Macro metrics, prediction counts and the exact MSE decomposition are retained in the [paired report](../runs/ebd_correlation_initialization_summary/summary.json).

**What was calibrated**

At unchanged initial weights, the initializer averaged the outer product of raw output residual and each layer's cached activity over 1,000 training examples. Activities follow the native pre-pooling convention. This is an uncentered empirical mean, with no head fitting, random gain, covariance calibration or optimizer step. It used 63 batches, including the final eight examples with correct sample weighting.

Each calibrated arm consumed 1,000 additional labeled training-example forwards. Its calibration set overlapped 42 subsequent live-training examples and 14 training-probe examples, with no development/assessment/test examples. Thus this comparison changes initialization using additional training information; it is not an equal-total-compute or equal-total-data benchmark.

Calibration preserved weights, gradients, trainability, model mode, RNG, optimizer and training counters. Correlation tensors and their initial copies have independent ownership. Dense covariance remained `covariance_initial * I`. Resume restores the saved statistics and validates their provenance without rerunning calibration.

The calibrated initial norms for conv1/conv2/conv3/fc3 were `13.6325`, `1.94084`, `0.214375` and `0.0911787`. Their retained-initial coefficient after training was `0.9990005`. The accumulated-data/retained-initial ratios were `5.824e-4`, `4.582e-5`, `4.176e-5` and `4.214e-5`. Here the retained initial contribution is **empirical**, not random. Calibration corrects the provenance of the initial tensor, but this long-memory setting still retains it strongly as the network moves.

**Exploratory activation follow-up**

After observing the six-arm outcomes, a separate read-only probe measured hidden activity on the same development examples. It was not part of the pre-execution primary analysis. Every recomputed prediction matched its saved score exactly; no optimizer or history state was committed.

| Anchor | Conv2 activity RMS | Conv2 entries equal to zero | Fc3 activity RMS |
| --- | ---: | ---: | ---: |
| Shared initialization / head-only | 0.146126 | 50.7321% | 0.0234744 |
| Random / updated, step 100 | 0.483301 | 50.4343% | 0.159584 |
| Zero / updated, step 100 | 0.00264102 | 98.3343% | 0.000278601 |
| Empirical / updated, step 100 | 0.000438434 | 99.9833% | 0.0000429168 |

In the empirical arm, **107/500 examples had entirely zero conv2 activity**; the counts of entirely zero conv3, fc3 and output vectors were also 107. Biases are fixed at zero, so a zero activity vector has no later bias term to revive it. No examples had an entirely zero conv2 vector at initialization, in the random all-hidden arm or in the head-only control.

This identifies an observed internal suppression pattern beyond output-score shrinkage. It does not establish which combination of decorrelation, covariance regularization, Adam displacement and stale calibrated statistics causes it. It also does not show that these states are irreversible, or that omitted downstream gradients would fix them. A time-resolved and controlled intervention is needed for those claims. See the [activity measurements and archived probe](../runs/ebd_correlation_initialization_activity/summary.json).

**Verification and provenance**

- **60 GPU tests passed; 48 CPU tests passed with 12 CUDA skips.** New tests cover per-sample outer-product agreement, unequal final batches, ownership, unchanged covariance, held-out rejection, corrupt provenance and exact resume across a schedule boundary without recalibration.
- All six source audits passed: 29 archived source/test files per run, 13 artifact hashes per uncalibrated run and 14 per calibrated run, 24 stored evaluations recomputed, and 12 exact saved-state next-update checks with parent preservation.
- The paired audit verified shared initial model/optimizer/RNG/covariance state, all training batches and probes. All three head-only arms have exactly matching final parameters, optimizer states, covariances and predictions. Random-history hidden/head reruns exactly match the corresponding previous terminal learning states.
- The [independent real-data audit](../runs/ebd_correlation_initialization_precision/audit.json) reconstructed all 63 saved input batches and recomputed correlations using separately contracted batch means with batch size seven. Maximum relative norm discrepancy across five layers was **4.8724e-16**; maximum absolute discrepancy was **4.8572e-17**. This validates the empirical calculation at the saved initial network, not an optimal initialization policy.
- Live-training/anchor diagnostics took 19.67–20.40 seconds per trajectory. Initial setup took about 1.06–1.09 seconds without calibration and 2.40–2.41 seconds with calibration; calibration itself, including input hashes, took about 1.19 seconds. Live-step peak allocation was approximately 2,052 MiB for head-only and 2,083 MiB for all-hidden on RTX 5070. These instrumented controls still compute all local proposals and histories; they are not optimized memory benchmarks.

The six arms contain 600 live updates plus 24 discarded replay-branch updates. The independent numerical and activation audits have separate costs. Assessment and official-test flags remain false. Source snapshot schema is now 2 to carry calibration provenance; older checkpoints retain their original archived source and are not silently migrated.

**Artifacts and next step**

- [Paired metrics, movement, calibration overlap and audits](../runs/ebd_correlation_initialization_summary/summary.json)
- [Report generator](../scripts/report_ebd_correlation_initialization.py)
- Manifests: [random/hidden](../runs/ebd_source_cifar100_init_random_hidden_s301/manifest.json), [random/head](../runs/ebd_source_cifar100_init_random_head_s301/manifest.json), [zero/hidden](../runs/ebd_source_cifar100_init_zero_hidden_s301/manifest.json), [zero/head](../runs/ebd_source_cifar100_init_zero_head_s301/manifest.json), [empirical/hidden](../runs/ebd_source_cifar100_init_calibrated_hidden_s301/manifest.json), [empirical/head](../runs/ebd_source_cifar100_init_calibrated_head_s301/manifest.json)

Do not promote empirical initialization to a validated source recipe. Next locate the onset of conv2 suppression using early checkpoints and separate actual hidden-step scale from head learning, with native/zero controls retained. Any reduced hidden learning rate must keep the head schedule and initialization fixed; it is a magnitude control, not restoration of missing direction. Declare a longer source-quality horizon before judging persistent learning failure, and replicate any useful candidate before the main matrix.

The reusable correlation initializer completes one part of M3. Target-backbone copying, paired replacement heads, optimizer resets, head warmup, separately controlled covariance initialization and same-task switching still remain. These are source-from-random experiments; **no BP-to-EBD transfer experiment has run**.
