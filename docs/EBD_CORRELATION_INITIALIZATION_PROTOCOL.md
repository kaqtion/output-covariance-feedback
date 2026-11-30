**Correlation initialization screen — fixed before execution, 12 September 2026**

The [hidden/history screen](EBD_HIDDEN_HISTORY_RESULTS.md) found that shorter memory reduced early source MSE but did not outperform head-only. Native random initialization still dominated several hidden histories. The next intervention changes **initial error/activity correlations**, holding head initialization, covariance histories, decay and learning rates fixed. It does not test pretrained-feature transfer or restoration of downstream gradients.

Run six source trajectories, crossing `native_random`, `zero` and `calibrated` correlation initialization with hidden weights updated/frozen. Use the seed-301 model, seed-302 batch order, protected CIFAR-100 split, 100 live updates of batch 16, float64, no augmentation, the ratio-preserving readout covariance coefficient `2e-9`, and the same 500-example training/development probes. Correlation and covariance decay both remain `0.99999`; learning rate remains `1e-4`. Preserve all hidden regularizers and frozen biases. Configurations are `configs/source/cifar100_init_{random,zero,calibrated}_{hidden,head}.json`.

**Calibration definition and isolation**

Select 10 training examples per class using the protected loader's fixed-probe sampler and seed 306: 1,000 distinct examples from the 40,000-example training partition. Preserve returned class-stratified order. At unchanged initial parameters, compute

```text
e_i = logits(x_i) - one_hot(y_i)
R_k,0 = (1 / 1000) sum_i e_i outer h_k(x_i)
```

`h_k` is the native cached activity after ReLU and before pooling for hidden layers, and raw output for the readout. These are **uncentered cross-moments**; do not subtract means, rescale by random initialization gain, fit a head or take an EMA pass. Accumulate float64 sums in batches of 16 and divide by the total sample count, including the final batch of eight. Calibration uses unaugmented source CPU preprocessing before GPU transfer. Forward activations follow the selected parameter precision; this screen uses float64 throughout.

Install each empirical tensor as both its current correlation and an independently owned initial-correlation tensor. Keep convolution covariance absent and dense covariance equal to the original `covariance_initial * I`. Retention starts at one, history commits at zero, optimizer moments empty, training counter zero and the next training batch unchanged. Calibration must preserve parameters, existing gradients, model mode, trainability and RNG. Native-random and zero arms consume no calibration data.

Calibration adds 1,000 labeled training-example forwards and 63 batches per calibrated arm. These examples may overlap later training batches or training probes; record overlap explicitly and do not call them held-out. This is an initialization comparison with extra training information, not an equal-total-data or equal-compute comparison. Record calibration runtime and setup peak allocation separately from live training. Replay and independent audits are diagnostic costs, not live adaptation steps.

**Controls and measurement**

All arms must share initial weights, optimizer state, RNG, covariance initialization, training batches and evaluation probes. Their correlation tensors intentionally differ. In frozen-head arms all histories still advance, but hidden gradients are suppressed with `None`. All three head-only arms should have exactly identical terminal weights, optimizer states, covariances and predictions. Preserve the previous native all-hidden and head-only terminal states as exact continuity checks; config/source/schema metadata differ.

Save initialization and step-100 anchors, each with complete next-update replay and independent parent preservation. Report conventional MSE, accuracy/counts, macro precision/recall/F1/OvR AUC, prediction diversity, output-energy MSE decomposition, layer displacement and initialization/data correlation contributions. The latter refers to an **empirical initial tensor** in the calibrated arm, not a random contribution. Do not infer DFA equivalence or task-credit quality from norm ratios.

Primary descriptive comparisons are zero/calibrated all-hidden versus native all-hidden and their matched head-only control on final development MSE and accuracy. Report initialization and zero-output MSE `0.01` references. A loss reduction dominated by output suppression is insufficient evidence of useful classification. Retention of head-only performance and improvement beyond head-only remain separate outcomes. Keep seed-level interpretation: six trajectories are one independent source seed, not six replications.

Before interpretation, require source/artifact/data audits and exact replay; independently check tiny-network moments using per-sample outer products; reconstruct calibrated correlations on the real network with a separate accumulation route and altered batch size, reporting numerical discrepancy. Resume must validate saved provenance and initial tensors without silently recalibrating. Assessment, development and official-test samples cannot enter calibration; assessment/test evaluation flags remain false.

**Next decision**

If a variant shows plausible task learning and improvement over head-only, specify a longer source-quality screen and replicate before the main transfer matrix. If initialization alone does not help, retain the negative result and distinguish insufficient training horizon from poor state/step scaling before multiplying hypotheses or hyperparameters. Do not claim that omitted downstream derivatives caused any observed deficit. Target-head replacement, optimizer reset, same-task switching and full BP-to-EBD adaptation remain separate M3 work.
