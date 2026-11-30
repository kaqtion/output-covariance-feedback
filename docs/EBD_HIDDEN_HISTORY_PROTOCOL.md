**Hidden movement and correlation memory — fixed before execution, 12 September 2026**

The [readout calibration](EBD_READOUT_CALIBRATION_RESULTS.md) reduced excess MSE without recovering classification. This bounded source diagnostic separates hidden weight movement from readout learning, then tests a change to error-correlation memory. It does not measure BP-to-EBD transfer, omitted-gradient restoration or final source quality.

Use the same seed-301 initialization, seed-302 order, CIFAR-100 protected split, batch 16, float64 arithmetic, Adam settings and 100 live updates as the ratio-preserving readout arm. Keep output covariance coefficient `2e-9`, all hidden coefficients, covariance decay `0.99999`, learning rate `1e-4`, data preprocessing, frozen biases and probes fixed. Augmentation remains off. This is 1,600 training examples, or 0.04 of the 40,000-example training partition. It is an early transient screen.

| Arm | Hidden weights | Error-correlation decay | Configuration |
| --- | --- | ---: | --- |
| Hidden/native | Updated by local EBD | 0.99999 | [Config](../configs/source/cifar100_hidden_on_native.json) |
| Head/native | Frozen | 0.99999 | [Config](../configs/source/cifar100_hidden_off_native.json) |
| Hidden/short | Updated by local EBD | 0.99 | [Config](../configs/source/cifar100_hidden_on_short.json) |
| Head/short | Frozen | 0.99 | [Config](../configs/source/cifar100_hidden_off_short.json) |

The short-memory variant changes only correlation decay. It still starts with the same native random histories; it is **not empirical calibration**, and substantial initialization may remain after 100 updates. Under the EMA, retained initial coefficients are `0.99999^100` and `0.99^100`. Changing decay also changes the weight of each new correlation contribution, so the intervention cannot isolate initial-history removal from all other effects of memory length. Covariance decay is a separate quantity and stays fixed.

The head-only control computes the same EBD proposals and commits all correlation/covariance histories, but supplies `None` gradients for frozen hidden weights. Adam must leave these parameters and their existing moments unchanged, including when stale gradients were present. The head receives the same MSE/covariance update as the all-hidden arm. This is an isolation control, not an optimized head-only memory implementation. Short and native head-only arms must have exactly matching weights, optimizer states and predictions; correlation histories should differ. This negative control tests that correlation changes affect learning only through enabled hidden updates in this implementation.

Save anchors at 0 and 100 with complete saved-state next-update replay and parent preservation. Use the existing 500-example training and 500-example development probes, with the same evaluation batch size 16. Each trajectory has 100 live steps and four discarded diagnostic branch steps. Assessment and official-test partitions remain unused.

Record raw predictions, conventional mean MSE, accuracy, macro precision/recall/F1/OvR AUC, prediction diversity, history initialization/data contributions, raw gradient-component norms, whether each gradient was applied, and actual layer displacement norms. `combined_gradient` in a frozen EBD layer is a computed **candidate**, not an applied update. Report finite trajectory outcomes and net anchor-to-terminal parameter movement. No gradient norm by itself identifies useful task credit.

Primary contrasts are final development MSE/accuracy of hidden/native versus head/native, and hidden/short versus hidden/native and head/short. Report changes relative to initialization and the trivial zero-output MSE `0.01`. Retention of head-only performance and improvement over head-only are distinct; this single-seed exploratory screen does not establish practical equivalence or superiority. Decompose MSE into output energy and correct-class scores if loss and classification disagree.

Before interpreting results, verify shared initial learning tensors/RNG, every training batch and probe, complete run artifact audits, exact frozen weights/moments, and head-only negative-control equivalence. Reexecute hidden/native under the new instrumentation and compare its final learning state with the previously archived ratio-preserving run. Source/config metadata will differ; model, optimizer, histories, RNG and counters must match. Keep old artifacts immutable and retain their archived source for their own exact replay.

If the history variant improves only relative to a failing moving-hidden control, do not call it a useful pretrained model. Advance a plausible configuration only to a separately declared longer source screen. If hidden movement remains harmful or neither arm learns useful features, implement training-only empirical history calibration with separate covariance/head policies before a broad sweep. The full transfer matrix waits for useful source checkpoints and target-state implementation.
