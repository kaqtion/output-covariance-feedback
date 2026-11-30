**M1: complete feedforward EBD CNN validation — 12 September 2026**

The configurable CNN and complete local EBD update are implemented. On the RTX 5070, two updates of the original ten-class CNN matched the archived source exactly for every recorded comparison: initialization, forward preactivations/output, decorrelation/task terms, covariance and sparsity terms, combined gradients, Adam moments, parameter displacements, frozen biases and learning histories. The second update used epoch index 2, crossing the first native schedule change. This is a synthetic implementation check, not source pretraining or a transfer result.

The [native comparison table](../runs/ebd_cnn_m1_validation_v2/native_parity.json) contains the checks; the [manifest](../runs/ebd_cnn_m1_validation_v2/manifest.json) records the pinned source, archived implementation/tests, hashes and environment. Maximum absolute and relative differences were zero in this run. The test accepts `rtol=2e-10`, `atol=2e-12` for computed quantities and requires exact initialization/bias identity. Exact agreement here is not a guarantee across other hardware, backends or states. The earlier `ebd_cnn_m1_validation` run is retained; v2 records the final added guard against using native-reset state in a configuration labeled calibrated.

**Implemented behavior**

- `cnn.py`: the audited 128/64/64 convolutional backbone, fc3 width 1024, four hidden blocks, linear task head, explicit forward caches, configurable 10/100-class output and reduced widths for tests. Initialization occurs in CPU float32 before the requested cast, matching the original ordering.
- `config.py` and `runtime.py`: serializable settings, explicit device/backend choice, native and constant epoch schedules, optimizer/layer coefficients, precision and task normalization. Missing CUDA is an error when CUDA was requested.
- `histories.py`: native random or zero histories, independent clones/state dictionaries, shape/precision checks, commit counters and the exact retained-initial versus accumulated-data EMA split. A calibrated policy cannot silently fall back to a reset; its training-data accumulator is still M3 work.
- `objectives.py` and `local_update.py`: manual layer-local contractions, source regularizers, task readout, mutation-free proposals and explicit Adam/history commit. Proposals preserve parent parameters, histories, optimizer state and RNG. Reused/stale proposals are rejected. Biases remain frozen and receive no Adam state.
- Complete model/optimizer/history reload reproduces the next small-model update exactly, including the schedule boundary. M2 still needs on-disk snapshots, data order, split identity and full RNG replay.
- The analytical stationary-head regression passes: both last-hidden surrogate derivatives can vanish while the task feature gradient remains nonzero under the stated full-batch, unregularized assumptions.

The new implementation keeps the native dense solve offset `h + 1e-8`, correlation normalization, sparsity formulas and convolutional covariance update's missing factor two. It omits unused convolutional `RHk`/identity allocations and scratch copies, and computes local proposals without retaining a downstream autograd graph. Those changes preserve the tested learning behavior. They prevent interpreting this comparison as an audit of every original allocation or logger variable.

**Precision and schedule decisions before M2**

| Setting | Native validation | Source comparison pilot | Target adaptation pilot |
| --- | --- | --- | --- |
| Factory | `EBDConfig()` | `EBDConfig.source_pilot()` | `EBDConfig.transfer_pilot()` |
| Parameters, activations, optimizer, histories | Float64 | Float64 | Float64 |
| Output task convention | Half squared error per sample, coefficient 10 | Mean squared error per output, coefficient 1 | Mean squared error per output, coefficient 1 |
| Biases | Frozen | Frozen for both BP/EBD | Frozen for both BP/EBD |
| EBD history initialization | Native random | Native random | Empirical target-training calibration, pending M3 |
| Initial learning rate | `1e-4` | `1e-4` pilot starting point | `1e-4` pilot starting point |
| Learning-rate schedule | Multiply by .97 at zero-based epochs 2,3,... | Same source schedule | Constant during the five-epoch pilot |
| EBD correlation/covariance decay | Start .99999; increment by `.02*(1-decay)` at epochs 2,3,... | Same source schedule | Constant .99999; shorter decay is a separate ablation |

All EBD layer regularizer coefficients retain the native defaults in these factories. BP's initial comparison uses conventional MSE plus the same optimizer weight decay, without EBD-specific regularizers; their contributions and any later matched-regularizer sensitivity must be labeled. The common MSE convention matches the readout task derivative; it does not make hidden BP and EBD updates equivalent. Source pilot outputs default to 100 classes; target outputs default to 10.

The first M2 engineering pilot is capped at 100 updates per method, batch 16, one seed, before deciding source-training duration from measured cost and feature usefulness. This cap is not a source-quality milestone. M4 retains the five-epoch target pilot and a later frozen three-seed screen. The schedule functions and precision are selected now; main run horizons and equally budgeted method-specific learning-rate tuning remain to be fixed before the screen.

**Separate precision probe**

`float32_stats64` is an experimental option: parameters/forward activations/Adam are float32; histories, regularizer solves and manual gradient contractions are float64, with combined gradients cast back for the optimizer. This is mixed precision without AMP or TF32. It is not a pure float32 implementation.

From one shared initial ten-class anchor and two synthetic inputs, the largest gradient relative discrepancy across the five layers was **2.18e-7**; the largest actual displacement discrepancy was **1.46e-5**. All gradient cosines exceeded 0.99999999999997. These are dimensionless relative errors. See the [separate precision table](../runs/ebd_cnn_m1_validation_v2/precision_probe.json). A small initial discrepancy is insufficient to select this mode for full training; float64 remains the pilot default until longer numerical/learning checks justify changing it.

That same one-step probe retained much more random initialization than accumulated data in each hidden correlation history: data/initial norm ratios ranged from **2.84e-6 to 8.54e-5**. This illustrates the initialization concern at a random synthetic anchor. It does not establish DFA equivalence or the behavior of BP-pretrained features. Target experiments must measure the actual update comparison and both components throughout adaptation.

**Verification and limits**

The active suite passed **31 GPU tests** in 2.84 seconds and **27 CPU tests**, with four native-CUDA checks skipped, in 1.82 seconds. Tests include 10/100-class shapes and finite steps, both convolution strides, zero/dead activations, independent autograd checks, mean-MSE readout scaling, parent-state preservation, history-policy validation and complete next-step reload. The original-source full-CNN comparison covers ten classes; the hundred-class generalization is shape/algebra tested, not an original hundred-class reproduction.

The recorded native comparison took **1.902 seconds**, with **1,454.83 MiB** peak allocated GPU memory. These figures include simultaneous original/adapted models and oracle machinery; they are not a local-training memory measurement or a throughput estimate. The separate precision probe also runs two models. Neither figure supports an accuracy–memory claim.

The [artifact audit](../runs/ebd_cnn_m1_validation_v2/audit.json) verified all 27 archived source files against their hashes and the current implementation, both result files, 153 exact native comparisons and 61 active-document links. No dataset was loaded by this validation. Assessment and official-test flags remained false. The next milestone is M2: protected CIFAR-10/100 data, complete training snapshots and BP/EBD source pilots. Target calibration, pretrained checkpoints, transfer comparisons, FA/DFA and CNN omitted-gradient interventions remain pending.
