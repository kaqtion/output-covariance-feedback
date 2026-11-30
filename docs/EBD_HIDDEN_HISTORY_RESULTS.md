**Source hidden/history controls — 12 September 2026**

Freezing the hidden layers prevented the MSE increase seen with native local EBD in this early source screen. Shortening error-correlation memory also reduced MSE, but **neither all-hidden arm outperformed the matched head-only control**. Shorter memory reduced output magnitude while worsening AUC relative to native memory. It is not yet a useful-feature or transfer repair.

The [fixed protocol](EBD_HIDDEN_HISTORY_PROTOCOL.md) crossed hidden weights updated/frozen with correlation decay `0.99999`/`0.99`. All four GPU trajectories started from the same complete seed-301 learning state and consumed the same 100 batches of 16 CIFAR-100 training examples. The output covariance coefficient was `2e-9`; covariance decay, float64 precision, learning rate, Adam, initialization, probes and data preprocessing were fixed. This covers **0.04 training epochs**, with one independent source seed. Head-only here means fitting the regularized EBD readout on the same fixed **random initial features**, not on pretrained features.

**Fixed development probe: 500 examples**

| Arm | Final MSE | Accuracy | Correct / 500 | Macro OvR AUC | Predicted classes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Shared initialization | 0.01013379 | 1.0% | 5 | 0.49638 | — |
| Hidden/native | 0.01076140 | 1.0% | 5 | 0.55183 | 35 |
| Head/native | 0.00992005 | 1.8% | 9 | 0.57332 | 60 |
| Hidden/short | 0.00996241 | 1.2% | 6 | 0.50277 | 28 |
| Head/short | 0.00992005 | 1.8% | 9 | 0.57332 | 60 |

Enabling native hidden updates raised development MSE by `8.41359e-4` relative to head-only. Shortening memory reduced that MSE by `7.98992e-4`, but the short-memory all-hidden arm still exceeded its head-only comparator by `4.23665e-5`. Both head-only and short-memory all-hidden MSE fell below initialization and the trivial zero-output MSE of `0.01`. Their classification counts remain weak and very small; three or four additional correct examples on a repeated probe do not establish a reproducible accuracy benefit.

The fixed training probe gave MSE/accuracy of `0.01076749`/1.0% for hidden/native, `0.00992244`/0.6% for either head-only arm, and `0.00996114`/1.4% for hidden/short. Training- and development-probe accuracy contrasts do not even agree in direction for short versus head-only. Full macro metrics and raw scores are retained; these are probe measurements, not full-partition evaluations.

**What improved, and what did not**

For 100 one-hot outputs, mean MSE is `mean(output²) - 2*mean(correct_class_output)/100 + 0.01`. Hidden/native had output energy `1.11179e-3` and mean correct-class output `0.0175195`. Hidden/short reduced those to `6.67778e-6` and `0.00221326`. Lower output energy explains the loss reduction, while the correct-class contribution becomes less favorable. AUC declined from `0.55183` to `0.50277`. These measurements support output suppression as a description of the MSE recovery; they do not establish that the hidden representation has collapsed or identify an omitted-gradient mechanism.

Native and short memory retained coefficients of **0.9990005** and **0.3660323** on the initial correlation tensors after 100 updates. Even with short memory, accumulated-data/retained-initial norm ratios were only `0.2922`, `0.01898`, `0.008316` and `0.005341` in conv1, conv2, conv3 and fc3. Shortening this decay is not empirical calibration and has not made every hidden history data-dominated. Norm dominance alone also does not determine the task effect of that history.

Net parameter movement relative to each initial weight norm was:

| Hidden layer | Native memory | Short memory |
| --- | ---: | ---: |
| conv1 | 2.48% | 10.85% |
| conv2 | 12.70% | 8.95% |
| conv3 | 5.00% | 2.87% |
| fc3 | 17.01% | 11.96% |

Thus shorter memory did not simply reduce every layer's movement. All head-only hidden displacements were exactly zero. Parameter movement is not a representation-quality metric, and these whole-trajectory comparisons do not isolate the direction of one hidden gradient.

**Implementation and verification**

- Added checkpointed `train_hidden` policy for BP and EBD. Frozen gradients are cleared to `None`, preventing Adam weight decay or retained moments from moving them. All EBD statistics still advance in the head-only diagnostic.
- Added applied-gradient flags and actual per-layer displacement norms. Frozen EBD layers still have computed candidate-gradient norms, explicitly distinguished from applied updates.
- **53 GPU tests passed; 44 CPU tests passed with nine CUDA skips.** New tests cover freezing after moments already exist, stale gradients, exact disk replay, untracked trainability changes and the correlation-decay negative control. Native full-CNN parity remains passing.
- All four run audits passed: 27 archived source/test files and 13 artifact hashes per run; 16 stored evaluations recomputed from raw scores; eight saved-state next-update checks passed with parent states preserved.
- The paired report verified identical initial model/optimizer/history/RNG state, every training batch, data and probe identities, frozen parameters and optimizer states. Head/native and head/short have exactly identical final weights, optimizer states, covariances and predictions; their correlation histories differ as intended.
- Hidden/native reproduces the previous ratio-preserving run's complete terminal learning state exactly, despite new displacement instrumentation. Old run artifacts were retained unchanged.
- Each run took 20.30–20.66 seconds including diagnostics, with 10.47–10.54 seconds in instrumented live steps on RTX 5070. Peak live-step allocation was 2,082.68 MiB for all-hidden and 2,052.08 MiB for head-only. The head-only diagnostic still computes all proposals/histories; these figures are not an optimized memory comparison.

Assessment and official-test evaluation flags remain false. The four arms are controlled trajectories within **one** seed block, not four independent replications. The native rerun confirms implementation continuity, not an additional independent seed.

**Artifacts and next step**

- [Paired report, complete metrics, MSE decomposition and displacement summaries](../runs/ebd_hidden_history_summary/summary.json)
- [Auditable report generator](../scripts/report_ebd_hidden_history.py)
- Run manifests: [hidden/native](../runs/ebd_source_cifar100_hidden_on_native_s301/manifest.json), [head/native](../runs/ebd_source_cifar100_hidden_off_native_s301/manifest.json), [hidden/short](../runs/ebd_source_cifar100_hidden_on_short_s301/manifest.json), [head/short](../runs/ebd_source_cifar100_hidden_off_short_s301/manifest.json)

**Follow-up completed:** training-only empirical correlation initialization and the six-arm random/zero/empirical comparison are now implemented and executed. The [results](EBD_CORRELATION_INITIALIZATION_RESULTS.md) show that calibration did not outperform head-only and was accompanied by strong conv2 suppression. Covariance, head, decay and learning rate were held fixed, and calibration cost was recorded separately. Covariance calibration and head warmup still need separate ablations. The new initializer supplies one part of M3; it has not supplied a validated final EBD recipe.

After that bounded initialization comparison, use a declared longer source-quality budget to assess plausible candidates. The current 100-update evidence is too early to resolve long-term learning. Useful source checkpoints, target-state construction and the BP/EBD transfer matrix remain outstanding; no BP-to-EBD adaptation has run.
