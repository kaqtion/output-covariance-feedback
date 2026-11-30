**M2: source-training implementation and first CIFAR-100 pilot — 12 September 2026**

The BP/EBD source runner, protected data loader, complete disk snapshots and aggregate classification metrics are implemented and verified. Both fixed 100-update GPU runs completed with exact replay and passed their artifact audits. **The implementation gate passed; the EBD source-learning gate did not.** BP improved on the development probe, while this EBD configuration increased task MSE and ended with a constant predicted class. Neither checkpoint has established useful pretrained features for transfer.

**What ran**

The [protocol](EBD_M2_PILOT_PROTOCOL.md) and [resolved configuration](../configs/source/cifar100_m2_pilot.json) were saved before execution. One BP run and one local EBD run used seed 301, batch 16, float64, the full CNN with 100 outputs, 100 live updates and the same initial weights/data order. Both used mean-MSE readout scaling and frozen zero biases. EBD retained native random histories and its native regularizer coefficients. This is a declared comparison configuration on CIFAR-100, not a reproduction of the authors' ten-class final accuracy.

Both official training datasets passed their published file checksums. CIFAR-10's data fingerprint and 40,000/5,000/5,000 split exactly match the earlier real-data runs. CIFAR-100 has a separate deterministic split of the same sizes. Only the CIFAR-100 training member was extracted from its archive; its official test examples were not loaded. Input normalization uses the shared, fixed source constants and the original CPU float32 transform ordering before float64 conversion. No augmentation was used in this pilot.

Metrics below use the same **500 development examples, five per class**, at every anchor. They are probe measurements from one seed, not full-development evaluations or independent replications.

| Method | Step | Development MSE per output | Development accuracy | Macro F1 | Macro raw-output OvR AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| Shared initialization | 0 | 0.01013379 | 1.0% | 0.000379 | 0.49638 |
| BP | 50 | 0.00990874 | 3.2% | 0.014986 | 0.57873 |
| BP | 100 | 0.00986359 | 4.2% | 0.015153 | 0.64316 |
| EBD | 50 | 0.01766279 | 1.4% | 0.003565 | 0.51935 |
| EBD | 100 | 0.01548542 | 1.0% | 0.000198 | 0.49856 |

On the separate fixed training probe, final BP accuracy was 5.6% with MSE 0.00984868; final EBD accuracy was 1.0% with MSE 0.01553811. EBD predicted class index 62 for all 500 final development examples. Its final development MSE was 52.81% above initialization. This is evidence that the selected early-training configuration failed to optimize the task over this budget. It is not evidence of BP-to-EBD transfer failure: neither run began from BP-pretrained features, and the horizon is short.

**A concrete calibration issue to investigate**

The native readout supplies a half-squared-error gradient with coefficient 10. A mean-MSE gradient for C classes is `(2/C) * g_half`. At C=100, our matched-MSE convention therefore makes the task term 500 times smaller than `10 * g_half`, while retaining the output covariance coefficient at `1e-6`. That changes the relative weighting of those two contributions. The M1 configuration documented this choice; source parity alone does not validate it for source learning.

The logged weighted readout covariance/task norm ratio was **3.074 at update 1**, 0.772 at update 25, 0.518 at update 50 and 0.525 at update 100. These ratios establish a substantial regularizer contribution, not its causal effect or direction. Adam does not generally remove a change in the relative directions being combined.

Random histories also remain influential: after 100 updates, the accumulated-data/retained-initial norm ratio was approximately **0.00050–0.00107 across hidden layers**. This supports treating reset statistics as a live confound. It does not by itself establish DFA-equivalent gradients or explain the task failure.

The subsequent [readout calibration](EBD_READOUT_CALIBRATION_RESULTS.md) tested `1e-6 * (2/100)/10 = 2e-9` and an output-covariance-off control from identical initial states, under a separate fixed protocol. Scaling preserves the native *relative weighting of the two manual readout terms*, not native Adam displacements: epsilon, weight decay and existing moments also matter. Both controls reduced excess MSE and prevented one-class prediction collapse, but neither restored task learning over 100 updates. The failed baseline is retained. Hidden-update and history effects remain to isolate.

**Verification**

- **46 GPU tests passed** in 4.22 seconds; **40 CPU tests passed**, with six CUDA-specific checks skipped, in 4.20 seconds.
- Disk checkpoint resume matches uninterrupted BP and EBD training exactly on CPU and GPU, including an epoch-schedule boundary and stateless augmentation. A regression test prevents optimizer loading from sharing mutable tensors with its input snapshot.
- Real-data checkpoints at steps 0, 50 and 100 each passed a complete next-update replay and parent-preservation check: six recorded anchor checks across the two methods. The pilot stays within epoch zero; only the separate tests exercise the schedule boundary.
- Each run's audit verified 26 archived source/test files, 17 artifact hashes, three checkpoints, training identities and all six evaluations. Classification metrics were independently recomputed from saved scores and labels; they are aggregated across the probe, not averaged across minibatches.
- A paired audit confirmed identical initial parameter hashes, all 100 training batches and both fixed probe identity lists across BP/EBD. Checkpoints include model, optimizer, histories, counters, RNG and source/config/data/split identities; mismatched or corrupted checkpoints are rejected.
- Assessment and official-test evaluation flags stayed false. No target adaptation or calibrated-history experiment ran.

**Measured cost, with limits**

| Measurement | BP | EBD |
| --- | ---: | ---: |
| Total instrumented time for 100 live training steps | 3.137 s | 10.318 s |
| Run time including checkpoint/replay/evaluation work | 7.973 s | 24.859 s |
| Maximum allocated GPU memory during a live step | 154.94 MiB | 2,069.95 MiB |

The source runner's current EBD implementation used more allocated memory than BP in this configuration. These measurements include the local adapter's statistics and intermediate contractions; they do not establish a memory advantage. They are instrumented pilot timings, exclude initial dataset/source setup, and are not tuned throughput benchmarks. Allocator-reserved memory can retain earlier diagnostic allocations. Pure activation lifetime and optimized whole-procedure costs remain later work.

**Artifacts and next step**

- [Paired summary and component ratios](../runs/ebd_source_m2_summary/summary.json)
- BP: [manifest](../runs/ebd_source_m2_cifar100_bp_s301/manifest.json), [evaluations](../runs/ebd_source_m2_cifar100_bp_s301/evaluation.json), [audit](../runs/ebd_source_m2_cifar100_bp_s301/audit.json)
- EBD: [manifest](../runs/ebd_source_m2_cifar100_ebd_s301/manifest.json), [evaluations](../runs/ebd_source_m2_cifar100_ebd_s301/evaluation.json), [audit](../runs/ebd_source_m2_cifar100_ebd_s301/audit.json)

M2's data/training/replay infrastructure is ready. Its scientific source-learning gate remains open for EBD. Resolve that gate and measure source feature usefulness before treating either trajectory as a pretrained source for the main transfer matrix. M3 target construction/calibration, FA/DFA, CNN omitted-gradient interventions and locked transfer confirmation remain pending.
