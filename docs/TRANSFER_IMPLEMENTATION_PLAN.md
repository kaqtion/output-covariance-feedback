**Implementation checklist: BP-to-EBD transfer in vision networks**

**Direction update, 12 September 2026:** the M1–M3 infrastructure below is complete or in use. The research direction now centers on output-covariance feedback, whose stages and status are tracked in the [stage-2 protocol](OCF_STAGE2_PROTOCOL.md) and the [README](../README.md). The M4–M7 items describe the earlier EBD-compatibility plan and are kept as background.

Updated 12 September 2026 against the current files and recorded runs. This document specifies what to implement next. The [project description](../projects/university/CROSS_RULE_TRANSFER_PROPOSAL.md) states the research aim; the [experiment design](../projects/university/CROSS_RULE_TRANSFER_PLAN.md) defines comparisons and interpretation. Pending modules below are not existing capabilities or executable commands.

**Current implementation, precisely**

| Component | Evidence already available | What is still missing |
| --- | --- | --- |
| Public feedforward EBD source | Pinned archive, complete ten-class update parity, and first 100-update CIFAR-100 BP/EBD pilot | EBD source learning under a validated comparison configuration; final accuracy |
| Local/exact/omitted gradients | Smooth toy implementation with independent decomposition | Complete CNN per-hidden-block decomposition, with source normalization |
| Native local updates | Full CNN regularizers, assigned gradients, Adam moments/displacements and history commits match source in M1 | Longer real-data learning and numerical checks |
| Geometry machinery | Dense/finite-difference/matrix-free checks; two synthetic runs | Measurements on pretrained/adapted CNNs; these are optional later diagnostics |
| Restoration selection | Tiny-network masks and measured-cost Pareto utility | Actual CNN restoration, cost measurements and causal transfer interventions |
| Transfer mechanism theory | Head-stationarity algebra and regression test | Bounded full-batch/minibatch experiments |
| Training/data infrastructure | Protected CIFAR-10/100 data, BP/EBD source runner, complete disk replay, empirical correlation initializer and aggregate metrics | Useful source features, target-state construction and adaptation runner |
| Transfer evidence | None | BP/EBD source models, adaptation matrix, initialization ablations and confirmation |

Before archival, the whole-workspace suite passed **136 tests**, including **15 feedforward EBD tests**. The active suite now passes **67 GPU tests** and **55 CPU tests with 12 CUDA skips**. The complete previous suite is preserved in the archive, including a snapshot of the earlier EBD tests and dependencies. Existing SBD results and the CorInfoMax pilot remain historical evidence for those algorithms.

**Active files to keep**

- `src/ebd_credit/`: the mathematical/source-validation core plus the CNN, local update, data, training, calibration, transfer and broadcast-feedback modules.
- `tests/` and a test configuration that does not eagerly import legacy packages.
- `references/ebd_feedforward/`: original source, license, repository tree and hash manifest.
- `scripts/run_ebd_geometry.py`, `scripts/audit_ebd_geometry.py`, and the two `runs/ebd_geometry_*` directories: existing bounded validation and provenance.
- The three cross-rule proposal/assessment/design documents, the EBD source audit and initial geometry results.
- `.venv`, `.venv-gpu`, both requirements locks and the existing CIFAR-10 cache. These are costly or useful dependencies, not cleanup targets.

The SBD and CorInfoMax algorithms are not dependencies of `ebd_credit`. Their data, replay, runtime and intervention implementations are useful references, but port only audited components with their tests. Do not copy SBD's expanded-score objective into EBD or reuse recurrent inference dynamics as a feedforward trainer.

**M0 — workspace focus and compatibility**

- [x] Write the transfer proposal, assessment and experiment design.
- [x] Audit which current EBD modules depend on the older packages: none.
- [x] Remove legacy fixtures/imports from the active test configuration and preserve the original fixture in the archive.
- [x] Remove verified generated cache directories; preserve datasets, environments, source and experiment records.
- [x] Prepare an exact [cleanup inventory](../archive/cleanup_inventory.json).
- [x] Receive approval for the listed scope and relocate all 70 legacy entries with SHA-256 checks for 782 material files.
- [x] Preserve shared EBD source, reference files and the previous package/test configuration in the archive.
- [x] Rename the active distribution to `ebd-transfer`, restrict package discovery to EBD, and remove obsolete legacy entry-point declarations.
- [x] Update both editable installs offline; verify 15 active GPU tests, 12 active CPU tests with 3 CUDA skips, and all 136 archived GPU tests.

The approved archive move is complete. See the [cleanup status and verification](WORKSPACE_CLEANUP.md) and [archive recovery guide](../archive/README.md). The earlier approval rejection was resolved by explicit user approval of the inventory. Archiving inside this workspace reorganizes files; it does not itself free their disk space.

**M1 — native CNN, configuration and complete local EBD step: completed**

Implemented `src/ebd_credit/cnn.py`, `config.py`, `runtime.py`, `histories.py`, `objectives.py` and `local_update.py`. The following requirements are met in the bounded checks:

1. Parameterize the audited backbone's output width for 10- and 100-class tasks while preserving the four hidden blocks and linear readout. Make native initialization and bias policy explicit.
2. Define configuration fields for precision, error/loss normalization, layer coefficients, correlation/covariance initialization, regularizers, optimizer and schedule. Store a resolved configuration rather than hidden module globals.
3. Represent histories as explicit state. Computing a proposal must not mutate the parent histories; the trainer commits each update once.
4. Implement the native local decorrelation contribution and each regularizer separately. Test their sum and the actual Adam step. Retain source quirks in the native-parity configuration and label deliberate changes in the harmonized configuration.
5. Implement the output task-gradient convention and a common bias policy for comparisons. The output block is not a fifth hidden restoration choice.
6. Reuse the old runtime's explicit CUDA selection and numerical-backend precautions only after copying/reviewing them into the EBD package. Fail if requested CUDA is unavailable.

Validation: `tests/test_ebd_cnn.py`, `test_ebd_local_update.py` and `test_ebd_state.py` compare original/adapted forward values, histories, regularizer contributions, gradients and next Adam states. Both convolution strides, dead activations, 10/100-class shapes and finite steps are covered. The ten-class original-source comparison matched exactly in two updates, including the first schedule boundary. The mixed-precision option has a bounded initial check, not long-run validation.

**Exit gate passed:** a complete local EBD update agrees with the declared native reference. The [M1 results](EBD_M1_RESULTS.md) enumerate source quirks, harmonized changes, precision and schedule choices. Native and comparison pilots use float64. The source schedule changes at epochs 2 onward; the target pilot uses constant learning rate and decay. A first M2 source engineering pilot is capped at 100 updates per method, batch 16, one seed. Longer source training still requires data/replay and source-quality checks.

**M2 — implementation complete; EBD source-learning gate pending**

Implemented `data.py`, `state.py`, `training.py`, `classification.py`, `scripts/run_ebd_source.py` and `scripts/audit_ebd_source.py`. The fixed [pilot protocol](EBD_M2_PILOT_PROTOCOL.md) ran for both methods; the [results](EBD_M2_RESULTS.md) distinguish implementation success from the failed EBD learning gate.

- Reuse the checksum-verified CIFAR-10 data where accessible; add CIFAR-100 acquisition/verification using only its training split for development. Preserve explicit training/development/assessment indices. Never silently reassign previously inspected development examples into the final holdout.
- Store network parameters, histories, optimizer state, counters, split identities, RNG state and source/config hashes in complete snapshots. Test uninterrupted versus resumed training, including a schedule boundary.
- Add BP and local EBD under the same architecture, MSE convention, data order and evaluation policy. Use a declared common bias/regularizer policy and equal tuning allowances; do not force identical learning rates if methods need different scales.
- Compute aggregate confusion-matrix metrics and conventional MSE. Define one macro-AUC score convention, ties/missing-class handling, and full-split aggregation. Do not average per-batch F1 or AUC.
- Separate logging and diagnostics from the learning state. A diagnostic must not advance histories, randomness or optimizer steps in its parent.

Validation completed in `test_ebd_data.py`, `test_ebd_training.py`, `test_ebd_metrics.py`: protected-data/overlap rejection, source preprocessing identity, whole-probe metrics, synthetic loss-reduction sanity, immutable optimizer reload and exact CPU/GPU disk replay across a schedule boundary. Real-data checkpoints at 0/50/100 passed next-step replay and parent checks for both methods. All stored classification metrics were recomputed from saved scores, and the run audits passed.

**Exit gate partially passed:** snapshots replay and protected-data flags remain false. On the fixed 500-example development probe, BP accuracy improved 1.0%→4.2%; EBD ended at 1.0% and increased MSE by 52.81%. The subsequent [readout calibration](EBD_READOUT_CALIBRATION_RESULTS.md) reduced MSE to 0.01076/0.01078 with scaled/removed covariance, but accuracy remained 1.0%/0.8%. The coefficient contributes to the failed trajectory but is not a sufficient repair. The completed [hidden/history screen](EBD_HIDDEN_HISTORY_RESULTS.md) added four matched trajectories: head-only reached 1.8%, native all-hidden 1.0%, and short-memory all-hidden 1.2%. Shorter memory reduced loss below initialization but failed to beat head-only and reduced AUC relative to native memory. These remain 100-update, one-seed source diagnostics. Do not promote their checkpoints to the main transfer study.

Head-only BP/EBD implementation preserves frozen weights and existing Adam moments, records applied gradients and actual displacement, and survives disk replay. Histories continue advancing in the EBD head-only diagnostic. The subsequent [six-arm initialization screen](EBD_CORRELATION_INITIALIZATION_RESULTS.md) verified that head-only trajectories remain exactly identical under random, zero and empirical correlations. All-hidden zero/empirical histories reached 1.4%/0.2% development accuracy; neither beat head-only at 1.8%. A post-hoc probe found entirely zero conv2 activity for 107/500 examples with empirical initialization. Next localize the onset of this suppression and isolate hidden-step scale while holding the head/history configuration fixed. A declared longer source-quality screen and independent replication remain required; initialization changes have not supplied useful pretrained models.

**M3 — transfer-state construction and the same-task switch**

`history_calibration.py` and `transfer.py` are implemented and tested. `transfer.py` copies the backbone exactly, draws a paired readout from a dedicated seed and runs frozen-backbone head warmup. `feedback.py` adds direct broadcast rules (output-covariance feedback and fixed random feedback), and `scripts/run_transfer_screen.py` runs resumable, paired adaptation cells on the complete CIFAR-10 development partition. Same-task switching and covariance calibration remain.

1. Copy only the intended backbone into the target model. Replace the source classifier with an identically seeded target head for paired branches; reset optimizer state for both BP and EBD.
2. Reuse the implemented training-only empirical correlation initializer for the planned calibrated target arm; retain native random and zero resets as controls. It computes sample-weighted uncentered moments at frozen weights, including incomplete batches, with independent initial/current tensor ownership. Source error histories cannot carry from 100-class to 10-class outputs. Compatible feature-covariance shapes do not automatically justify retention. Source empirical initialization failed its early task gate; it is not a validated transfer remedy.
3. Implement immediate adaptation and a fixed-backbone head warmup. Save separate pre-warmup and post-warmup/calibration anchors. Define drift and update effects relative to the correct anchor.
4. Calibrate statistics with frozen parameters using the training subset only, after the selected head policy. Correlation calibration now records sample/input identity, runtime and provenance, and leaves covariance initialization unchanged. Covariance calibration/retention still requires separate implementation and ablations. Count the extra data passes and runtime; do not present calibration as native EBD behavior.
5. Construct the same-task BP/EBD rule-switch controls with the same head and matched optimizer resets. Retained-native-history continuation is an additional labeled reference.

Validation: `test_ebd_calibration.py` now verifies independent per-sample moments, protected-data rejection, unchanged anchors/covariance, ownership and exact resume without recalibration. Real-data calibration also passed a separately accumulated float64 check. Source checkpoint schema 2 stores provenance; old snapshots require their matching archived source. Pending `test_ebd_transfer.py` must prove exact backbone copying, paired heads, independent optimizer ownership and parent-preserving switch/warmup branches. `test_readout_stationarity.py` already verifies the limiting MSE example; the finite transfer experiments remain pending.

**Exit gate:** a one-seed transfer smoke run executes all initialization policies without state leakage. A new-head or history-reset failure must be distinguishable from a numerical implementation error.

**M4 — bounded transfer matrix and initialization screen**

Implement `experiments.py` (resolved matrix/run identities), `transfer_report.py` and explicit JSON/YAML protocols under `configs/transfer/`. Create protocols after M1–M3 calibration; do not add empty configuration placeholders now.

First execute one source seed and a five-epoch target pilot on the proposed fixed 100-images-per-class target subset. Measure runtime, memory, source feature usefulness and early adaptation transients. Freeze the main horizon and practical thresholds afterward.

The main screen uses three independent source seed blocks and the six cells: BP→BP, BP→EBD, EBD→BP, EBD→EBD, random→BP and random→EBD. This is 18 adaptation trajectories, plus frozen-feature controls. Pair target heads, minibatch order and augmentation draws within the appropriate source block. Source BP/EBD pretraining itself requires six source trajectories; multiple target shuffles from one checkpoint do not replace independent source training.

Save initialization/early/middle/end-of-screen checkpoints, with additional steps 1, 10 and 50 where feasible. Use four fixed update batches and four independent development probe batches. Final metrics use the full declared evaluation partition. Run a bounded crossed head/history ablation, keeping native reset as a control beside the main calibrated EBD arm. Test shorter decay separately from calibration. Log retained-initial/data history contributions and fixed-feedback update comparisons before using any DFA-like interpretation.

The primary task-loss interaction is:

```text
D = [L(BP,EBD) - L(BP,BP)] - [L(EBD,EBD) - L(EBD,BP)].
```

Report all constituent cells, seed-level paired contrasts, gains over head-only adaptation and learning curves. Separate preservation (no practically important decline relative to head-only) from benefit (practical improvement over head-only); only the latter demonstrates useful hidden adaptation. Pair the head-only arm's continued head training, head policy and budget. Include negligible/zero hidden-update and reduced-learning-rate controls. Interpret D together with source quality and state controls. Three seed blocks support a bounded exploratory result, not a strong universal compatibility or equivalence claim.

**Exit gate:** the transfer matrix and initialization controls run reproducibly. Decide whether a persistent deficit remains and whether further mechanism work is justified. If transfer already works, report that outcome rather than manufacturing a correction target.

**M5 — causal gradient diagnostics and selective restoration**

Implement `transfer_diagnostics.py`, `interventions.py` and complete-step resource profiling. Reuse the tested field definitions; the CNN implementation still needs independent derivative validation.

- Compute task, exact own-surrogate, local and omitted gradients per hidden block with histories held fixed. Preserve the source gradient scaling and keep regularizer terms separately visible.
- Verify the decomposition independently rather than defining one term only by subtracting the other two. Distinguish inner local derivatives from outer field derivatives if geometry is measured.
- Record norms, defined/undefined cosines, task projections, gradient inputs and actual optimizer displacements. Exclude the task-trained head from hidden-gradient aggregation.
- Compare alpha 0, 0.5 and 1 for isolated layers from cloned complete anchors. Include actual Adam steps, separate equal-radius interventions, no-step, task-gradient and geometry-matched controls.
- Measure source-batch task/surrogate effects and independent development task effects. Preserve the parent network/history/optimizer state and use identical randomness across paired branches.
- Confirm promising effects in longer paired continuations. Exact-surrogate improvement alone is not a task-repair result; restoration benefit after both source rules similarly is not a BP-specific mechanism.

**Exit gate:** finite within-anchor effects have numerical checks and replication across source seeds. An unsuccessful restoration is still informative about a possible surrogate or initialization limitation.

**M6 — FA/DFA comparators and one evidence-based correction**

Implement separate FA and DFA update adapters and validate their feedback paths. The native source's `dfa2` is regularized DFA, not FA. Keep optimizer, head, data, precision and tuning policies explicit. A CNN adaptation of published feedback-weight matching requires its own validation and labeling.

Choose one additional correction based on M4/M5. Training-only history calibration is now the main initialization policy, and its native-reset/correlation-only/covariance-only controls establish its contribution. Subsequent candidates are bounded local displacement or local anchoring, with reduced-learning-rate controls. These do not reconstruct the omitted direction. Exact restoration remains a hybrid method. Any per-deployment gradient oracle used to choose layers must count against a backprop-free adaptation claim and its resource budget.

Measure complete procedure cost: peak allocated/reserved GPU memory, persistent state, runtime and calibration overhead. Pure activation memory needs a separate lifetime audit; peak-minus-persistent memory is only a transient-allocation measure. A nonzero alpha does not imply lower memory than alpha=1 for the same computational graph.

**Exit gate:** the chosen correction beats relevant controls on held-out development comparisons or is explicitly rejected. Its permitted information and actual cost are documented.

**M7 — locked confirmation and final report**

Lock the chosen policy before protected evaluation. Repeat key comparisons on the full target-training budget and new independent source seeds where feasible. Separate parameter/hyperparameter selection from assessment. Report accuracy, macro precision/recall/F1/AUC, task MSE, adaptation curves, representation changes and measured resources.

Deliver the transfer matrix, initialization study, causal evidence or its limits, a correction comparison if justified, resolved configs, complete provenance and reproducible tables/figures. Large ImageNet backbones, additional domains, dense CNN Jacobians and a full accuracy–memory frontier are optional extensions. The project is complete with a defensible compatibility/mechanism result even if no new correction succeeds.

**Next action:** declare stage 2 from the completed [OCF stage-1 results](OCF_REPLICATION_STAGE1_RESULTS.md) (OCF +1.46 points over head-only in 9/9 BP cells; native EBD and DFA failed; BP at `1e-4` remained 1.32 points ahead; conv3 alignment criterion failed): longer adaptation, a displacement bound for larger OCF steps, per-layer attribution for conv3, 500 images per class, EBD-pretrained backbones and direct Kolen–Pollack/weight-derived feedback comparators. The [stage-2 draft protocol](OCF_STAGE2_PROTOCOL.md) specifies these as a selection stage (2A) and a locked replication (2B), with the implementation and tests required before it is fixed. The earlier source-side follow-ups remain open: use dense early checkpoints to locate conv2 suppression and implement a separately controlled hidden-step-scale intervention, retaining the head-only and initialization controls. Lock a longer source-quality horizon before interpreting persistence; replicate any useful candidate. The empirical correlation initializer and six-arm screen are complete, alongside the earlier source/readout/history work. M3 still needs target construction, paired heads/optimizer reset, head warmup and same-task switching. Useful source models, M3 and the target pilot precede the 18-trajectory matrix. No target transfer training has run yet.
