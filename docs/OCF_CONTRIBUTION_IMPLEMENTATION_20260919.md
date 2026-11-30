**Contribution-network implementation and first launch — 19 September 2026**

The M1 geometry study and isolated M2–M3 runner from the [project roadmap](OCF_ARCHITECTURE_PROJECT_PLAN.md) are implemented. **The screen and its declared rate extension are complete; see the [results](OCF_CONTRIBUTION_RESULTS_20260920.md).** This document remains the implementation/protocol record. The coupling forward pass is implemented for locality tests; a scientific coupling study, independent confirmation and an assessment evaluation remain pending.

**Verification passed before launch:** **136 tests** in the GPU environment, followed by a complete [CUDA synthetic smoke](../runs/contribution_cuda_smoke_20260919/study/manifest.json). The smoke exercises all five learning rules, controls, checkpoints and reporting. Its explicit capacity-gate override is rejected for real datasets and has no scientific interpretation.

**M1 passed 108 settings.** The [geometry protocol](../configs/contribution/geometry.json) crosses three matrix/data seeds, six correlations, three covariance condition numbers and two independent sample sizes. Conditions share their underlying draws; no CIFAR examples are read.

- Maximum relative error in the empirical contribution-covariance identity: **4.42 × 10⁻¹⁶**.
- Maximum relative error recovering the direct matrix by a full-rank, zero-ridge solve: **1.50 × 10⁻¹⁴**.
- The cross-path decomposition is checked separately from sampling error relative to population predictions.
- A fixed-teacher regression example also runs all five rules with one fixed SGD recipe and no outcome-based tuning. It is a secondary demonstration.

Artifacts: [full geometry results](../runs/contribution_geometry_20260919/result.json), [operator-error plot](../runs/contribution_geometry_20260919/feedback_geometry.png), [vector plot](../runs/contribution_geometry_20260919/feedback_geometry.svg), and [synthetic optimization plot](../runs/contribution_geometry_20260919/synthetic_optimization.png).

**Implemented code:** [network](../src/ebd_credit/contribution_network.py), [feedback](../src/ebd_credit/contribution_feedback.py), [study runner](../src/ebd_credit/contribution_study.py), [launch script](../scripts/run_contribution_study.py), and [report script](../scripts/report_contribution_study.py). The original ResNet forward/learning implementation is unchanged. [Analysis checkpoints](../src/ebd_credit/analysis_checkpoints.py) gained an opt-in `allow_initial_selection` argument, defaulting to false, preserving historical selection.

All pretrained parameters and BN buffers are frozen. Three convolution/GELU/pooling modules produce 32-dimensional codes with bias-free linear contribution heads. The base head supplies the shared bias. Warm-up trains the heads; the first mechanism screen then freezes every head and adapts only the nonlinear modules.

Warm-up and readout controls cache fixed nonlinear codes; learned head weights are copied back before saving the shared anchor. Scientific module training caches only frozen backbone stage maps and recomputes the trainable module features. Caches live in memory with sample, preprocessing, feature and source-checkpoint hashes recorded.

Feedback uses the exact MSE output derivative, current-batch float64 covariances and Cholesky solves. Statistics and solves are detached. Ridge is `max(1e-12, 1e-3 * trace(covariance) / 32)`. A failed solve does not fall back to direct weights or a pseudoinverse.

Tests cover forward identity, exact local parameter gradients for MSE and cross entropy, rank/ridge behavior, zero-direct-readout locality under coupling, allowed nonzero global covariance in that example, frozen state, disjoint data splits, paired batches, stopping-only selection and saved-prediction reconstruction.

**The [scientific config](../configs/contribution/isolated_screen.json) was recorded before launch.**

| Setting | Value |
| --- | --- |
| Source / target / module seeds | BP ResNet-20 source 1 / target 43 / module 2026 |
| Data | 500 training examples per class; disjoint stopping/scoring halves of 5,000 each; protected training partition only |
| Warm-up | Heads only; 30 fixed epochs, Adam `1e-3` |
| Module learning | 40 epochs, Adam, no weight decay; rates `1e-5, 1e-4, 1e-3` |
| Arms | Matched BP and global/own covariance × raw/ridge-corrected feedback |
| Batches | 64; final eight examples merged into preceding batch, giving 78 batches and a final batch of 72 |
| Selection | Earliest highest stopping accuracy including epoch zero; smaller rate breaks recipe ties |
| Controls | Base, multistage linear, frozen nonlinear modules; each with Adam and a stopping-selected ridge probe |
| BP gate | Lower training loss, higher stopping accuracy than the common anchor and than all six frozen-feature controls |
| Passed gate | Automatically run the twelve covariance trajectories |
| Failed gate | Run only the declared three-rate joint-readout BP diagnostic |
| Scope | One inspected source/target cell and one module initialization; no independent confidence interval |

The gate never reads scoring accuracy. Live logs show training and stopping metrics; scoring predictions support the final report. Grid-edge selections are reported, with no automatic rate extension.

**Launch:** 02:45 Dubai time on 19 September. [Launch metadata](../runs/contribution_isolated_screen_20260919.launch.json), [manifest](../runs/contribution_isolated_screen_20260919/manifest.json), [stdout](../runs/contribution_isolated_screen_20260919.stdout.log), and [stderr](../runs/contribution_isolated_screen_20260919.stderr.log) record the hidden background process and its completion state. Checkpoints support inference/analysis, not optimizer resume.

Reproduction commands require fresh output directories:

```powershell
.\.venv-gpu\Scripts\python.exe scripts/check_contribution_geometry.py --output runs/<fresh_geometry>
.\.venv-gpu\Scripts\python.exe scripts/run_contribution_study.py --smoke --device cuda --output runs/<fresh_smoke>
.\.venv-gpu\Scripts\python.exe scripts/run_contribution_study.py --protocol configs/contribution/isolated_screen.json --device cuda --output runs/<fresh_screen>
.\.venv-gpu\Scripts\python.exe scripts/report_contribution_study.py runs/<completed_screen>
```

The default scientific config points at the completed M1 artifact. A reproduction using another geometry directory must update its copied config before launch. The study records the geometry result hash.

The real-data results must be interpreted before locking confirmation, joint-readout covariance comparisons, EMA tracking or scientific coupling. Passing algebra and synthetic execution checks establishes none of those results.
