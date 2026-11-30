**OCF stability study — protocol draft, 13 September 2026 (revised)**

**Status.** Completed 14 September 2026 (03:15–12:34 UTC); see the [results](OCF_STABILITY_RESULTS.md). Before any stability output existed:
- A smoke run of the revised configuration passed its run, resume, audit and selection steps ([archive](../runs/ocf_stability_smoke_revised_20260914/manifest.json)).
- A [launch record](../configs/transfer/ocf_stability_launch_record.json) (SHA-256 `42078fb1ac0d28ac0035950151d285509af485d29c2ffa6abe182b1f73572417`, 03:14:49 UTC) hashed the configuration, runner code, tolerance estimate, selection and audit scripts, and the design-check and smoke archives.
- A pre-launch check re-verified every recorded hash.

The run's archived protocol and code match the record.

The first draft was revised after review:
- **Failure tolerance:** failure now requires falling more than 2.3 points below head-only, a tolerance estimated from stage-2B scores.
- **Minimum gain:** an eligible recipe needs a mean gain of at least +1.0 point.
- **New arm:** a conv2 norm cap replaces the constant `3e-5` arm.
- **Reporting and carry-forward:** failures are reported per backbone, and the selected recipe's gain is re-estimated on the development partition in stage 3.

Implemented: the configuration [`configs/transfer/ocf_stability.json`](../configs/transfer/ocf_stability.json), the [tolerance estimate](../configs/transfer/ocf_stability_failure_tolerance.json), the selection script [`scripts/select_ocf_stability.py`](../scripts/select_ocf_stability.py), and runner support. No stability cell has been run.

**Why this study**

[Stage 2B](OCF_STAGE2B_RESULTS.md) supported OCF over head-only training. But its locked recipe (constant `1e-4`, 20 epochs, 500 images per class) collapsed to 24% in one of nine BP-backbone cells. Stage 3 uses the protected assessment partition once, so its recipe must not fail this way. This study asks which declared change removes the failure while keeping OCF's gain, and it selects the stage-3 recipe.

Unlike the earlier screens, **every score comes from a validation split of the CIFAR-10 training partition**. The development partition is not loaded. It was used for stage-2A selection and stage-2B replication but never to choose among these candidates, and stage 3 uses it to re-estimate the selected recipe.

**Design check (exploratory; training partition only)**

[`scripts/design_check_ocf_stability.py`](../scripts/design_check_ocf_stability.py) ran three OCF arms ([archive](../runs/ocf_stability_design_check_20260913/manifest.json)):
- the stage-2B arm on the collapsed cell (`bp_s2` t8), reproduced;
- the stage-2B arm on a stable cell with the same backbone (`bp_s2` t7), reproduced;
- the collapsed cell again, without weight decay on the hidden blocks.

Both reproductions matched the stage-2B anchor hashes and final per-layer displacements exactly. Diagnostics were computed after every epoch on the first 2,000 examples of each training subset.
- **Classes covered:** the subset is ordered by class, so these examples cover classes 0–3 only.
- **Accuracy:** a relative trace; 0% or 25% means constant predictions.
- **Silence:** "never active" means never active on those four classes, which may overstate silence.

*Collapsed cell, stage-2B recipe*

| Epoch | Training accuracy (%) | fc3 units never active | fc3 norm / anchor | conv2 norm / anchor | conv3 units never active |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 64.2 | 0.089 | 1.00 | 1.00 | 0.00 |
| 5 | 45.4 | 0.692 | 0.50 | 1.13 | 0.00 |
| 10 | 34.2 | 0.912 | 0.37 | 1.22 | 0.02 |
| 12 | 28.9 | 0.872 | 0.33 | 1.42 | 0.06 |
| 16 | 14.1 | 0.958 | 0.29 | 2.24 | 0.33 |
| 20 | 22.8 | 0.969 | 0.26 | 2.59 | 0.36 |

*Stable cell, stage-2B recipe*

| Epoch | Training accuracy (%) | fc3 units never active | fc3 norm / anchor | conv2 norm / anchor | conv3 units never active |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 67.0 | 0.090 | 1.00 | 1.00 | 0.00 |
| 5 | 47.7 | 0.688 | 0.51 | 1.08 | 0.02 |
| 10 | 53.4 | 0.714 | 0.40 | 1.12 | 0.03 |
| 12 | 48.4 | 0.725 | 0.38 | 1.13 | 0.03 |
| 16 | 55.6 | 0.774 | 0.36 | 1.18 | 0.03 |
| 20 | 55.5 | 0.794 | 0.35 | 1.21 | 0.02 |

*Collapsed cell, no hidden weight decay*

| Epoch | Training accuracy (%) | fc3 units never active | fc3 norm / anchor | conv2 norm / anchor | conv3 units never active |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 64.2 | 0.089 | 1.00 | 1.00 | 0.00 |
| 5 | 40.8 | 0.939 | 1.02 | 1.20 | 0.00 |
| 10 | 29.2 | 0.994 | 1.03 | 1.78 | 0.00 |
| 12 | 0.3 | 0.991 | 1.04 | 2.29 | 0.34 |
| 16 | 0.0 | 0.999 | 1.04 | 2.38 | 0.42 |
| 20 | 25.0 | 0.999 | 1.04 | 2.39 | 0.42 |

- **fc3 shrinkage comes from weight decay; fc3 silencing does not.**
  - With the stage-2B optimizer, fc3's norm fell to about a third of its anchor value in both cells. This matches stage 2B, where fc3's relative displacement was 0.995–1.004 in every BP-backbone OCF run.
  - Once a unit is silent its OCF gradient is exactly zero, so Adam turns the coupled weight decay into full-sized steps towards zero.
  - Without hidden weight decay the norm stayed near 1.04, but silencing was faster.
- **The collapse is late convolutional growth.**
  - Both cells silenced most of fc3 early.
  - They separated after epoch 10. In the collapsed cell conv2's norm grew from 1.22 to 2.59 and conv3 units began dying. The stable cell's conv2 reached only 1.21.
- **Coupled weight decay was restraining that growth.** Without it, conv2 reached 1.78 by epoch 10 and predictions were constant by epoch 12. Removing hidden weight decay is therefore not a candidate.
- **Scope:** one backbone, two cells and one counterfactual. The check generates hypotheses; it does not test them.

**Questions**

1. Does a declared change remove OCF's late failure on BP-pretrained features while keeping a useful gain over head-only training?
2. Does constraining conv2's norm, the quantity the design check implicated, prevent the failure?
3. Does early stopping on held-out training data make a recipe reliable?
4. Which recipe goes to stage 3?

**Cells, data and training**

- **Cells:** the three stage-1 BP backbones × fresh target seeds 10–18, giving 27 cells at 500 images per class. No EBD or random backbones.
- **Seeds:** nine target seeds are kept. With six, the unchanged recipe's chance of staying within the failure cap at stage 2B's failure rate rises from 0.18 to 0.39.
- **Validation split:**
  - 500 images per class from the CIFAR-10 training partition, drawn with the declared seed label `ocf-stability-validation-v1`.
  - Split within each class into a stopping half and a scoring half (2,500 images each).
  - No target subset uses these images.
  - The development, assessment and official test partitions are not loaded, and the manifest records `development_evaluated: false`.
- **Training:** head warmup, Adam with coupled weight decay `1e-5`, batch size 16, hidden coefficient 0.1 and OCF decay 0.99, all as in stage 2B.
- **Evaluation:** the whole validation split at epochs 0, 2, …, 20, with metrics stored separately for each half.
- **Diagnostics:**
  - Health after each evaluation: never-active units and weight-norm ratios, on the first 500 validation images, which span all classes.
  - Trajectory alignment at epochs 0, 10 and 20.
  - Anchor alignment diagnostics are skipped.

**Arms**

| Arm | Change from the stage-2B recipe | Hypothesis tested |
| --- | --- | --- |
| `head_locked` | readout only, 10 epochs | reference for gains and failures |
| `ocf_constant` | none: constant `1e-4`, 20 epochs | reference; failure rate over more cells |
| `ocf_cosine` | cosine decay from `1e-4` to zero over the 20 epochs | late full-size steps drive the runaway |
| `ocf_conv2_norm_cap` | after every optimizer step, conv2 is rescaled so its norm stays at or below its anchor norm; Adam state is untouched | conv2 norm growth itself drives the failure |
| `ocf_fc3_only` | convolution blocks frozen; OCF on fc3 at `1e-4` | the runaway needs convolutional updates |

- **Why the norm cap is diagnosis-aligned.**
  - Every bias is frozen at zero: all three BP backbones were checked at steps 0 and 25,000, and a test covers it. The network is therefore positively homogeneous in each block's weights.
  - Rescaling conv2 scales the outputs but cannot change any prediction. The cap removes only the degree of freedom the design check implicated, and every conv2 direction stays reachable.
  - It changes only the training dynamics, through the scale of the outputs, the error signal and Adam's relative step size.
  - If the cap prevents the failure, conv2 norm growth is causal in those dynamics. If not, the growth was a symptom.
- **Why cosine replaces constant `3e-5`.** Both reduce step size, so the draft tested one intervention twice. The runaway starts after epoch 10. Cosine keeps full-sized early steps, where the stable cells gained, and shrinks only the late ones. A uniformly smaller rate also slows the early phase.
- **What the fc3-only arm can show.**
  - In the design check's all-layer runs, about 69% of fc3 units were never active (on classes 0–3) by epoch 5.
  - If fc3 silences similarly with frozen convolutions, this arm tests OCF on a largely silent fc3, not fc3 OCF in general.
  - Its result is reported and read together with its fc3 never-active trace.

**Recipes, gains and failures**

Each OCF arm yields two recipes:
- **Fixed:** the arm's state at epoch 20.
- **Early-stopped:** the state at the evaluated epoch (2 to 20) with the highest stopping-half accuracy, taking the earliest epoch on ties.

Both recipes are scored on the scoring half only.

- **Gain:** the recipe's scoring-half accuracy minus head-only's scoring-half accuracy at epoch 10 in the same cell, in points.
- **Failure:** a cell where the gain is below **−2.3 points**, so the recipe scores below head-only by more than evaluation noise.

**Failure tolerance (estimated before launch)**

[`scripts/estimate_ocf_failure_tolerance.py`](../scripts/estimate_ocf_failure_tolerance.py) uses the stage-2B development scores. For each BP-backbone cell it measures the standard error of the paired accuracy difference between an arm and head-only on a class-stratified half of 2,500 images, the size of this study's scoring half. It measures this two ways: analytically, from within-class variance of per-example paired correctness, and empirically, from 2,000 random stratified halvings. The results are stored in [`configs/transfer/ocf_stability_failure_tolerance.json`](../configs/transfer/ocf_stability_failure_tolerance.json).

- **OCF minus head-only (eight stable cells):** paired SE 1.03–1.11 points.
  - Pairing reduces noise little, because 27–30% of examples change correctness between OCF and head-only.
  - BP and E[J]Σ against head-only give 0.94–1.08 points.
- **Tolerance:** twice the largest stable OCF value (1.113), rounded up: **2.3 points**. A cell whose true gain is zero registers a failure about 2% of the time.

Chance that the failure cap (at most 1 failure in 27 cells) rules out a recipe, assuming normal errors and independent cells:

| True gain per cell (points) | Between-cell SD of true gain | Failure below 0 (first draft) | Failure below −2.3 (this protocol) |
| ---: | ---: | ---: | ---: |
| 0 | 0 | 1.00 | 0.10 |
| +1 | 0 | 0.97 | 0.001 |
| +1 | 1 | 0.996 | 0.05 |
| +2 | 0 | 0.26 | < 0.001 |
| +2 | 1 | 0.72 | 0.001 |
| +5 | 1 | < 0.001 | < 0.001 |

- **Sensitivity is kept.** A stage-2B-style collapse (−21.8 points) is flagged with certainty. At stage 2B's failure rate (1 in 9), the unchanged recipe stays within the cap with probability 0.18.
- **The model's independence assumption does not hold exactly.** The cells share three backbones and one scoring half, so real failure counts are more variable than this table assumes.

**Declared selection rule**

`scripts/select_ocf_stability.py` applies the rule and writes `runs/ocf_stability/selection.json` once, after the audit passes. It refuses to run if the tolerance in the configuration differs from its hashed estimate.

1. **Ineligible:**
   - both recipes of an arm with any non-finite run;
   - any recipe with more than 1 failure in 27 cells;
   - any recipe with a mean gain below **+1.0 point**, the project's practical usefulness margin from stages 1 and 2B.
2. **Selected:** the eligible recipe with the highest mean gain.
3. **Ties:** among recipes within 0.25 point of that mean, prefer fewer failures, then the fixed recipe over the early-stopped one, then the arm order above.
4. **No eligible recipe:** stage 3 is not declared with an OCF recipe from this study, and the failure is reported.

The minimum gain closes a gap the tolerance opens. A recipe near zero gain would record few failures, and without a minimum it could be selected when every better recipe fails.

**Reporting (descriptive, no thresholds)**

- **Per backbone:** failures and mean gain for every recipe, alongside the totals over 27 cells. Nine cells share each backbone, so failures may cluster, and a count out of 27 overstates the independent evidence.
- **Gains:** mean, median, 10th percentile and minimum; paired differences from `ocf_constant`; early-stopping epochs chosen.
- **Health** at every evaluated epoch for every arm:
  - fc3 and conv3 never-active units, and fc3 and conv2 norm ratios;
  - values for failed cells;
  - the norm-cap arm's projection counts, compared with conv2 growth in the uncapped arms.
- **Trajectory alignment** at epochs 0, 10 and 20.

**What carries forward**

- **OCF recipe:** the selected arm, fixed or early-stopped, becomes stage 3's OCF recipe. An early-stopped recipe stops on this study's stopping half.
- **Gain estimate:** the selection-time gain is not carried forward. Eight recipes are ranked on one scoring half, so the winner's mean gain is optimistic. Stage 3 re-estimates the selected recipe's gain against head-only on the development partition with fresh target seeds, before the locked assessment-partition comparison.
- **Stage-3 protocol:** stage 3 needs its own protocol, covering review of the assessment evaluator, the head-only reference and a BP comparator, including BP's optimizer settings. This study does not tune BP.

**Budget**

About 9.7 hours on the RTX 5070: 27 cells × (head-only about 75 s + four OCF arms about 300 s each), estimated from stage-2B timings. The norm projection adds negligible time.

**Limits**

- **Scope:** one architecture and dataset pair, and BP backbones only.
- **Failure counts:** 27 cells nested in three backbones give coarse, clustered counts; zero failures does not establish a zero rate.
- **Tolerance:** estimated from stage-2B OCF on the development partition; the candidate recipes may disagree with head-only on more or fewer examples.
- **Norm cap:** the cap sits at the anchor norm. A cap that allows some growth is not tested.
- **Design check:** one backbone and one counterfactual.
- **Validation split:** it is held-out training-partition data, not an independent test set.

**Implementation and checks**

- **Runner additions:** these leave existing protocols on their original code paths.
  - A validation split with stopping and scoring halves, excluded from every target subset.
  - Per-arm cosine schedules, hidden weight-decay overrides (used only in the design check) and norm caps (`project_norm` in `transfer.py`).
  - Optional per-epoch health diagnostics.
  - Validation-mode records store `final_validation`, `validation_activity`, per-half metrics and norm-cap projection counts.
- **Audit:** the audit script verifies the validation split against the archived runner and recomputes per-half final metrics from saved scores.
- **Checks run for the first draft:**
  - Rerunning stage-2B cell `bp_s2` t8 (head-only and OCF arms) with the modified runner reproduced the stored anchor, records and saved scores exactly, including the collapse to 23.98%.
  - Re-auditing stage 1, the gate screen, stage 2A and stage 2B with the updated audit reproduced their stored audit records exactly.
  - A GPU smoke run of the validation split, cosine schedule, weight-decay override, health diagnostics, resume, audit and selection passed ([archive](../runs/ocf_stability_smoke_20260913/manifest.json)).
- **Checks for this revision:**
  - Unit tests cover the norm projection, the zero-bias homogeneity, norm-cap validation, a CPU run of an OCF arm under a binding conv2 cap with a cosine schedule and validation halves, and the selection rule's tolerance, minimum gain, per-backbone counts and hash check.
  - The full suite passes on GPU (82 tests) and on CPU (70 tests, 12 CUDA skips).
  - The revised configuration validates, its tolerance matches the hashed estimate, and the runner diff adds only the norm-cap code, which runs only for arms that declare a cap.
  - The GPU smoke run predates the norm cap and the new selection rule, so a smoke run of the revised configuration is the first step at launch.
