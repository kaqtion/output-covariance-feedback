**OCF stage 3B — draft protocol, 15 September 2026**

**Status: draft for review, not locked.**
- The runner changes, protected evaluator, audit changes and configuration do not exist yet, and nothing has loaded the assessment partition. The analysis script is drafted, with tests.
- The protocol locks only when all of these hold:
  1. this document is approved;
  2. the items under "Implementation before locking" are built and tested;
  3. a smoke run on non-assessment data passes;
  4. a launch record hashes everything before the run folder exists.
- After launch this document is not edited; results go into a separate results document.

**Purpose.** Stage 3B is the project's single comparison on the protected assessment partition. It tests claims 2 and 3 of [Claims and theory](OCF_CLAIMS_AND_THEORY.md), using only the contrasts that decide them.

Claim 1 (EBD's failure) is not retested: native EBD ended 13.6–21.3 points below head-only in two declared stages, in every cell.

**Cells and data**

- **Backbones:** the three BP CIFAR-100 backbones (`runs/bp_backbone_cifar100_s{1,2,3}`, step 25,000).
- **Cells:** target seeds 31–42, giving 36 cells, each with 500 images per class from the training partition. Seeds 1–30 were used by earlier stages and checks.
- **Validation split (stopping only):** 1,000 images per class from the training partition, seed label `ocf-stage3b-validation-v1`. It is excluded from every subset and used only by the stopping rule, which reads accuracy on all 10,000 images.
- **Assessment partition:** all 5,000 images, scored once per run, after training, on the model the run retained.
- **Not loaded:** the development partition and the official test set.
- **Shared settings, as in stage 3A:**
  - head warmup of 30 epochs at `1e-3` on frozen features;
  - batch 16 and mean squared error on one-hot targets;
  - Adam with betas (0.9, 0.999) and ε 10⁻⁸, float64;
  - OCF covariance decay 0.99 and hidden coefficient 0.1.

**Arms and locked recipes**

| Arm | Rule and trainable layers | Learning rate and schedule | Weight decay | Horizon | Where the recipe comes from |
| --- | --- | --- | --- | ---: | --- |
| `head_only` | Readout only | `1e-4`, constant | Coupled `1e-5` | 10 | Stages 2B–3A reference |
| `fc3_bp` | BP on fc3 and the readout; conv1–conv3 frozen | `1e-4`, constant | None | 40 | Selected in the [fc3 quick check](OCF_QUICK_CHECKS_20260915.md) |
| `fc3_ocf` | OCF on fc3, exact gradient on the readout; conv1–conv3 frozen | `3e-4`, constant | None | 40 | Selected in the fc3 quick check |
| `full_bp` | BP on all layers | `1e-4`, constant | None | 40 | Matched to `fc3_bp`, so its difference from `fc3_bp` isolates the convolutions |
| `full_ocf_cosine` | OCF on all hidden layers, exact gradient on the readout | Cosine decay from `1e-4` over 20 epochs | Coupled `1e-5` | 20 | Selected in the [stability study](OCF_STABILITY_RESULTS.md); re-estimated in [stage 3A](OCF_STAGE3A_RESULTS.md) |

"None" means no weight decay on any parameter, readout included.

**Training, stopping and the protected evaluation**

1. **Validation curve.** Each run evaluates the validation split at epochs 0, 2, …, up to its horizon, with health diagnostics on the first 500 validation images.
2. **Stopped epoch.** Among the evaluated epochs from 2 to the horizon, the stopped epoch has the highest validation accuracy, earliest on ties. The run keeps a copy of its weights at that epoch.
3. **Assessment scoring.** After training, the protected evaluator scores the retained weights on the assessment partition exactly once, then saves the scores and records the metrics.
4. **Non-finite runs.**
   - A run that later becomes non-finite keeps its best finite stopping-epoch model.
   - A run with no finite model at any stopping epoch gets no assessment evaluation and scores chance accuracy (10%) in every contrast.

**Hypotheses and decision rules**

All contrasts use assessment accuracy in points, paired by cell, with Student t intervals across the 36 cells. Per-backbone means are reported alongside.

| Hypothesis | Contrast | Decision rule | Claim |
| --- | --- | --- | --- |
| **H2**, equivalence at fc3 | `fc3_ocf` − `fc3_bp` | **Equivalent** if the 90% interval lies strictly within ±0.5 point: two one-sided tests at 5%. Otherwise, if the 95% interval excludes zero, "fc3-only OCF ahead" or "fc3-only BP ahead"; if not, "equivalence not shown" | Claim 2 is supported if H2 reads "equivalent" |
| **H3a**, BP gains from the convolutions | `full_bp` − `fc3_bp` | Supported if the 95% interval lies above zero | Claim 3 is supported if H3a and H3b are both supported |
| **H3b**, BP gains more than OCF from the convolutions | (`full_bp` − `fc3_bp`) − (`full_ocf_cosine` − `fc3_ocf`), per cell | Supported if the 95% interval lies above zero | Claim 3, with H3a |
| H3c, reading only | `full_ocf_cosine` − `fc3_ocf` | Read against a 0.5-point margin, with the stage-3A wording: fc3-only OCF ahead; all-layer OCF ahead by at least the margin; all-layer OCF ahead by less than the margin; no advantage of the margin or more; or inconclusive | Reported; decides nothing |

- **Failures:** a run fails if its assessment accuracy is more than 1.6 points below head-only's in the same cell, or if it has no finite model. This tolerance is the stage-3A rule for 5,000 images. Failures are reported per arm and backbone. They enter the contrasts through their scores, and do not change the decision rules.
- **Multiplicity:** three decision tests across two claims, each fixed in advance. No adjustment.
- **Analysis script:** [`scripts/analyze_ocf_stage3b.py`](../scripts/analyze_ocf_stage3b.py) implements these rules. It requires a completed, audited run with a verified assessment unlock and exactly one assessment evaluation per run. It recomputes every stopped epoch from the validation curve, refuses mismatches, and writes `analysis.json` once. Tests are in [`tests/test_ebd_stage3b_analysis.py`](../tests/test_ebd_stage3b_analysis.py).

**Descriptive reporting (no thresholds)**

- Mean assessment accuracy per arm, and each arm's gain over head-only.
- `full_bp` − `full_ocf_cosine`, the overall gap.
- Stopped epochs: mean, and how many runs stopped at the horizon.
- Health at the stopped epoch: fc3 never-active units, fc3 and conv2 norm ratios.
- Per-cell and per-backbone tables.

**What the paper says for each outcome**

| Outcome | Wording |
| --- | --- |
| H2 equivalent | "fc3-only OCF and fc3-only BP were equivalent within 0.5 point on the protected assessment partition (difference d, 90% interval [l, u])." |
| H2 fc3-only BP ahead | Claim 2 becomes "close to BP but below it": "At fc3, BP led OCF by d points [95% interval]." |
| H2 fc3-only OCF ahead | Claim 2 becomes "at least as good as BP at fc3", with the difference and interval, and the caveat that the fc3 recipes were selected on a small exploratory check. |
| H2 equivalence not shown | "The comparison could not establish equivalence within 0.5 point (difference d, 90% interval [l, u])." Claim 2 is reported as unresolved. |
| H3a and H3b supported | "Adapting the convolutions added a points for BP and o points for OCF; BP's gain exceeded OCF's by d [95% interval]." |
| H3a supported, H3b not | "BP gained from adapting the convolutions, but the difference from OCF's gain was not resolved." |
| H3a not supported | "BP's gain from adapting the convolutions did not replicate on the assessment partition." The development-partition result (+1.44) is reported as earlier evidence, and claim 3 is withdrawn as stated. |

**Precision (planning values)**

Standard deviations of the per-cell differences, from earlier runs:
- `fc3_ocf` − `fc3_bp`: 0.87 point (fc3 quick check, 9 cells).
- Full BP minus fc3-only BP: 0.65 (follow-up, 27 cells).
- All-layer OCF minus fc3-only OCF: 1.18.
- Their difference-in-differences: 1.43 (stage 3A and the follow-up).

The follow-up and stage 3A scored the development partition, which has 5,000 images like the assessment partition. The powers below treat these values as exact.

| Probability of the decisive outcome | 27 cells | **36 cells** | 45 cells |
| --- | ---: | ---: | ---: |
| H2 equivalent, if the true difference is 0 (SD 0.87) | 0.82 | **0.93** | 0.98 |
| H2 equivalent, if the true difference is 0.2 | 0.55 | **0.67** | 0.75 |
| H2 equivalent, if the true difference is 0 and SD is 1.0 | 0.63 | **0.81** | 0.91 |
| H3a supported, if BP's gain is 1.0 | 1.00 | **1.00** | 1.00 |
| H3b supported, if the difference is 1.0 | 0.94 | **0.99** | 1.00 |
| H3b supported, if the difference is 0.7 | 0.69 | **0.82** | 0.90 |
| H3c upper bound below 0.5, if OCF's convolution gain is 0 | 0.56 | **0.69** | 0.79 |

36 cells gives H2, the most fragile test, a good chance of success when the rules are truly equal. With 27 cells the chance drops to 0.63 if the spread is 1.0.

**Budget (estimate; the smoke run measures it)**

Per cell, about 16 minutes:
- full BP: about 6 minutes for 40 epochs;
- all-layer OCF: about 4.5 minutes;
- the two fc3 arms: 1–1.5 minutes each, using cached conv3 features;
- head-only: about 1 minute;
- anchor, evaluations and assessment scoring: 2–3 minutes.

For 36 cells that is roughly 9–10 hours in one process. Without cached features, the fc3 arms add about 13 minutes per cell.

**Implementation before locking**

1. **Runner** (existing behaviour unchanged when the options are unused; each with tests):
   - an arm-level `weight_decay` applying to every parameter;
   - validation stopping that keeps the weights at the stopped epoch;
   - a final-evaluation hook that passes the retained model to the protected evaluator;
   - a cached-trunk path for arms with conv1–conv3 frozen, tested for exact agreement with the uncached path. The fc3 quick check matched to 6 × 10⁻¹⁵.
2. **Protected evaluator:**
   - It is the only code path that may load assessment images or labels; the data module keeps refusing assessment access everywhere else.
   - It unlocks only with a stage-3B unlock record naming the launch record's hash and the protocol hash, and the running protocol and code must match both.
   - An append-only access log in the run folder permits one assessment evaluation per (cell, arm) and refuses repeats.
   - Smoke runs cannot unlock it: they substitute a second validation split, so the whole path is exercised without assessment data.
3. **Audit:**
   - verify the unlock and launch records and the one-evaluation-per-run log;
   - recompute assessment metrics from saved scores and stopped epochs from validation curves;
   - confirm that subsets exclude the validation split and that neither the development partition nor the official test set was loaded.
4. **Analysis:** the drafted script and tests, finalized against the implemented record format.
5. **Launch:**
   - a GPU smoke run using the substitute evaluator;
   - the launch record, hashing this document, the configuration, the runner code, the evaluator, and the audit and analysis scripts, written before the run folder exists;
   - a pre-launch hash check.
6. **Operations:**
   - **Windows updates:** pause them for the run (the follow-up was cut short by an update restart), and confirm that GPU PyTorch imports.
   - **Resume policy:** a run whose assessment evaluation is logged is never repeated. An unfinished run restarts from scratch with identical protocol and code.

**Limits**

- **Recipe selection:**
  - The fc3 recipes come from an exploratory 9-cell check.
  - `full_bp` is matched to `fc3_bp`, not tuned. If it is under-tuned, H3a and H3b are biased against claim 3, which is conservative.
  - `full_ocf_cosine` keeps its own selected recipe (cosine schedule, coupled decay). H3b and H3c therefore compare each OCF configuration at its best-known recipe, not at matched recipes.
- **Horizon:** 40 epochs may still limit BP; runs that stop at the horizon are reported.
- **Nesting:** the 36 cells are nested in three backbones, and the intervals treat cells as independent.
- **Margin:** 0.5 point is a practical choice, about 6% of the gain over head-only.
- **Scope:** one architecture, one transfer pair and 500 images per class. EBD-pretrained and random backbones are not included.

**Open choices for review**

1. **Cells:** 36 (recommended; about 10 GPU hours) or 27 (about 7 hours, weaker H2).
2. **All-layer OCF:** keep it at its own selected recipe (current draft), or add a matched all-layer OCF arm (`3e-4`, no decay, validation stopping). A matched arm would make H3b compare layers alone, at about 5 more minutes per cell.
3. **Equivalence margin:** 0.5 point.
4. **Full BP learning rate:** matched to fc3-only BP (current draft, conservative), or chosen first in a short non-assessment check.
