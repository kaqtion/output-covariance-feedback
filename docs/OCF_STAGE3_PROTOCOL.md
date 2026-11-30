**OCF stage 3 — protocol, 14 September 2026**

**Status.** Approved for launch on 14 September 2026, after a GPU smoke check and a hashed [launch record](../configs/transfer/ocf_stage3a_launch_record.json). The record hashes this document, so it is not edited after launch; progress and results are reported in the README and a separate results document.
- **Stage 3A (post-selection re-estimation on the development partition):** specified and implemented here, with the configuration [`configs/transfer/ocf_stage3a.json`](../configs/transfer/ocf_stage3a.json), the analysis script [`scripts/analyze_ocf_stage3a.py`](../scripts/analyze_ocf_stage3a.py) and tests.
- **Stage 3B (protected assessment comparison):** outlined only. The assessment partition stays untouched: no code loads it, and the data module refuses assessment access.

**Decisions carried in (14 September)**

- **Primary OCF recipe:** all-layer OCF with cosine decay from `1e-4`, fixed at epoch 20. This was the [stability study's](OCF_STABILITY_RESULTS.md) declared selection.
- **Secondary OCF recipe:** fc3-only OCF at constant `1e-4`, epoch 20. It is added for its stability (no failures in 27 cells) and because the stability study could not distinguish its gain from cosine's. It is an addition to the declared selection, not a replacement.
- **Comparators:** head-only (the reference) and BP.
- **Carry-forward:** the stability study's selection-time gain (+8.56 points) is not carried forward.
- **Scope:** longer or full-data training and a ResNet are separate later studies, not part of stage 3.

**Stage 3A — post-selection re-estimation on the development partition**

*Questions*

1. What is the selected recipe's gain over head-only on fresh cells, free of the stability study's winner's-curse bias?
2. Is it reliable on fresh cells?
3. Does the all-layer recipe beat the fc3-only recipe?
4. How far is OCF from BP?

*Cells, data and training*

- **Cells:** the three BP backbones × fresh target seeds 19–27, giving 27 cells at 500 images per class drawn from the training partition. Seeds 1–18 were used by earlier stages.
- **Evaluation:** the complete CIFAR-10 development partition (5,000 images) at epochs 0, 2, …, 20, 25 and 30.
- **Diagnostics:** health (never-active units and weight-norm ratios) on the first 500 development images at every evaluated epoch, and trajectory alignment at epochs 0, 10 and 20. Anchor alignment diagnostics are skipped.
- **Training settings:** head warmup, Adam with coupled weight decay `1e-5`, batch size 16, hidden coefficient 0.1 and OCF decay 0.99, all as in stages 2B and the stability study.
- **Role of the development partition: a post-selection re-estimation, not an independent holdout.**
  - The partition was not used to choose among the stability candidates, so the estimate avoids that selection's winner's-curse bias.
  - It was used for stage-2A recipe selection and stage-2B replication, and stage-2B results on it motivated the stability study, so earlier choices depended on it.
  - Only stage 3B's assessment partition is an independent holdout.

*Arms*

| Arm | Rule and recipe | Role |
| --- | --- | --- |
| `head_locked` | readout only, `1e-4`, epoch 10 | reference |
| `bp_locked` | BP, constant `1e-4`, epoch 30 | comparator (selected in stage 2A, replicated in 2B) |
| `ocf_cosine` | all-layer OCF, cosine decay from `1e-4`, epoch 20 | primary |
| `ocf_fc3_only` | OCF on fc3 with convolutions frozen, constant `1e-4`, epoch 20 | secondary |

*Declared endpoints* (all computed on development accuracy at each arm's final epoch, paired by cell)

1. **Primary:** `ocf_cosine` minus `head_locked`. Supported if the mean is at least +1.0 point and the gain is positive in at least 21 of 27 cells, the same 7-in-9 proportion used in stages 1 and 2B.
2. **Reliability:**
   - A failure is a cell where an OCF recipe scores more than **1.6 points** below head-only.
   - The tolerance applies the stability study's rule to 5,000 images: its largest stable paired standard error (1.113 points on 2,500 images, from the hashed [estimate](../configs/transfer/ocf_stability_failure_tolerance.json)) is divided by √2, doubled, and rounded up to 0.1 point. The analysis script recomputes it from the estimate and checks the hash.
   - Failures are reported per backbone for both OCF recipes, with whether each meets the stability study's cap of at most 1 failure.
3. **Secondary:**
   - *fc3-only against head-only:* mean, positive cells and failures.
   - *All-layer against fc3-only recipe:* `ocf_cosine` minus `ocf_fc3_only`, with a 95% t interval across cells, read against a 0.5-point margin:
     - fc3-only recipe ahead, if the interval lies below zero;
     - all-layer recipe ahead by at least the margin on average, if the interval lies above zero and the mean is at least 0.5;
     - all-layer recipe ahead by less than the margin, if the interval lies above zero but the mean is below 0.5;
     - no addition of the margin or more, if the interval includes zero and lies below 0.5;
     - inconclusive, otherwise.

     With about 2 points of per-cell spread, the interval's half-width will be near 0.8 point, so "inconclusive" is likely unless the true difference exceeds about 1 point. The interval treats cells as independent although they share three backbones, so per-backbone means are reported alongside.
   - *BP:* BP minus `ocf_cosine` and BP minus head-only, descriptive.
4. **Condition for stage 3B:** stage 3B is declared for OCF only if the primary endpoint is supported. The reliability endpoint, the all-layer-versus-fc3-only reading and the later studies below determine which recipes it carries.

*Descriptive reporting (no thresholds)*

- Mean development accuracy by epoch for every arm, and per-cell and per-backbone tables.
- Health at the final epoch for every arm: fc3 and conv3 never-active units, conv2 and fc3 norm ratios. These show whether stage-2B-style silencing and conv2 growth recur.
- Trajectory alignment for the OCF arms.

*Budget*

About 7.5 hours on the RTX 5070: 27 cells × (head-only about 75 s + BP about 305 s + two OCF arms about 300 s each), estimated from stage-2B and stability-study timings.

*Limits*

- **Not an independent holdout:** the development partition is on its third use and shaped earlier choices. Stage 3A re-estimates the selected recipe after selection; it does not confirm it independently.
- **Nesting:** target seeds are nested in three backbones.
- **Recipe contrast:** the fc3-only recipe uses a constant learning rate and the all-layer recipe a cosine schedule. The contrast compares the two recipes; it does not isolate the layers adapted.
- **BP may be undertrained:** BP was still improving at its locked epoch in stage 2B (52.79% at epoch 10, 53.79% at 20, 54.54% at 30), so the locked recipe may understate its converged accuracy.
- **Scope:** one architecture and 500 images per class.

**Stage 3B — protected assessment comparison (outline; not implemented)**

- **What it is:** a single locked evaluation of the final recipes on the assessment partition (5,000 images), the only independent holdout.
- **Prerequisites:** it needs its own protocol and hashed launch record. It also needs a separately reviewed evaluator: the only code path allowed to read assessment labels, used once after training, and audited.
- **Sequencing:** the assessment partition can be used once, so stage 3B should run last, on the final claim. If longer training, full data or ResNet become part of that claim, they belong in it.

**Separate later studies: fuller training, full data and ResNet**

These are not part of stage 3; each needs its own protocol.

*Training to convergence and on the full training partition (proposed stage 4)*

- **What the current budgets mean:**
  - Cosine OCF anneals to a zero learning rate by epoch 20, and in the stability study its scoring-half accuracy rose only 0.14 point after epoch 16.
  - fc3-only OCF was flat from epoch 10, and head-only from epoch 2.
  - BP is the rule still improving at its locked budget.
- **What fuller training tests:**
  - Whether BP's lead grows when BP is trained to convergence.
  - Whether OCF stays stable over longer high-learning-rate phases. Both collapses in the stability study were late-training events, so this must be measured, not assumed.
  - Whether the gains hold with far more target data. At 500 images per class, all rules are data-limited.
- **Design sketch:**
  - Every rule gets a cosine schedule over a longer budget (for example, 60 epochs at 500 images per class), plus a full-data condition on the training partition minus a validation split.
  - One stopping rule for all rules: the epoch with the best stopping-half validation accuracy.
  - Recipes are selected on the validation split and gains estimated on the development partition.
- **Cost:** full data means about seven times more updates per epoch (35,000 images instead of 5,000), so a 20-epoch OCF run takes about 30 minutes in the current float64 setup.

*Architecture generality with a CIFAR ResNet (proposed stage 5)*

- **What it needs:**
  - A CIFAR ResNet (for example, ResNet-18 or -20) that exposes per-layer caches.
  - Three BP-pretrained backbones on CIFAR-100, which needs a source-training path for the new model; the current one is pinned to this CNN.
  - OCF feedback for the convolutions inside residual blocks.
  - A declared treatment of BatchNorm: freeze its statistics and affine parameters, or adapt them by a stated rule.
  - A test that single-example broadcast gradients reproduce backpropagation, as exists for the current CNN.
- **What changes:**
  - BatchNorm and nonzero biases break the positive homogeneity used to interpret the norm cap.
  - Residual paths let the output depend on each activity through several routes. OCF's covariance target is still defined, but how well OCF estimates it must be rechecked.
  - Float32 will be needed for practical run times.
- **First step:** an exploratory design check on one backbone. It asks whether OCF adapts a pretrained ResNet stably, and which blocks carry the gain (all blocks, the last stage, or the head only), since fc3 carried nearly all of the gain in this CNN.

**Implementation and checks for stage 3A**

- **No runner changes:** stage 3A uses existing features (development-partition evaluation, cosine schedule, frozen blocks, health diagnostics).
- **Analysis script:** `scripts/analyze_ocf_stage3a.py` implements the declared endpoints. It checks the tolerance hash, recomputes the tolerance, refuses to overwrite its output, and requires an audited run that did not evaluate the assessment or official test partitions.
- **Tests:** unit tests cover the tolerance recomputation, the t quantile, every declared reading of the all-layer-versus-fc3-only contrast, and the analysis on synthetic records. The full suite passes on GPU (85 tests) and on CPU (73 tests, 12 CUDA skips).
- **Launch:** a short GPU smoke run of the configuration, then the hashed launch record written before `runs/ocf_stage3a` exists, then a pre-launch check of every recorded hash, as for the stability study.
