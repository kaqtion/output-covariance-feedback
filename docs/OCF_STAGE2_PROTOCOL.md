**OCF stage 2 — protocol, 12 September 2026**

**Status.** Stage 2A is fixed as of 12 September 2026, after the design check below. Stage 2B is locked mechanically: [`scripts/select_stage2_recipes.py`](../scripts/select_stage2_recipes.py) applies the declared 2A selection rules and the functional EBD-source gate to [`configs/transfer/ocf_stage2b_design.json`](../configs/transfer/ocf_stage2b_design.json), writing `configs/transfer/ocf_stage2b.json` before any 2B run.

[Stage 1](OCF_REPLICATION_STAGE1_RESULTS.md) supported output-covariance feedback (OCF) over head-only training (+1.46 points, 9/9 cells) but left four gaps: BP at `1e-4` stayed 1.32 points ahead; OCF at `1e-4` was unstable; OCF's conv3 alignment averaged zero; and the evidence covered only 100 images per class, BP backbones and the development partition.

**Questions**

1. **Gap.** Does a longer horizon or a displacement bound let OCF close the gap to tuned BP?
2. **Attribution.** Does conv3's poor alignment cost accuracy, and which blocks carry OCF's gain?
3. **Approximation and preconditioning.** How much is lost by estimating the preconditioned Jacobian from forward covariance, and how much by the covariance preconditioning itself?
4. **Learned feedback.** Does OCF beat a direct Kolen–Pollack-style learned feedback?
5. **Generalization.** Does the locked recipe hold at 500 images per class, on fresh target subsets, and on EBD-pretrained backbones, where the plan's cross-rule interaction can be computed?

**Design check before fixing stage 2A**

Two review changes were tested before fixing the protocol ([archive](../runs/stage2_design_checks_20260912/manifest.json)).

*Change 1: replace the plain mean-Jacobian comparator with a covariance-preconditioned Jacobian oracle.* All nine stage-1 BP anchors were rebuilt, and each matched its stored hash. On their training subsets:

| Measure (mean over 9 anchors) | conv1 | conv2 | conv3 | fc3 |
| --- | ---: | ---: | ---: | ---: |
| Feedback similarity, OCF vs E[J]Σ | 0.875 | 0.848 | 0.914 | 1.000 |
| Feedback similarity, OCF vs E[J] | 0.231 | 0.258 | 0.369 | 0.240 |
| Cosine with task gradient, OCF | +0.265 | +0.172 | −0.005 | +0.347 |
| Cosine with task gradient, E[J]Σ | +0.253 | +0.186 | −0.131 | +0.347 |
| Cosine with task gradient, E[J] | +0.237 | +0.290 | +0.003 | +1.000 |

Ten-epoch adaptation on three cells gave mean final development accuracy of 41.71% for E[J]Σ and 41.17% for E[J] at `1e-5`, against 41.35% for stage-1 OCF and 40.21% for head-only. At `1e-4`, E[J] reached 42.08% (BP 42.56%), while E[J]Σ fell to 29.84% fixed and 19.83% refreshed every epoch (stage-1 OCF 39.83%).

**Decision: add the preconditioned oracle, keep the plain one, do not replace.** E[J]Σ is OCF's population target and is closely matched by OCF, so OCF versus E[J]Σ isolates the cost of estimation. E[J] versus E[J]Σ isolates the preconditioning, which the check identifies as the obstacle to larger steps; replacing E[J] would remove that contrast. Refreshing the preconditioned oracle made it worse, so both oracles are fixed at the anchor. The check also shows that even the exact mean Jacobian has zero average alignment in conv3 (negative in 5/9 anchors), so conv3's weakness is not specific to OCF's estimate.

*Change 2: define the EBD-source gate functionally.* This cannot be tested until EBD backbones exist, and it improves the design on inspection. The draft gate relied partly on a 5% CIFAR-100 accuracy threshold (chance is 1%), which does not measure the property the interaction needs. It also measured transfer on the stage-2B endpoint cells against a single random seed, and it did not test for EBD's known failure mode, activity suppression. **Decision: adopt the functional gate below.** Its thresholds were fixed before any EBD backbone result was observed.

**Stage 2A — selection and attribution (fixed)**

Backbones are the three stage-1 BP checkpoints and the seed-311 random initialization, unchanged. Cells use 100 images per class with **fresh target seeds 4, 5 and 6** (new subsets, heads and orders; subsets may share images with stage 1): nine BP-backbone cells and three random-backbone cells. Head warmup and optimizer settings match stage 1, with **30 adaptation epochs** and evaluation on the complete CIFAR-10 development partition at epochs 0, 5, 10, 20 and 30. Configuration: [`configs/transfer/ocf_stage2a.json`](../configs/transfer/ocf_stage2a.json).

| Arm | Hidden-layer rule | Learning rate | Question |
| --- | --- | --- | --- |
| `head_only` | readout only | `1e-4` | reference |
| `bp_lr{1e-5,3e-5,1e-4}` | backpropagation | three rates | 1 |
| `ocf_lr{1e-5,3e-5,1e-4}` | OCF, all hidden blocks | three rates | 1 |
| `ocf_lr1e-4_ball{0.10,0.25}` | OCF with a per-block displacement ball | `1e-4` | 1 |
| `ocf_lr1e-5_conv3_frozen` | OCF, conv3 frozen | `1e-5` | 2 |
| `ocf_lr1e-5_fc3_only` | OCF on fc3, convolutions frozen | `1e-5` | 2 |
| `hybrid_ocf_lr1e-5_conv3_bp` | OCF, except conv3 by backpropagation (hybrid) | `1e-5` | 2 |
| `jacfb_lr{1e-5,1e-4}` | fixed mean-Jacobian feedback E[J] | two rates | 3 |
| `jacpre_lr{1e-5,1e-4}` | fixed preconditioned Jacobian feedback E[J]Σ | two rates | 3 |
| `dkp_lr{1e-5,1e-4}` | DKP-style learned direct feedback | two rates | 4 |

Random-backbone cells run `head_only` and the three BP and three OCF rates. Anchor alignment additionally records E[J], E[J]Σ and their feedback similarity to OCF.

**Rule definitions**

- *Displacement ball.* After each optimizer step, each trainable hidden block is projected onto ‖W − W_anchor‖ ≤ ρ‖W_anchor‖ with ρ = 0.10 or 0.25; Adam moments are left unchanged. The radii come from stage-1 drift over 10 epochs: BP at `1e-4` moved convolution blocks by at most 8% and fc3 by 26%; OCF at `1e-4` moved conv2 by 21% and fc3 by 61%.
- *Frozen blocks.* Listed hidden weights receive no gradient, so their weights and Adam state are unchanged.
- *Hybrid conv3.* Conv3 receives its backpropagated task gradient; other hidden blocks receive OCF. Labeled hybrid.
- *Jacobian oracles.* At the post-warmup anchor, E[J] is the training-subset mean of ∂ŷ/∂h_k, computed by automatic differentiation; E[J]Σ multiplies it by the centered activity covariance without forming Σ. Both are fixed thereafter. They use downstream derivatives once and are not local adaptation procedures. E[J] resembles rebuilding feedback from the pretrained forward pathway but is not a reproduction of feedback-weight matching.
- *DKP-style learned feedback.* F_k starts at the DFA matrix and after each step becomes 0.99·F_k − 0.01·eᵀh_k/B, tracking the negative uncentered error/activity moment that direct Kolen–Pollack accumulates. This is our port, not the published implementation.
- *Trajectory alignment.* For OCF, Jacobian-oracle and DKP arms, cosines between each block's current broadcast gradient and the task gradient on four fixed training batches of 64, at epochs 0, 10 and 30.

**Stage 2A selection rules**

A recipe is an arm plus an epoch from {10, 20, 30}. Each family's recipe is the candidate with the highest mean development accuracy over the nine BP-backbone cells; within 0.10 point, prefer the lower learning rate, then the earlier epoch, then the listed order.

- **Families:**
  - OCF: the three rates, both balls, conv3-frozen and fc3-only (all local variants).
  - BP: the three rates.
  - Head-only: its epoch.
  - DKP, E[J] and E[J]Σ: two rates each.
- **Failure controls:** native EBD at `3e-5` and DFA at `1e-5` for 10 epochs, the best stage-1 settings.

**Stage 2A decisions (descriptive, paired over the nine BP cells)**

- **Gap:** selected OCF minus selected BP. If at least −0.5 point, stage 2B adds OCF-versus-BP noninferiority with a 1.0-point margin as a secondary endpoint.
- **Attribution** at `1e-5`, epoch 30: conv3-frozen minus OCF, hybrid minus OCF, fc3-only minus head-only. A difference "matters" if it is at least 0.5 point with the same sign in at least 7/9 cells.
- **Estimation:** E[J]Σ minus OCF at matched rate and epoch. **Preconditioning:** E[J] minus E[J]Σ. **Learned feedback:** DKP minus OCF.
- **Stability:** ball arms against OCF at `1e-4`, on mean and cell standard deviation.

No stage-2A result is described as confirmatory.

**Functional EBD-source gate (fixed before EBD results)**

The gate screen [`configs/transfer/ocf_stage2_gate.json`](../configs/transfer/ocf_stage2_gate.json) runs head-only transfer for the three EBD backbones, the three BP backbones and the three seed-matched random initializations (step 0 of each BP run, identical to each EBD run's start). It uses 100 images per class and target seeds 1–3, separate from the stage-2B endpoint cells. For seed block s and target seed t, U_P(s, t) is final head-only development accuracy on backbone P minus that of the seed-matched random initialization.

- **Utility:** mean U_EBD ≥ 1.0 point, and U_EBD > 0 in at least 7 of 9 pairs.
- **Relative utility:** mean U_EBD ≥ 0.25 × mean U_BP.
- **Feature health:** in every pair, the EBD anchor has at most 5 of 500 development examples with all-zero conv2 activity, and a conv2 zero fraction no more than 0.15 above the seed-matched random initialization.
- **Decision:**
  - *include*: all three criteria met.
  - *include as weak source*: utility and health met, relative utility not met; the interaction is reported as exploratory with the quality gap stated.
  - *exclude*: otherwise; EBD backbones are omitted from stage 2B and the failure is reported.
- CIFAR-100 development accuracy is reported, not used. BP and random cells in the gate screen share stage 1's target seeds and must reproduce its head-only records.

**Stage 2B — locked replication and cross-rule interaction**

A [pre-launch amendment](OCF_STAGE2B_AMENDMENT.md), recorded and hashed before any stage-2B run, removed the DKP-style port and added secondary update-matched checkpoints at epochs 2, 4 and 6. Primary recipes and endpoints are unchanged. Results are in [OCF_STAGE2B_RESULTS.md](OCF_STAGE2B_RESULTS.md).

- **Backbones:** the three BP backbones; the EBD backbones if the gate permits (same initialization, data order and 25,000-update budget as the BP backbones; [`configs/source/cifar100_ebd_backbone_s{1,2,3}.json`](../configs/source/): native random histories and memory, native hidden regularizers, mean-MSE readout with covariance coefficient `2e-9`, constant rate `1e-4`, float64); and the seed-311 random initialization.
- **Cells:** 500 images per class, fresh target seeds 7, 8 and 9.
- **Arms**, each stopping at its locked epoch: head-only, BP, OCF, DKP, E[J] and E[J]Σ recipes, plus native EBD and DFA controls. Random-backbone cells run head-only, BP and OCF.

**Stage 2B analysis**

1. **Primary:** locked OCF minus locked head-only on BP backbones. Supported if the mean is at least +1.0 point and positive in at least 7/9 cells.
2. **Secondary:** OCF minus BP (noninferiority with a 1.0-point margin if the stage-2A gate passed, otherwise descriptive); E[J]Σ minus OCF; E[J] minus E[J]Σ; OCF minus DKP; OCF minus head-only on the random backbone; anchor and trajectory alignment.
3. **Interaction (gate permitting):** for target rule T in {native EBD, OCF}, D_T = [L(BP→T) − L(BP→BP)] − [L(EBD→T) − L(EBD→BP)] on development MSE per seed block, with the accuracy version reported alongside, as in the [experiment plan](../projects/university/CROSS_RULE_TRANSFER_PLAN.md).

**Implementation status**

- **Done:**
  - `jacobian_feedback` (plain and preconditioned) and the DKP-style port in `feedback.py`; displacement projection in `transfer.py`.
  - Runner support for frozen and hybrid blocks, balls, oracles, DKP, per-arm epochs and trajectory alignment.
  - The selection and gate script.
  - Tests: 71 GPU and 59 CPU, including single-example Jacobian equivalence to backpropagation, explicit E[J]Σ agreement, the DKP update and projection properties.
  - A smoke run covering every new arm type, with exact resume.
- **Remaining:** nothing for stage 2. EBD backbone training, the gate screen, stage 2A, selection and stage 2B are complete; see the [stage-2B results](OCF_STAGE2B_RESULTS.md).

**Budget (RTX 5070)**

- **Stage 2A:** about 6 hours alone (18 arms, 1,860 updates each); longer while EBD backbones share the GPU.
- **EBD backbones:** about 2.5 hours.
- **Gate screen:** about 15 minutes.
- **Stage 2B:** up to about 12 hours if every locked epoch is 30.

**Limits**

- **Shared development partition:** stage 2A selection and stage 2B replication both evaluate on it. Stage 2B refreshes subsets and seeds but not the evaluation examples, so it is not a holdout confirmation.
- **Seeds:** target seeds are nested within three backbone seeds.
- **Comparators:** the DKP and Jacobian comparators are ports or oracles, not published implementations.
- **Scope:** 10-epoch backbones; one architecture, loss and dataset pair.
- **Assessment:** a locked comparison on the protected assessment partition requires its own protocol and a reviewed evaluator.
