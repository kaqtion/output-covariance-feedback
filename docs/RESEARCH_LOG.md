# Feedback Compatibility of Pretrained Representations

**Working title:** *Output-Covariance Feedback: Backpropagation-Free Fine-Tuning of Pretrained Convolutional Networks*

**Final research direction (confirmed 4 October 2026):** [docs/FINAL_RESEARCH_DIRECTION.md](docs/FINAL_RESEARCH_DIRECTION.md) — the direction of Report 1: OCF as a backprop-free rule for fine-tuning the convolutional layers of pretrained networks, judged against DFA, Kolen–Pollack feedback and feedback-weight matching. It is the reference for Report 2, the demo and the paper. A proposed pivot to in-situ learning on imperfect hardware was [checked and rejected](docs/HARDWARE_PIVOT_VERIFICATION_20261004.md) the same day.

**Current schedule (8 November 2026):** [docs/REPORT2_PLAN_20261108.md](docs/REPORT2_PLAN_20261108.md) — work packages, day-by-day plan and cut order for Report 2 (due 19 November).

**Master plan:** [docs/PROJECT_PLAN.md](docs/PROJECT_PLAN.md) — the single source of truth for the claims register (with fallback wording for every pending result), the evidence, the comparator experiments and the decision gates.

**Earlier directions, kept for the record:** [spectral regularization](docs/SPECTRAL_REGULARIZATION_PROJECT.md) (shelved), and the feedback-compatibility predictor, which [did not pass](docs/P3_RESULTS_20260921.md) its prospective test on 21 September 2026. Sections 1–12 below describe that earlier phase and the infrastructure the current work still uses. The protected assessment partition has never been read.

---

## 1. What this project asks

A *shared-feedback* rule assigns credit to a hidden layer through one matrix broadcast to all examples, instead of propagating error backwards through the network. Such rules are cheap, local, and sometimes competitive — but only sometimes, and the pattern of when has not been predictable.

This project asks:

> **Given a pretrained network, can a quantity measured *before any hidden-layer adaptation* predict how well a shared-feedback rule will adapt it, relative to backpropagation?**

Formally, for a pretrained backbone *b* and an adapted layer set *k*, define the outcome

```
Δ(b,k) = accuracy(shared-feedback rule at its own selected rate)
       − accuracy(backpropagation at its own selected rate)
```

on a held-out scoring split. The claim under test is that some anchor-measurable quantity π(b,k), computed with **no access to Δ**, predicts Δ's sign and ordering on backbones generated *after* π is locked.

The contribution is a **prediction**, not a horse race. We are not claiming a learning rule that beats backpropagation; the evidence says no such claim is available (§4).

---

## 2. Why this question, and not the obvious one

The obvious question — can a local rule beat backpropagation? — was pursued first, at length, and the answer accumulated as a set of sharp conditional results rather than a win. Briefly, in order:

1. **EBD (Error Broadcast and Decorrelation) cannot fine-tune pretrained features.** This motivated a weaker, better-behaved rule.
2. **OCF (output-covariance feedback)** sends error to hidden layer *k* through a tracked centered covariance `F_k = Cov(ŷ, h_k)`. At a hidden layer feeding a linear readout this is exact: `Cov(Wh, h) = W·Cov(h)`. OCF and backpropagation are practically equivalent there, once both are tuned fairly.
3. **The equivalence does not extend to convolutional layers** — and that gap is where everything interesting happened.
4. **On EBD-pretrained backbones, OCF beat rate-tuned backpropagation**, and the advantage survived strong controls (§4).
5. **On every conventional representation tried, it did not** — a leaky-ReLU backbone, a standard ResNet-20, and the few-data regime all went the other way (§5).

That split is the phenomenon. One rule, the same code, the same data: a consistent advantage on one family of pretrained representations and consistent failure on others. The interesting scientific object is therefore not the rule but the **representation property** that decides the outcome — which is what this project now measures.

---

## 3. Repository layout

```
src/ebd_credit/        library: models, learning rules, feedback estimators,
                       data partitions, selection, checkpoints, diagnostics
scripts/               launchers, reporters, auditors, one-off probes
configs/               declared protocols (source / transfer / resnet / contribution)
tests/                 136 tests (GPU) / 124 + 12 skipped (CPU)
docs/                  protocols and dated results documents (§10)
data/                  CIFAR-10 / CIFAR-100, with a verified copy
runs/                  eight complete source backbones; summaries of prior runs
                       (see runs/CARRIED_ARTIFACTS.md for what was and was not carried)
references/            hash-verified reference implementation archive
.venv / .venv-gpu      CPU and CUDA environments, already repointed to this src
```

Key library modules:

| Module | Role |
| --- | --- |
| `cnn.py`, `resnet.py` | the two architectures (custom CNN; CIFAR ResNet-20) |
| `feedback.py` | OCF feedback tracking and gradient broadcast |
| `local_update.py`, `training.py` | native EBD training |
| `transfer.py` | loading a pretrained backbone into a target model |
| `contribution_network.py`, `contribution_feedback.py` | side modules with direct prediction routes; global / contribution-specific × raw / corrected feedback |
| `contribution_study.py`, `resnet_study.py` | gated study runners |
| `representation_probes.py` | ridge probes and linear CKA |
| `analysis_checkpoints.py` | hash-checked initial / selected / final states (analysis, not optimizer resume) |
| `selection.py`, `data.py` | stopping-only selection; protected partitions |

---

## 4. What is established

All results below are on the **training partition** (an exploratory split into stopping and scoring halves). They are conditional on the source seeds and the reused validation examples. Nothing has been evaluated on the protected assessment partition.

**OCF outperforms tuned backpropagation on EBD-pretrained convolutional features.**

| Comparison | Stopping | Scoring |
| --- | ---: | ---: |
| OCF convolutions + BP fc3, nine fresh cells | 53.42 | **51.89** |
| BP convolutions at its own selected rate `1e-3` | 52.58 | 50.75 |

+1.14 points on the scoring half, positive in **9 of 9** cells. Averaging across the three fixed sources within each target seed and taking a t interval across those three blocks gives **[+0.23, +2.05]** (df = 2). The originally reported nine-cell interval treated crossed cells as independent and was corrected downward on review.

Two controls tried to explain it away and failed to:

- **Learning-rate tuning explains most but not all.** BP's convolutional rate moving from `1e-4` to `1e-3` cut OCF's lead from +3.03 to +0.49 on the stopping half. The selected rate is interior.
- **Anchoring toward the pretrained weights explains none of it.** A normalized L2-SP penalty at two pre-calibrated strengths closed no part of the stopping-half gap at any rate tried.

**The advantage comes with an optimization–generalization separation.** At its selected checkpoint, BP reaches roughly 2.5× lower training error while its conv2 weights move about **six times further** from the anchor, and it generalizes worse. This is an endpoint distance, not a path length, and no causal claim about displacement follows.

**Where shared feedback breaks, the cross-path term is why.** Decomposing the covariance an output-broadcast rule actually measures,

```
Cov(z, u) = A·Cov(u) + B·Cov(s, u)
            └ direct ┘  └ other paths ┘
```

the second term contaminates the feedback assigned to *u* with credit belonging elsewhere. In a purpose-built architecture where the two terms can be separated (three trainable nonlinear modules on a frozen ResNet-20, each with a direct linear route into one summed prediction):

| Rule | Stopping | Operator cosine to the true readout |
| --- | ---: | --- |
| Backpropagation on the modules | 76.28 | — |
| Contribution-specific covariance + correction | 75.94 | +0.97 … +1.00 |
| Contribution-specific covariance, raw | 72.60 | +0.32 … +0.55 |
| Global-output covariance, corrected | 70.38 *(never adapted)* | +0.05 … +0.56 |
| Global-output covariance, raw | 70.44 | +0.03 … +0.30 |

Anchor 70.38; strongest frozen-feature control 72.30. **Global-output covariance — the estimator OCF actually uses — selected "no adaptation" at four of five learning rates.** Whitening does not rescue it: correcting the contaminated estimate multiplies its norm by ~17 while leaving its direction at median cosine +0.11. Rate selections are interior after a declared extension. A full replication at three fresh target seeds reproduces the ordering exactly — every rule selects the same rate in all four seeds — and places the corrected rule on top of backpropagation rather than above it (−0.28 points on the scoring half, 95% interval [−1.09, +0.53] across three blocks). **Raw contribution feedback falls below the strongest frozen-module control on the scoring half in 3 of 3 fresh seeds**, so isolation without conditioning buys nothing on held-out data.

Matching backpropagation in row 2 is the **predicted positive control**, not a capability: with fixed readouts and invertible code covariance the corrected rule should reproduce each module's BP gradient, and it does, to cosine ≥ 0.97.

---

## 5. What is *not* established, and known negatives

These matter as much as §4 and are the raw material of the current phase.

- **No few-data advantage.** At 10, 50 and 100 examples per class, backpropagation led by 1.0–1.8 points, in **0 of 9** cells.
- **Failure on a strong leaky-ReLU backbone.** OCF landed 2.61 points below backpropagation; its convolutional updates were actively harmful (−1.35 against a head-only reference).
- **Failure to generalize to ResNet-20.** The BP-pretrained ResNet pilot was negative for the tested OCF settings, with an unresolved lower-rate boundary.
- **More accurate feedback did not help.** Replacing OCF's estimate with a refreshed mean Jacobian optimized *better* and generalized *worse* (−3.13 on the EBD scoring half, 0 of 3). Feedback alignment is not a sufficient success criterion, and this is the main reason the present phase evaluates predictors against accuracy outcomes rather than against alignment.
- **Fitted shared-credit oracles align poorly on BP features** and near-perfectly on EBD and leaky features, where OCF's own estimator lags. Oracle alignment is a property of the oracle, not of the rule.
- **Restricted access, not dead units.** ReLU fc3 loses roughly 5 points of linearly accessible target information, and 11% of units are never active at the anchor — but OCF *raises* that to 32–48% while gaining accuracy. The "dead unit repair" reading is unsupported; the surviving hypothesis is about restricted access and is untested.

---

## 6. The current phase

### Predictors, all measured at the anchor

The anchor is the pretrained backbone with a warmed head on the target task, before any hidden layer is adapted.

| Predictor | What it would mean | Status |
| --- | --- | --- |
| Shared-feedback residual ρ | Held-out residual of the best shared matrix `F*` against true per-example credit. High ρ ⇒ **no** shared matrix can work. | implemented |
| Estimator gap | Cosine between `Cov(ŷ, h_k)` and `F*` / the mean Jacobian. | implemented |
| **Cross-path mass** | Share of `Cov(ŷ, h_k)` not attributable to the direct path — the term that decided §4. | **not yet implemented for convolutions** |
| Conditioning of `Cov(h_k)` | Condition number, effective rank. | trivial |
| Gate dispersion | Across-example variance of the effective per-unit derivative. | implemented |
| Accessible target information | Ridge-probe accuracy from `h_k` vs the trained head. | implemented |

### Stages

| Stage | Work | Cost |
| --- | --- | --- |
| **P0** *(gate)* | Implement the convolutional cross-path measure; unify all six predictors into one anchor pass; run on the seven CNN backbones; check whether anything **ranks** the outcomes already measured. Post-hoc by construction. | hours |
| **P1** | Re-measure Δ once under a single protocol — existing values come from different protocols on different dates. ~10 min/arm, 12 arms per cell. | ~1 day |
| **P2** | Widen the backbone population (activation slope, weight decay, augmentation, width, training length, label smoothing). CNN source ≈ 40 min, EBD source ≈ 4 h. | ~1 day |
| **P3** | **Lock** one predictor, one functional form and a per-backbone sign prediction for a held-out set; hash it; then run those outcomes. | ~1 day |
| **P4** | ResNet-20 and the contribution modules as additional points. **Their outcomes are already known, so these are retrospective checks, not blind predictions.** | small |
| **P5** | Comparator verification against primary sources, the single locked assessment evaluation, writing. | — |

**P0 is a real gate.** If no anchor predictor ranks the outcomes already in hand, the phase stops and no further compute is spent.

### What would falsify it

Nothing ranks at P0; or something ranks in-sample and then fails on the locked held-out set at P3. Either is reportable and ends the line of work.

### Statistical scope

With roughly 16 development and 8 held-out backbones the claim is a rank correlation plus per-backbone sign predictions. No effect-size or equivalence claim is available at this scale. Backbones sharing a target task and validation examples are **not independent**; intervals must be blocked accordingly.

### Explicitly out of scope for now

Controlled coupling of the contribution modules is paused. It is the most expensive remaining item, and its best case is a boundary on an architecture whose novelty is contested (§9). It resumes only if P3 succeeds.

---

## 7. Method conventions

These are non-negotiable and have been applied to every result above.

- **Three data partitions.** *Assessment* is protected and has never been read; there is no evaluation path to it or to the official test set, and runs record `assessment_used: false`. *Training* carries all exploratory work, split 1,000/class into disjoint **stopping** and **scoring** halves. *Development* results are post-selection re-estimations.
- **Stopping-only selection.** Learning rates, epochs, recipes and gates are chosen on the stopping half. Scoring accuracy never selects anything.
- **Declared before results.** Protocols, grids, decision bands and interpretation tables are written and hashed before launch. Where a screen became adaptive — a grid extended after seeing results — it is labelled adaptive in its results document.
- **Grid edges are reported, never silently chased.** A selection at the edge of a rate grid triggers a documented design review, not a hidden extension.
- **Artifacts are audited.** Hash-checked initial/selected/final states, identical initial states across arms, frozen-parameter verification, saved predictions reconciled against reported curves, split disjointness. Audits are stored beside the run.
- **Analysis checkpoints are not resume points.** ResNet and contribution runs require a fresh output directory; an interrupted arm is rerun, never resumed.
- **Claim wording.** Say "the constructions we tested", not "impossible". Per-image sparsity is not dead units. An oracle's alignment is not the rule's alignment. A prioritization decision is not a conclusion.

---

## 8. Carried assets

**Eight pretrained source backbones**, complete with checkpoints and provenance:

| Backbone | Architecture | Pretraining |
| --- | --- | --- |
| `bp_backbone_cifar100_s1/s2/s3` | custom CNN | backpropagation, CIFAR-100 |
| `bp_leaky03_backbone_cifar100_s1` | custom CNN, leaky slope 0.3 | backpropagation, CIFAR-100 |
| `ebd_backbone_cifar100_s1/s2/s3` | custom CNN | native EBD, CIFAR-100 |
| `resnet20_cifar100_bp_s1` | CIFAR ResNet-20 | backpropagation, CIFAR-100, 160 epochs |

**Environments.** `.venv` (CPU) and `.venv-gpu` (CUDA, torch 2.14 + cu130) were copied and their editable installs repointed at this `src`. Verified: `136 passed` under `.venv-gpu`, `124 passed, 12 skipped` under `.venv`.

**Prior runs** are present as summaries only — see `runs/CARRIED_ARTIFACTS.md`. The original folder `dl proj2` is intact and holds the full binaries.

---

## 9. Risks to the contribution

Stated plainly, because they should drive decisions.

- **Novelty overlap.** Recovering a forward matrix from activity covariance closely resembles **weight mirrors** (Akrout et al., NeurIPS 2019); the side-module architecture resembles **Side-Tuning** and **Ladder Side-Tuning**; per-module local supervision resembles **local error signals** (Nøkland & Eidnes). These must be checked against primary sources at P5 before any method claim is made.
- **The advantage is conditional on our own pretraining method.** EBD backbones are not something the field produces. A reviewer will ask whether the effect is a property of the artifact rather than of the learning rule — which is precisely what a validated predictor would answer.
- **Scale.** CIFAR and small networks will not carry a method claim. They can carry an analysis claim.
- **Trajectory risk.** The claim has narrowed at each negative result. P0 and P3 exist to make the next narrowing cheap and visible instead of gradual.

---

## 10. Documents

| Document | Contents |
| --- | --- |
| `docs/FEEDBACK_COMPATIBILITY_PHASE_PLAN.md` | the current phase: question, predictors, stages, falsification |
| `docs/OCF_ARCHITECTURE_PROJECT_PLAN.md` | architecture co-design roadmap and positioning review |
| `docs/OCF_CONTRIBUTION_RESULTS_20260920.md` | contribution-module screen results |
| `docs/OCF_CONTRIBUTION_IMPLEMENTATION_20260919.md` | its implementation and locked protocol |
| `docs/OCF_BP_CONTROLS_20260918.md` | BP rate and anchoring controls; fresh-cell confirmation |
| `docs/OCF_COMPATIBILITY_DIAGNOSTICS_20260917.md` | oracles, gate sharing, convolutional feedback check |
| `docs/OCF_REGIME_CHECK_20260917.md` | few-data and layer-set regime checks |
| `docs/RESNET_GENERALITY_PILOT.md` · `docs/RESNET_GENERALITY_RESULTS_20260918.md` | ResNet-20 protocol and negative pilot |
| `docs/OCF_CLAIMS_AND_THEORY.md` | the earlier three-claim framing and the covariance identity |
| `docs/OCF_STAGE3B_PROTOCOL.md` | draft assessment protocol — **unlocked**, must be revised to whatever claim survives |

---

## 11. Running things

All commands from the project root, PowerShell, with a **fresh output directory** each time.

```powershell
# Tests
.\.venv-gpu\Scripts\python.exe -m pytest -q

# Anchor diagnostics on chosen backbones
.\.venv-gpu\Scripts\python.exe scripts/check_shared_feedback.py --output runs/<fresh> --backbones <names>
.\.venv-gpu\Scripts\python.exe scripts/check_gate_sharing.py   --output runs/<fresh> --backbones name=runs/<dir>
.\.venv-gpu\Scripts\python.exe scripts/probe_fc3_access.py     --output runs/<fresh> --backbones <names>

# Transfer screens on the CNN
.\.venv-gpu\Scripts\python.exe scripts/run_transfer_screen.py --protocol configs/transfer/<p>.json --device cuda --output runs/<fresh>
.\.venv\Scripts\python.exe     scripts/report_transfer_screen.py runs/<completed>

# ResNet-20 study
.\.venv-gpu\Scripts\python.exe scripts/run_resnet_study.py --protocol configs/resnet/<p>.json --device cuda --output runs/<fresh>
.\.venv\Scripts\python.exe     scripts/report_resnet_study.py runs/<completed>

# Contribution-module study
.\.venv-gpu\Scripts\python.exe scripts/run_contribution_study.py --protocol configs/contribution/<p>.json --device cuda --output runs/<fresh>
.\.venv\Scripts\python.exe     scripts/report_contribution_study.py runs/<completed>
```

Smoke variants (`--smoke`) run synthetic data end to end and have no scientific interpretation.

---

## 12. Where the work stands

- **Infrastructure:** complete and verified in this folder.
- **Predictor machinery:** about 70% — five of six predictors exist and are backbone-parameterized; the convolutional cross-path measure is the missing piece and the next thing to build.
- **Phenomenon and motivation:** essentially complete, spanning +1.14 to −2.61 to total failure.
- **The contribution itself:** roughly 15%. No predictor has yet been tested against the outcomes, nothing is locked, and no held-out prediction has been made.
- **Assessment partition:** untouched, as it must remain until a claim is chosen and locked.

Immediate next action: build the convolutional cross-path measure and run the P0 retrospective ranking check.
