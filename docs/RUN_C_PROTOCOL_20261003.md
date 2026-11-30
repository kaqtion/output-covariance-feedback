**Run C — regularization controls: protocol and readings, declared 3 October 2026**

Written and hashed before Run C started, as [the paper-runs protocol](PAPER_RUNS_PROTOCOL_20261003.md) required. Run C tests the final clause of the locked claim — that OCF's implicit regularization is **not reproduced by standard regularization of backpropagation**.

**Why this run.** The obvious objection to the regularization reading is that any regularizer would do the same. Learning-rate tuning closed most but not all of OCF's lead, and an L2-SP anchor penalty closed none of it ([BP controls](OCF_BP_CONTROLS_20260918.md)), but dropout and weight decay were never tested. Dropout matters most here: it acts approximately as an adaptive L2 penalty that depends on feature variance (Wager, Wang & Liang, NeurIPS 2013), so it is the standard regularizer closest in spirit to a covariance-based mechanism.

**Implementation.** Training-only inverted dropout on fc3's output, added on 3 October as an opt-in `CNNConfig.dropout` (default 0). At zero the forward pass is unchanged and the configuration dictionary omits the field, so every historical hash is preserved. Masks are drawn from a seed fixed per training step rather than a running stream, so a step-diagnostic pass and the training pass share one mask: enabling diagnostics leaves training identical, and backpropagation's reference gradient still matches its applied update exactly. Evaluation and the activity/health diagnostics run in eval mode and never drop. Dropout is accepted only for backpropagation arms, since a broadcast rule's covariance would see the masks. Verified by five new tests — including a mutation check showing that breaking the shared mask drops the self-match cosine from 1.0 to 0.52–0.79 — and the full suite passes (141 GPU; 129 CPU plus 12 CUDA-only skips). Weight decay is the runner's existing **coupled** Adam weight decay, applied to every parameter.

**Design** ([`regularization_controls.json`](../configs/transfer/regularization_controls.json))

- Backbones: `bp_tiny_s1` and `ebd_s1`, the two where OCF leads, so the question "does regularized BP close OCF's lead" has a lead to close.
- Target seed 54, identical cells, subsets, split and settings to Run A. **OCF and unregularized BP for these cells are taken from Run A** and not re-run.
- Backpropagation with fc3 dropout `p ∈ {0.1, 0.3, 0.5}` (no weight decay), and with coupled weight decay `λ ∈ {1e-4, 1e-3, 1e-2}` (no dropout), each at convolutional rates `3e-4` and `1e-3` — the two rates backpropagation selected on these backbones at seed 43. fc3 at `1e-4`, readout exact, 40 epochs. 12 arms per backbone, 24 in total.
- Each regularized configuration selects its epoch on the stopping half. The best regularized configuration per backbone is chosen by stopping-half accuracy across all twelve. Scoring selects nothing. A selection at the edge of either the strength or the rate grid is reported, not extended.

**Readings, fixed now**

- **C1 — primary.** On each backbone, compare the best regularized-BP configuration's scoring accuracy with OCF's from Run A.
  - Below OCF on **both** backbones: OCF's advantage is not reproduced by dropout or weight decay at the strengths tested. Together with the L2-SP result, the paper can say OCF's regularization is not reproduced by any of the three standard regularizers applied to backpropagation.
  - At or above OCF on **a** backbone: on that backbone standard regularization reproduces OCF's advantage, and the paper says so. The locked claim survives — it asserts that OCF exhibits a regularization effect, not that the effect is unique — but the uniqueness clause is dropped.
- **C2 — is the control meaningful?** Best regularized BP compared with unregularized BP from Run A. If regularization does not improve backpropagation at all, a negative C1 says little and is reported as uninformative rather than as support.
- **C3 — which regularizer.** The best dropout and best weight-decay configurations are reported separately, so a result driven by one of them is visible.

**Tuning budget, stated so a negative result is read correctly.** Regularized backpropagation selects over twelve configurations spanning two hyperparameters; OCF in Run A selects over five rates. The budget favours backpropagation, which makes a negative C1 conservative and a positive one less surprising.

**Scope.** One target seed, two backbones, one architecture, one target task, and a finite strength grid. A negative result rules out these regularizers at these strengths, not regularized backpropagation in general. The L2-SP result it is combined with came from seed 43 and the three EBD backbones under a related but not identical protocol; the combination is reported as such rather than as one experiment. Training partition only.
