# E1 — Feedback-weight matching's benchmark (protocol, 23 November 2026)

**Question (C3 against FWM).** On FWM's own fully connected setting, how does OCF compare with FWM, DFA and backprop when all are run under one protocol?

## Why a port and not their scripts

The released code ([eai-lab/FeedbackWeightMatching](https://github.com/eai-lab/FeedbackWeightMatching), commit `a2233383`, cloned into `external/`) has three problems for us:
- it validates on the **official test set** and keeps the best test-set epoch, which our protocol forbids;
- its pretrained checkpoint pickles a whole model object, so loading it would execute code from a downloaded file;
- it depends on Hydra and W&B.

We therefore port FWM's method into `src/ebd_credit/mlp_benchmark.py` and run every rule ourselves, as PLAN.md (E1) allows. Their reported numbers are cited separately and never compared directly with ours.

**Port fidelity:**
- FWM's "medium" MLP: 3072 → 1000 → 1000 → 1000 → classes, ReLU, no biases.
- Orthogonal, row-normalized DFA feedback, with the released `/√hidden` signal normalization.
- Feedback training (`feed_train.py`): Adam 1e-5, 4 passes, batch 64, uniform ±0.01 init, identity penalty.
- Weight matching (`set_weight_matching`, with the released `pretrained=False`): layer 0 re-drawn uniform ±0.01, `W_l = B_lᵀB_{l−1}`, `W_last = B_last`, rows normalized.
- **One deviation.** In the released feedback training the teacher layer is applied to the student's *output* rather than its input; we use the paper's objective `W_{l+1} ≈ B_{l+1}ᵀB_l` on the same input.
- **Dropout:** the released BP scripts use 0.1; we use 0 for every method.

## Setup

Script `scripts/run_mlp_benchmark.py`, config `configs/mlp/e1_fwm_benchmark.json`, output `runs/e1_fwm_benchmark_20261123`.

- **Source:** the MLP is pretrained by us on the protected CIFAR-100 training partition with cross-entropy, SGD with momentum 0.9, lr 0.01 with cosine decay, weight decay 5e-4, crop/flip augmentation, batch 128, 60 epochs. Development accuracy is reported only.
- **Targets:** CIFAR-10 and SVHN (FWM's headline benchmark). 2,500 training-partition images per class; validation 1,000 per class from the training partition, split into stopping and scoring halves. Target seeds 61, 62, 63.
- **Training:** 30 epochs, batch 64, cross-entropy, no augmentation (as released).
- **Methods:**

  | Method | Weight decay | Source of the setting |
  | --- | --- | --- |
  | Linear probe (readout only) | 0 | — |
  | BP | 5e-4 | released |
  | DFA (pretrained weights, orthogonal feedback) | 0 | released |
  | FWM | 5e-4 | released |
  | OCF (decay 0.99; readout by its local delta rule) | 0 | our CNN protocol |

- **Grids:** each method runs SGD (no momentum, the released optimizer) at {1e-3, 3e-3, 1e-2, 3e-2, 1e-1} and AdamW at {1e-5, 3e-5, 1e-4, 3e-4, 1e-3}. That is 10 arms per method, 50 per cell.

## Selection

- **Per arm:** the evaluated epoch (every 2 epochs) with the best stopping-half accuracy, earliest on ties.
- **Per method and cell:** the arm with the best stopping-half accuracy (ties: earliest epoch, then smaller rate).
- **Reported:** the scoring-half accuracy and four macro metrics at that epoch.

## Readings (fixed before launch)

**Per target,** take OCF − X in scoring accuracy, averaged over the 3 seeds, with a t interval (df = 2), for X in {FWM, DFA, BP, linear probe}:
- **win** if the mean > +0.5;
- **loss** if the mean < −0.5;
- **tie** otherwise.

**C3 wording** follows PROJECT_PLAN §3 / PLAN.md §7:
- OCF wins against FWM on both targets → "outperforms FWM on its benchmark".
- Tie → "matches FWM where it applies".
- Loss → the MLP result is reported as a limitation, and the CNN result (E2b) carries C3.
