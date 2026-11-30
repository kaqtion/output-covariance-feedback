# E2b — Main table: fully backprop-free fine-tuning (protocol, 23 November 2026)

**Question (C3 on CNNs).** With no backpropagation anywhere, which rule best fine-tunes pretrained CNNs: OCF, DFA, Kolen–Pollack (KP) or local losses? Backprop and the linear probe are references.

## Setup

Runner: `scripts/run_transfer_screen.py`. One config per activation:

| Config | Backbones | Output |
| --- | --- | --- |
| `configs/transfer/e2b_weak_relu.json` | bp_tiny_s1, ebd_s1, bp_s1 | `runs/e2b_weak_relu_20261123` |
| `configs/transfer/e2b_weak_leaky01.json` | bp_leaky01_s1 | `runs/e2b_weak_leaky01_20261123` |
| `configs/transfer/e2b_strong_relu.json` | bp_strong_s1–s3 | `runs/e2b_strong_relu_20261123` |
| `configs/transfer/e2b_strong_leaky01.json` | bp_strong_leaky01_s1 | `runs/e2b_strong_leaky01_20261123` |

The strong backbones come from work package B ([STRONG_BACKBONES_20261123.md](STRONG_BACKBONES_20261123.md)).

**Common settings:**
- CIFAR-10, 500 images per class, target seed 54 (Run A's seed, so the backprop arms reproduce Run A on the shared backbones).
- Validation: the regime-check split, 1,000 per class, with stopping and scoring halves.
- 40 epochs, evaluated every 2 epochs.
- Adam, no weight decay; readout head warmup 30 epochs at 1e-3.
- `save_checkpoints: true`.
- No step or trajectory diagnostics (this is a performance table, not a mechanism study).

**Arms per backbone (22).** "All layers" means conv1–conv3 and fc3. No arm uses backprop except the BP reference.

| Method | Arms | Rates |
| --- | --- | --- |
| Linear probe | `head_1e-4` | 1e-4 |
| BP (reference) | `bp_conv_{rate}`: fc3 and readout 1e-4, conv rate as named (Run A's recipe) | 1e-4, 3e-4, 1e-3 |
| OCF, all layers | `ocf_all_{rate}` | 1e-5, 3e-5, 1e-4, 3e-4 |
| OCF, fc3 only (conv frozen) | `ocf_fc3_{rate}` | 1e-4, 3e-4 |
| DFA, all layers | `dfa_all_{rate}` | 3e-6, 1e-5, 3e-5, 1e-4 |
| KP, all layers | `dkp_all_{rate}` | 1e-5, 3e-5, 1e-4, 3e-4 |
| Local losses, all layers | `local_all_{rate}` | 1e-5, 3e-5, 1e-4, 3e-4 |

The KP arms run only if KP passes its validity check ([KP_VALIDITY_CHECK_20261123.md](KP_VALIDITY_CHECK_20261123.md)). If it fails, they are removed from the configs before launch, and local losses take KP's slot.

## Selection (stopping half only)

- **Per method and backbone:** the arm and evaluated epoch (≥ 2) with the highest stopping-half accuracy; ties go to the earliest epoch, then the smaller rate.
- **OCF** is the best of its all-layer and fc3-only arms under the same rule. Choosing the depth this way is ordinary tuning on the stopping half. Both variants are also reported separately.
- A selection at a grid edge is reported as an edge, and grids are not extended.
- Reported numbers are scoring-half values at the selected epoch. The five metrics (accuracy, macro precision, macro recall, macro F1, macro AUC) come from the selected checkpoint evaluated on the scoring half. Weight displacement is reported at the selected checkpoint.

## Readings (fixed before launch)

**Per backbone,** for each backprop-free comparator X in {DFA, KP, local losses}, compute Δ = OCF − X in scoring-half accuracy:
- **win** if Δ > +0.5;
- **tie** if |Δ| ≤ 0.5;
- **loss** if Δ < −0.5.

**Overall C3 reading:**
- If OCF wins or ties against DFA and KP on every backbone, and wins on at least half of them, then **"OCF is the strongest feedback-broadcast rule for CNN fine-tuning in our setting."**
- Local losses are read separately. If they beat OCF on the strong backbones, apply PROJECT_PLAN's local-loss wording.

**Strong ReLU backbones (3 source seeds):** report the mean Δ with a t interval across the three seeds (df = 2) for OCF − DFA, OCF − KP, OCF − local and OCF − BP.

**Boundary (C8):** OCF − BP is reported for every backbone using the same rules. No claim of beating BP is made unless Δ > +0.5.

Every other number is descriptive.
