# BP on fc3 and the readout only: a control for the strong-backbone result (protocol, 24 November 2026)

Written and hashed before any run. Results: [E2B_S_RESULTS_20261124.md](E2B_S_RESULTS_20261124.md).

**Question.** On the strong CIFAR-10 backbones, the selected OCF variant is fc3-only (conv frozen). It ties BP on all layers (pooled +0.06 [−1.49, +1.61]).

Does OCF's update of fc3 and the readout match **backprop's update of the same layers**? Or is tuning fc3 enough on its own on these backbones, so that any rule reaching it would tie?

**Arms.**
- `bp_fc3_1e-4` and `bp_fc3_3e-4`: rule `bp`, with `frozen_layers` = conv1–conv3. Backprop updates fc3 and the readout.
- The rate grid is the same as OCF fc3-only's.
- Everything else is copied from E2b, applied unchanged:
  - Adam;
  - 40 epochs;
  - weight decay 0;
  - head warmup, batch 16, float32_stats64;
  - target seed 54, 500 images per class;
  - validation split and evaluation epochs.

**Backbones.**
- `bp_strong_s1`, `bp_strong_s2` and `bp_strong_s3` (config `configs/transfer/ctl_bp_fc3_strong_relu.json`).
- `bp_strong_leaky01_s1` (config `configs/transfer/ctl_bp_fc3_strong_leaky01.json`).

**Selection.** This is E2b's rule: the arm and epoch (≥ 2) with the best stopping-half accuracy; ties go to the earliest epoch, then the smaller rate. A grid-edge selection is reported, and the grid is not extended. `scripts/summarize_e2b.py` gains a method "BP fc3 only" (prefix `bp_fc3_`), and nothing else changes.

**Validity check.** Each backbone's anchor (linear-probe warmup) must reproduce E2b's anchor scoring accuracy to within 2 predictions. Otherwise the control is reported as not comparable.

**Reading (fixed before any result).** Per backbone, Δ = OCF fc3-only − BP fc3-only, in scoring-half accuracy. OCF fc3-only is E2b's existing selection; it is not rerun. Win means Δ > +0.5, tie means |Δ| ≤ 0.5, loss means Δ < −0.5. Across the three strong ReLU backbones, also report the mean Δ with a 95% t interval (df = 2).

| Outcome | Wording |
| --- | --- |
| Tie or win on ≥ 3 of 4 backbones | "On strong backbones, OCF's update of the fully connected layer matches (or beats) backprop's update of the same layers." |
| Loss on ≥ 3 of 4 | "On strong backbones, backprop on the same layers beats OCF; OCF's tie with all-layer BP reflects BP's all-layer recipe, not OCF's update quality." |
| Otherwise | Mixed; report the per-backbone pattern. |

**Descriptive only:** BP fc3-only compared with BP on all layers.
