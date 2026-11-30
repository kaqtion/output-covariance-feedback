# K — Kolen–Pollack validity check (protocol, 23 November 2026)

**Question.** Does our direct Kolen–Pollack implementation (`dkp`, a port, not the published code) learn from a random initialization, its documented property? The stage-2A port collapsed on pretrained backbones, so the comparator needs this check before it enters the main table (PLAN.md, work package K).

**Setup.** Config `configs/transfer/kp_validity_check.json`, launched into `runs/kp_validity_check_20261123`.
- **Backbone:** the random initialization of `bp_tiny_s1` (step 0; same architecture as every CNN backbone, ReLU). Nothing pretrained.
- **Data:** CIFAR-10, 500 images per class, target seed 55 (unused). Validation: the regime-check split, with stopping and scoring halves.
- **Training:** 30 epochs, Adam, no weight decay.
- **Arms:**
  - `head_1e-4`: random trunk, readout only. This is the baseline.
  - `bp_3e-4`
  - `dfa_1e-5`, `dfa_1e-4`
  - `dkp_1e-5`, `dkp_1e-4`, `dkp_3e-4`
  - `ocf_1e-4`

  Every broadcast arm trains all four hidden blocks with its own rule and the readout with its local delta rule. No backprop.

**Reading (fixed before launch).** Let KP be the best of the three `dkp` arms by stopping-half accuracy at its stopping-selected epoch, and let head be `head_1e-4`, scored the same way. Both are reported on the scoring half.
- **Pass** if KP's scoring-half accuracy is at least head + 3.0 points and the selected `dkp` arm finished without non-finite values. KP then enters E2b.
- **Fail** otherwise. KP is reported as having failed the validity check, and local losses take its slot as a state-of-the-art comparator (Report 1, §III).
- DFA, BP and OCF are reported for context only and do not change the reading.
