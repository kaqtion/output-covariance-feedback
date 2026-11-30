# E3 — Robustness to common corruptions (protocol, 23 November 2026)

**Question (C7).** Does OCF, which moves the pretrained weights much less than backprop (C4), produce fine-tuned networks that degrade less under distribution shift?

**Setup.**
- **Script:** `scripts/evaluate_corruptions.py`, run on `e2b_summary.json`.
- **Corruptions:** `src/ebd_credit/corruptions.py`, generated in place on each run's scoring-half images. Five types at five severities, with CIFAR-10-C's parameters: Gaussian noise, Gaussian blur, contrast, brightness and JPEG. Brightness is an additive shift, not CIFAR-10-C's HSV shift.
- **Models:** for every backbone, the E2b-selected checkpoints of the linear probe, BP, OCF, DFA, KP and local losses. Nothing is selected or tuned on corrupted data.
- **Check:** the script stops unless each checkpoint's clean accuracy reproduces its E2b scoring accuracy.

**Measures.** Mean accuracy over the 25 corruption settings, and each model's **drop** = clean accuracy − mean corrupted accuracy, in points.

**Reading (fixed before any result).** Per backbone, compute gap = BP's drop − OCF's drop:
- **OCF more robust** if the gap > +0.5;
- **OCF less robust** if the gap < −0.5;
- **no difference** otherwise.

**C7 is supported** if OCF is more robust on at least ¾ of the backbones. Otherwise C7 is reported with the observed pattern, in one line or in the body (PROJECT_PLAN §3, C7). Comparisons with DFA, KP and local losses are descriptive.
