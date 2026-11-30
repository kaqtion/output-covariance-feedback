**Paper runs A and B — protocol and readings, declared 3 October 2026**

Written and hashed before any of these runs started. These are the runs for the locked paper claim:

> OCF is a simple local learning rule that remains competitive with backpropagation, has an exact covariance interpretation at the readout, and exhibits an implicit regularization effect that standard regularizers do not reproduce.

Run A supports the first clause, Run B the third. Run C (regularization controls including dropout) is declared separately once dropout is implemented, before it runs. Training partition only; the assessment partition has no evaluation path.

**Shared settings.** CIFAR-10, 500 images per class, 40 epochs, the `regime-check-validation-v1` stopping/scoring split, no weight decay. Every non-head arm trains fc3 with backpropagation at `1e-4` and the readout with its exact gradient, so **only convolutional credit differs** between rules. Each rule selects its own rate and epoch on the stopping half, ties to the smaller rate. Scoring never selects. Selected grid edges are reported, never extended. Diagnostics (trajectory alignment, step diagnostics, health) are identical to the seed-43 uniform run so the two seeds are comparable.

**Target seed 54** is unused by any prior configuration or run. Seed 53 is used only for the oracle calibration below, so no selection of any kind touches seed 54 before Runs A and B.

---

**Run A — competitive replication** ([`competitive_replication.json`](../configs/transfer/competitive_replication.json))

Five ReLU backbones — `ebd_s1`, `bp_tiny_s1`, `bp_short_s1`, `bp_s1`, `bp_long_s1` — at seed 54. OCF on `3e-6, 1e-5, 3e-5, 1e-4, 3e-4`, extended in both directions from the seed-43 grid, which left OCF at its bottom edge on five of six backbones. BP convolutions on `1e-4, 3e-4, 1e-3, 3e-3`. 45 arms.

Readings, with Δ = OCF − BP on the scoring half:

- **A1.** Δ(bp_tiny_s1) > 0. The seed-43 value (+4.58) came from a selection cell at a grid edge; this is its first fresh-cell test.
- **A2.** Δ(ebd_s1) > 0.
- **A3.** Δ(bp_s1) < 0 and Δ(bp_long_s1) < 0 — the strong-backbone losses replicate.
- **A4.** OCF's selected rate is interior to its grid on every backbone. Any edge is reported.

Combined with seed 43 this gives a two-seed competitive table. The paper calls OCF competitive on a backbone **only where both seeds agree in sign**; a backbone whose sign differs between seeds is reported as unresolved.

---

**Run B calibration** ([`oracle_rate_calibration.json`](../configs/transfer/oracle_rate_calibration.json))

`E[J]` and `E[J]Σ` differ in norm by orders of magnitude, so a shared grid would be unfair — the defect caught earlier with DFA. Both oracle variants at `1e-6, 1e-5, 1e-4, 1e-3`, 10 epochs, `bp_tiny_s1`, seed 53. Diagnostic only.

**Selection rule, fixed before reading:** each oracle's Run B grid is its best 10-epoch stopping-half rate plus one half-decade step either side. A best rate at an edge of `1e-6 … 1e-3` is reported as unresolved and the calibration extended once in that direction before Run B runs.

---

**Run B — the crossing**

Both oracle variants on `bp_tiny_s1` (weak; OCF won at seed 43) and `bp_s1` (strong; OCF lost), seed 54, each on its calibrated three-rate grid, the Jacobian refreshed every epoch exactly as in the earlier convolutional-feedback check. **OCF and BP for these two cells are taken from Run A**, which uses the identical seed, subset, split and settings; they are not re-run.

The two oracles receive **identical credit** — the mean downstream Jacobian, refreshed identically. The only difference is right-multiplication by the activity covariance Σ. Any difference in outcome is attributable to Σ.

Readings:

- **B1 — the crossing.** `E[J]Σ` > `E[J]` on `bp_tiny_s1` **and** `E[J]Σ` < `E[J]` on `bp_s1`, scoring half, each oracle at its own selected rate. The sign reversal, with credit held fixed, is the result that matters; `E[J]Σ` winning somewhere is not sufficient.
- **B2 — displacement.** conv2's endpoint distance from the pretrained weights at the selected checkpoint is smaller for `E[J]Σ` than for `E[J]` on both backbones.
- **B3 — credit accuracy.** In trajectory alignment, `E[J]` aligns better with the backpropagated gradient than `E[J]Σ` does, on both backbones. Together with B1 on `bp_tiny_s1`, this is the direct demonstration that more accurate credit can generalize worse.

What each outcome means:

- **B1 holds:** the regularization effect is causally attributable to Σ, and its benefit reverses on strong features. Part 3 of the claim becomes a mechanism rather than a description.
- **`E[J]Σ` > `E[J]` on both backbones:** Σ regularizes generally but no crossing exists; report the regularization without a boundary claim.
- **`E[J]Σ` ≤ `E[J]` on `bp_tiny_s1`:** Σ is not what makes OCF win there. Part 3 stays descriptive — the effect is measured, not explained — and the paper says so.

**Scope.** One target seed per run (two for the competitive table after combining with seed 43), one source seed per backbone, one architecture, one target task. Four of five Run A backbones are variants of one BP source recipe and are not independent. The validation examples are those earlier work reused. Nothing here is an effect-size estimate.
