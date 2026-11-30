**Paper runs A, B and C — results, 4 October 2026**

Scored against [the paper-runs protocol](PAPER_RUNS_PROTOCOL_20261003.md) (sha256 `97C2A47F…`), [the Run B grid amendment](RUN_B_GRID_AMENDMENT_20261003.md) (`CEFE9D86…`) and [the Run C protocol](RUN_C_PROTOCOL_20261003.md) (`FA082250…`), all hashed before their runs. 85 arms, none failed. All three [audits](../scripts/audit_transfer_screen.py) pass: stored metrics reproduce from saved scores, the validation split is reproduced and excluded from every subset, and no development, assessment or official-test data was evaluated.

**Headline.** Run A holds. **Run B's crossing fails and Run C's primary reading fails**, so the claims register's fallbacks apply: the mechanism claim (C5) and the uniqueness clause (C6) are dropped. OCF's regularization effect stays in the paper as a measured signature, not a causal or unique one. This was anticipated — a warning against Run B was recorded before it ran — and it narrows the paper rather than ending it.

---

**Run A — competitive replication, seed 54**

| Backbone | OCF (rate, epoch) | BP (rate, epoch) | Δ seed 54 | Δ seed 43 | Sign |
| --- | --- | --- | ---: | ---: | --- |
| bp_tiny | 54.18 (`3e-5`, 40) | 50.60 (`3e-4`, 34) | **+3.58** | +4.58 | agree |
| bp_short | 53.30 (`3e-5`, 22) | 53.14 (`3e-4`, 38) | +0.16 | +0.68 | agree |
| ebd_s1 | 51.16 (`1e-4`, 38) | 51.04 (`3e-4`, 8) | +0.12 | +0.64 | agree |
| bp_s1 | 50.08 (`3e-5`, 22) | 54.04 (`3e-4`, 40) | −3.96 | −3.28 | agree |
| bp_long | 34.20 (`3e-6`, 2) | 50.84 (`3e-4`, 34) | −16.64 | −16.88 | agree |

- **A1** ✅ Δ(bp_tiny) = +3.58. **A2** ✅ on the declared scoring half (+0.12), but the stopping half is −0.42: reported as a tie. **A3** ✅ both strong backbones negative.
- **A4** ⚠️ 4 of 5. On bp_long OCF chose the smallest rate and only 2 epochs — it preferred barely moving. A lower rate can only approach the untouched anchor, far below BP, so the conclusion is unaffected, but the reading said "every backbone".
- Every cell agrees in sign across the two seeds, with similar magnitudes.

---

**Run B — the crossing: B1 fails**

Identical oracle credit (mean downstream Jacobian, refreshed every epoch); the two oracles differ only by right-multiplication with Σ. Both selected `3e-5`, interior to the amended grid — without the declared extra rate it would have been the bottom edge.

| bp_tiny (weak) | score | conv2 displacement | train MSE |
| --- | ---: | ---: | ---: |
| OCF | **54.18** | 0.709 | 0.034 |
| `E[J]` | 53.44 | 0.892 | 0.014 |
| `E[J]Σ` | 52.92 | 0.674 | 0.037 |
| BP | 50.60 | 2.517 | 0.003 |

| bp_s1 (strong) | score | conv2 displacement | train MSE |
| --- | ---: | ---: | ---: |
| BP | **54.04** | 1.077 | 0.002 |
| `E[J]` | 51.42 | 0.304 | 0.002 |
| `E[J]Σ` | 50.74 | 0.201 | 0.002 |
| OCF | 50.08 | 0.179 | 0.004 |

- **B1 ❌.** `E[J]Σ` − `E[J]` = **−0.52** on bp_tiny and **−0.68** on bp_s1 (scoring; −1.56 and −0.80 stopping). Multiplying by Σ slightly *hurts* on both backbones. There is no crossing, and the weak-backbone half fails outright.
- **B2 ✅.** Σ reduces displacement on both backbones (0.67 vs 0.89; 0.20 vs 0.30). It confines the update, but the confinement does not buy generalization.
- **B3 ✅.** `E[J]` is far more accurate credit than `E[J]Σ` throughout training (mean conv cosine with the BP gradient ≈ 0.56–0.86 vs 0.03–0.58 on bp_tiny), and OCF tracks `E[J]Σ`, as Proposition 1 says it should.
- **Reading, as declared:** `E[J]Σ` ≤ `E[J]` on the weak backbone, so **Σ is not what makes OCF win there**. Claim C5 is dropped. Read together with B3, the more accurate oracle generalized slightly *better* here — the controlled comparison does not reproduce the earlier "more accurate feedback generalizes worse" observation, which was made on EBD backbones under a different protocol.

---

**Run C — regularization controls: C1 fails**

Best regularized-BP configuration per backbone, chosen on the stopping half across twelve configurations:

| Backbone | OCF | plain BP | best dropout | best weight decay | C1 |
| --- | ---: | ---: | --- | --- | --- |
| bp_tiny | **54.18** | 50.60 | 53.12 (p=0.5, `3e-4`) | 50.06 (1e-4, `3e-4`) | below OCF by 1.06 |
| ebd_s1 | 51.16 | 51.04 | **53.26** (p=0.5, `1e-3`) | 51.60 (1e-4, `3e-4`) | **above OCF by 2.10** |

- **C1 ❌.** On ebd_s1 regularized backpropagation beats OCF by 2.10 points. On bp_tiny it falls 1.06 short — but its best configuration sits at the **top edge of the dropout grid (p = 0.5) and the bottom edge of the rate grid**, so stronger dropout could plausibly close the rest. Dropout already recovers 2.52 of OCF's 3.58-point advantage there (70%). The "below OCF" on bp_tiny is not robust.
- **C2 ✅.** Regularization genuinely helps backpropagation (+2.52 and +2.22), so the control was meaningful.
- **C3.** Dropout is the effective regularizer. Weight decay gives little at 1e-4 and 1e-3, and at 1e-2 the stopping half prefers the untouched anchor on both backbones.
- **Reading, as declared:** on ebd_s1 standard regularization reproduces and exceeds OCF's benefit, so **the uniqueness clause (C6) is dropped**. The locked claim survives in its narrower form.

---

**Post-hoc observations — exploratory, not claims**

These were not predicted and are recorded only as hypotheses for future tests.

1. **On bp_tiny every broadcast rule beats plain backpropagation** — OCF 54.18, `E[J]` 53.44, `E[J]Σ` 52.92 vs BP 50.60 — and on bp_s1 every one loses. With Run C, the simplest reading is that unregularized backpropagation overfits weakly pretrained features on 5,000 images, and that broadcast feedback and dropout are both regularizers that help in that regime.
2. **OCF beats its own oracle target `E[J]Σ` by 1.26 on bp_tiny** while pointing in a similar direction. Its online, moving-average estimate differs from the refreshed oracle in scale and noise; which property helps is unknown.

---

**Consequences for the paper**

| Claim | Before | After |
| --- | --- | --- |
| C1 exact interpretation | ✅ | ✅ unchanged |
| C2 competitive with BP | ✅ | ✅ confirmed on two seeds, 5 of 5 cells agree in sign |
| C4 regularization signature | ✅ descriptive | ✅ **stays descriptive** |
| C5 Σ causes it | pending | ❌ **dropped** |
| C6 not reproduced by standard regularizers | pending | ❌ **dropped** — dropout reproduces it |

The revised claim:

> OCF is a simple local learning rule that remains competitive with backpropagation, has an exact covariance interpretation at the readout, and exhibits a measurable implicit regularization effect.

**What this changes in practice.** Anyone who can run backpropagation can get most or all of OCF's advantage over plain backpropagation by adding dropout. OCF's contribution is therefore delivering competitive, regularized fine-tuning **without backpropagation** — so the case for the method now rests on the comparison with other backprop-free methods (E1: feedback-weight matching; E2: DFA and Kolen–Pollack feedback), the setting where backpropagation and its regularizers are unavailable. Those experiments move from important to central.
