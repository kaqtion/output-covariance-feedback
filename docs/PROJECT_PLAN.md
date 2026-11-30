# Project Plan — Backpropagation-Free Fine-Tuning with Output-Covariance Feedback

> **Reinstated on 4 October 2026.** A proposed pivot to in-situ learning on imperfect hardware was checked and rejected the same day ([verification](HARDWARE_PIVOT_VERIFICATION_20261004.md)), so this plan is the framing again. [FINAL_RESEARCH_DIRECTION.md](FINAL_RESEARCH_DIRECTION.md) records that decision, adds a fully backprop-free comparison (E2b) and a Kolen–Pollack validity check, and its timeline replaces §6.

**Master plan, 3 October 2026.** This supersedes every earlier phase plan. Earlier directions are summarised in §4 and documented in their own files; this document is the single source of truth for what the paper claims, what supports each claim, and what remains.

---

## 0. Status at a glance

| Area | State |
| --- | --- |
| Positioning | **Settled** after a literature review (§2): the comparison that matters is other backprop-free fine-tuning methods, not only backpropagation |
| Theory (C1) | ✅ Done |
| Conv fine-tuning, competitive with BP (C2) | ✅ Two seeds, 5 of 5 cells agree in sign ([results](PAPER_RUNS_RESULTS_20261004.md)) |
| Beats other local rules (C3) | ⬜ **Not started — now central** (E1, E2) |
| Regularization signature (C4) | ✅ Measured; stays descriptive |
| Mechanism (C5) | ❌ **Dropped** — Run B's crossing failed: Σ slightly hurts on both backbones |
| Not reproduced by standard regularizers (C6) | ❌ **Dropped** — Run C: BP + dropout matches or beats OCF |
| OOD robustness (C7) | ⬜ Not started (E3) |
| Scope boundary (C8) | ✅ Mostly; optional fair ResNet re-run (E4) |
| Writing | ⬜ Not started |

**Target: complete draft in about three weeks; submission in four.**

---

## 1. The paper

**Working title:** *Output-Covariance Feedback: Backpropagation-Free Fine-Tuning of Pretrained Convolutional Networks*

**One-paragraph summary** (pending results marked):

> Backpropagation-free learning rules such as direct feedback alignment (DFA) matter wherever backpropagation is unavailable or too costly — neuromorphic and physical hardware, on-device adaptation — but they fail to fine-tune networks pretrained with backpropagation. The one published remedy, feedback-weight matching, applies only to fully connected layers, rewrites the pretrained weights before fine-tuning, and still trails backpropagation. We study **output-covariance feedback (OCF)**: each hidden layer receives the output error through the tracked covariance between the network's output and that layer's own activity. We prove that at a layer feeding a linear readout this feedback is exactly the readout weights times the activity covariance, `Cov(Wh, h) = WΣ`, so OCF is the backpropagated signal reweighted by Σ. Fine-tuning CIFAR-100-pretrained convolutional networks on CIFAR-10, OCF matches or exceeds learning-rate-tuned backpropagation on three of five backbones across two target seeds, winning clearly on the most weakly pretrained network (+3.6 and +4.6 points), while preserving the pretrained weights — it moves convolutional weights 3.5–7.4× less than backpropagation. Its benefit over unregularized backpropagation behaves like a regularization effect — one that dropout largely recovers when backpropagation is available — so its value lies in delivering this **without** backpropagation. *[Pending: OCF outperforms DFA, Kolen–Pollack feedback and feedback-weight matching; reduced feature distortion yields better robustness under distribution shift.]* We map the boundary: on strongly pretrained networks, including a conventional ResNet-20, backpropagation wins.

---

## 2. Positioning — what the literature means for us

| Work | What it shows | Consequence for this paper |
| --- | --- | --- |
| **Feedback-weight matching** (Lee & Lee, **ICLR 2026**) | Standard DFA cannot fine-tune BP-pretrained networks. Fixes it by decomposing pretrained weights into feedback matrices and **re-initializing** `W = F·Fᵀ`. 82.67% vs 74.70% for DFA (CIFAR-100→SVHN, 6-layer MLP) | **Our primary competitor.** Its stated limitations — dense layers only, "CNN architectures are not directly addressed", still trails BP, theory for 2 layers — are exactly what OCF addresses. Also shows ICLR accepts this problem at small scale (MLPs, ViT-Tiny/Small, BERT-Tiny/Small) |
| **Conditioned DFA** (arXiv 2607.18574, Jul 2026) | Preconditions DFA by **Σ⁻¹** (whitening, KFAC/FOOF-style); helps from-scratch training. CIFAR-10: BP 66.9, DFA 65.7, conditioned 67.9 | OCF multiplies by **Σ**, the opposite direction, and helps *fine-tuning*. Must be cited and contrasted. Also calibrates expectations: ~67% CIFAR-10 is normal in this literature |
| **Fine-tuning distorts features** (Kumar et al., ICLR 2022) | Full fine-tuning: +2% in-distribution, **−7% OOD** vs linear probing, because lower layers distort pretrained features; LP-FT fixes it | OCF's far smaller displacement predicts better OOD robustness → **C7**. Our protocol warms the head first, so our BP baseline already *is* LP-FT, the strong version |
| **EBD** (the method this project grew from) | Error broadcast with decorrelation | OCF is EBD's centred correlation **without the label term**. Must be stated up front to pre-empt "minor variant" criticism, with the evidence that EBD fails to fine-tune where OCF succeeds |
| **What Accuracy and Gradient Cosine Miss** (arXiv 2606.21126) | Cosine-to-BP is an unreliable diagnostic for feedback-alignment methods | Do not make "alignment is misleading" a headline; it's taken. Use per-layer reporting |
| **Weight mirrors** (Akrout et al., NeurIPS 2019) | Estimate forward weights from activity correlations | Related idea; cite and distinguish (OCF uses output–activity covariance at every layer, no injected noise) |
| **On-chip / physical learning** (spiking DFA 2025; PhyLL; backprop-free physical NNs, Science) | Real hardware demand for local, model-free rules | Motivation. OCF is model-free: it never differentiates the downstream system |
| **Zeroth-order fine-tuning** (MeZO successors) | Hot area, LLM scale | **Not our arena**: OCF's memory scales with `classes × width`, prohibitive at LLM vocabulary sizes |

---

## 3. Claims register

Each claim lists its paper wording, the evidence, and what the wording becomes under each possible result. **Every pending claim has a fallback, so the paper exists in every branch.**

### C1 — Exact covariance interpretation ✅

- **Claim.** At a hidden layer feeding a linear readout, OCF's feedback equals `WΣ` exactly; OCF is the backpropagated signal right-multiplied by the activity covariance.
- **Evidence.** Algebraic identity. Numerically verified to ≤ 6.4×10⁻¹⁵ on seven backbones; ≤ 4.4×10⁻¹⁶ across 108 synthetic settings; transfer self-checks to 2–6×10⁻¹⁵.
- **Remaining.** None. Also verify on the MLP in E1 (free).

### C2 — Fine-tunes pretrained CNNs, competitively with backpropagation ✅

- **Claim.** OCF fine-tunes BP-pretrained convolutional networks without rewriting their weights, matching or exceeding learning-rate-tuned backpropagation on weakly pretrained backbones.
- **Evidence** (Δ = OCF − BP, scoring half, each at its own stopping-selected rate):

  | Backbone | Source acc | Seed 43 | Seed 54 | Verdict |
  | --- | ---: | ---: | ---: | --- |
  | bp_tiny | 16.4% | +4.58 | **+3.58** | win |
  | bp_short | 26.0% | +0.68 | +0.16 | tie |
  | ebd_s1 | 16.0% | +0.64 | +0.12 | tie |
  | bp_s1 | ~35% | −3.28 | −3.96 | loss |
  | bp_long | 31.6% | −16.88 | −16.64 | loss |

  Every scored cell agrees in sign across seeds. OCF's selected rate is interior on four of five; on bp_long it chose the smallest rate, which cannot change the conclusion ([results](PAPER_RUNS_RESULTS_20261004.md)).
- **Wording rule.** "Competitive" only where both seeds agree in sign; ±0.2 is reported as a tie, never a win.
- **If bp_long unexpectedly flips:** report it; it would weaken the clean weak/strong boundary and be investigated, not smoothed over.

### C3 — Outperforms other backprop-free rules ⬜ **(the decisive gap)**

- **Claim.** OCF outperforms DFA and Kolen–Pollack feedback on convolutional fine-tuning, and matches or exceeds feedback-weight matching on its own benchmark.
- **Evidence so far.** Only a 10-epoch calibration on one cell: OCF 48.84 > DKP 48.04 > DFA 46.30. Not paper-grade.
- **Experiments.** E1 (FWM benchmark), E2 (CNN comparator).
- **Wording by outcome:**
  - OCF > FWM on FWM's benchmark **and** > DFA/DKP on CNNs → "outperforms existing backprop-free fine-tuning methods, and extends to convolutional layers they cannot handle."
  - OCF ≈ FWM, > DFA/DKP → "matches feedback-weight matching where it applies, without rewriting the pretrained weights, and extends to convolutions."
  - OCF < FWM on MLPs, > DFA/DKP on CNNs → "the only feedback-alignment-family method we are aware of that fine-tunes convolutional layers competitively with backpropagation"; the MLP result is reported honestly as a limitation.

### C4 — Implicit regularization signature ✅

- **Claim.** OCF fits the training data less closely and moves the pretrained weights much less than backpropagation; where it wins, it wins despite worse training fit.
- **Evidence** (Run A, seed 54, at selected checkpoints):

  | Backbone | conv2 displacement OCF / BP | BP moves | Train MSE OCF / BP | Δ accuracy |
  | --- | --- | ---: | --- | ---: |
  | bp_tiny | 0.71 / 2.52 | **3.5×** | 0.034 / 0.0028 | **+3.58** |
  | bp_short | 0.33 / 2.41 | 7.4× | 0.018 / 0.0025 | +0.16 |
  | bp_s1 | 0.18 / 1.08 | 6.0× | 0.0038 / 0.0020 | −3.96 |
  | ebd_s1 | 0.43 / 0.55 | 1.3× | 0.019 / 0.032 | +0.12 |

  Plus, from earlier work: replacing OCF's feedback with a more accurate mean-Jacobian oracle optimized better and generalized worse (−3.13, 0/3).
- **Precise wording, required by the data.** Lower displacement is **consistent but not sufficient**: bp_s1 and bp_short show large displacement ratios without an OCF win. The paper must not claim that displacement alone explains the advantage.

### C5 — The covariance reweighting causes it ❌ DROPPED (4 Oct)

> **Result:** Run B's crossing failed. With oracle credit fixed, multiplying by Σ changed accuracy by −0.52 (weak backbone) and −0.68 (strong): it slightly hurts on both, though it does reduce displacement. Per the fallback below, C5 is dropped and C4 stays descriptive. See [results](PAPER_RUNS_RESULTS_20261004.md).

- **Claim.** With oracle credit held fixed, multiplying by Σ alone changes generalization, helping on weak backbones and hurting on strong ones.
- **Experiment.** Run B: `E[J]Σ` vs `E[J]`, identical credit, on bp_tiny and bp_s1.
- **Already on record, before the run:** at 10 epochs `E[J]` led `E[J]Σ` by 4.8 points on the weak backbone — a warning against the prediction.
- **Wording by outcome:**
  - Crossing holds → "the effect is causally attributable to the covariance reweighting, and reverses on strong features."
  - `E[J]Σ` wins on both → "Σ reweighting regularizes, without a clear boundary."
  - `E[J]Σ` loses on the weak backbone → C5 is dropped; C4 stays as a **described** signature with no causal claim. The paper survives.

### C6 — Not reproduced by standard regularizers ❌ DROPPED (4 Oct)

> **Result:** Run C's primary reading failed. BP with dropout 0.5 beat OCF on ebd_s1 (+2.10) and recovered 70% of OCF's advantage on bp_tiny, from the edge of its grid. The uniqueness clause is dropped; OCF's case now rests on C3, the comparison with other backprop-free methods. See [results](PAPER_RUNS_RESULTS_20261004.md).

- **Claim.** Dropout, weight decay and L2-SP applied to backpropagation do not reproduce OCF's advantage.
- **Evidence so far.** L2-SP at two strengths × three rates closed none of the gap (seed 43, EBD backbones, a related protocol).
- **Experiment.** Run C: BP + dropout {0.1, 0.3, 0.5} or weight decay {1e-4, 1e-3, 1e-2} × two rates, on bp_tiny and ebd_s1. Regularized BP gets the **larger** tuning budget, so a negative is conservative.
- **Wording by outcome:** none match OCF → keep C6. Some match → drop the uniqueness clause; C4 still stands, since it never claimed uniqueness.

### C7 — Better robustness under distribution shift ⬜ (E3)

- **Claim.** Because OCF distorts pretrained features less, OCF-fine-tuned networks degrade less under distribution shift than BP-fine-tuned ones.
- **Experiment.** E3: corruption robustness of the selected checkpoints.
- **Wording by outcome:** better → a headline practical benefit, independent of in-distribution accuracy. Same → reported in one line; feature preservation does not buy robustness here. Worse → reported; it would argue against the feature-preservation reading.

### C8 — Scope boundary ✅ (optional strengthening)

- **Claim.** On strongly pretrained networks backpropagation wins, and OCF's advantage is confined to weakly pretrained features.
- **Evidence.** bp_s1 (−3.28, −3.96), bp_long (−16.88), leaky-0.3 (−2.61), ResNet-20 pilot (OCF 65.4 vs BP 80.6), few-shot regime (0/9).
- **Caveat.** The ResNet pilot had the same bottom-of-grid defect and barred epoch 0. E4 re-runs it fairly. Expected to remain a loss.

---

## 4. What is done

**Earlier directions, for the record** (each documented separately):

| Phase | Dates | Result | Kept for the paper? |
| --- | --- | --- | --- |
| EBD → OCF | Sep 12–15 | EBD cannot fine-tune; OCF ≈ BP at the readout | ✅ motivation + C1 |
| Does OCF beat BP? | Sep 15–17 | Wins on EBD backbones; loses few-shot and on leaky | ✅ scope |
| BP controls | Sep 18 | Survived rate tuning and L2-SP; +1.14 on 9 fresh cells | ✅ C6 (L2-SP) |
| ResNet-20 pilot | Sep 18 | OCF 65.4 < head 67.3 < BP 80.6 | ✅ C8 |
| Diagnostics | Sep 17 | Accurate feedback generalizes worse | ✅ C4 |
| Architecture co-design | Sep 19–20 | Cross-path term; corrected rule = BP | Appendix at most |
| Compatibility predictor | Sep 20–21 | Sign flip called in advance (+4.58) ✓; ranking failed | ✅ discovery of the weak-feature regime |
| Spectral/comparator | Sep 21 | Shelved | — |

**Infrastructure.** 141 tests pass on GPU. Eleven usable CNN backbones plus ResNet-20. Uniform outcome protocol. Pre-registration: seven SHA-256-hashed protocol and prediction documents. The protected assessment partition has never been read. Dropout added on 3 October with tests, including a mutation check.

**Locked runs, all complete on 4 October** ([results](PAPER_RUNS_RESULTS_20261004.md)):

| Run | Result |
| --- | --- |
| A — competitive replication, seed 54 | 5 of 5 cells agree in sign with seed 43 (C2) |
| B — the crossing | Failed; C5 dropped |
| C — regularization controls | Failed its primary reading; C6 dropped |

---

## 5. What remains

### Experiments

**E1 — Head-to-head on feedback-weight matching's benchmark** *(decides C3 and the venue)*

- **Task.** CIFAR-100 → SVHN fine-tuning of a BP-pretrained 6-layer MLP, matching the FWM paper's setting as closely as the published details allow.
- **Arms.** BP, DFA, FWM, OCF — all four implemented and run by us under one protocol, so the comparison does not depend on reproducing their numbers exactly. Their reported figures are cited alongside.
- **Seeds.** Three target seeds (MLPs are fast).
- **Build.** SVHN loader with the protected-partition scheme; configurable MLP and BP pretraining; dense OCF for arbitrary depth; DFA; FWM (SVD decomposition of pretrained weights, then `W = F·Fᵀ` re-initialization); tests, including the C1 identity on the MLP and FWM's reconstruction at initialization.
- **First step.** Obtain the FWM paper PDF and any released code, to match architecture, width, optimizer and schedule.
- **Cost.** ~1.5 days to implement; a few hours to run.

**E2 — Backprop-free comparator on CNNs** *(C3 on convolutions, where FWM cannot run)*

- DFA and DKP on bp_tiny, ebd_s1 and bp_s1 at seed 54, so Run A's OCF and BP arms are reused.
- Grids from the existing 10-epoch calibration (DFA best `1e-5`, DKP best `1e-4`), each best ± one half-decade plus one extra half-decade below — the same rule Run B used, for the same reason.
- 24 arms, ~5 h. Code exists; queue behind Run C.

**E3 — Robustness under distribution shift** *(C7)*

- Re-run the selected OCF and BP recipes on four backbones with checkpoint saving on. Training is deterministic and saving is verified not to change it, so this doubles as a reproducibility check.
- Evaluate the selected checkpoints on CIFAR-10-C-style corruptions (noise, blur, contrast, brightness, JPEG; five severities) applied to the held-out scoring half — generated in place, no download.
- Optional: source-knowledge retention via a CIFAR-100 linear probe on the fine-tuned convolutional features.
- ~0.5 day to implement; ~2 h to run.

**E4 — Fair ResNet-20 boundary** *(optional; strengthens C8)*

- Re-run with OCF's grid extended downward and epoch 0 selectable, at seed 54. Needs an opt-in for epoch-0 selection in the ResNet runner (the pattern already exists in the contribution study).
- ~30 min of compute plus a small, tested code change.

**Final held-out evaluation** *(strengthens every number)*

- Once every recipe is locked, evaluate the locked checkpoints **once** on the protected assessment partition. This is the reason it was never touched. It needs a deliberate, documented evaluation path, added only at that point.

### Writing

Draft structure in §7. Figures in §7. Every number traced to a run directory and its audit.

---

## 6. Timeline and decision gates

| Week | Dates | Work |
| --- | --- | --- |
| **1** | Oct 3–9 | Runs A/B/C finish and are scored. Queue E2. Implement and test E1 and E3. Obtain the FWM paper and code |
| **2** | Oct 10–16 | Run E1 (3 seeds), E3, E4. Lock recipes. Final assessment-partition evaluation. Figures |
| **3** | Oct 17–23 | Full draft |
| **4** | Oct 24–30 | Internal review, revision, arXiv, submission |

| Gate | When | Decides |
| --- | --- | --- |
| **G1** | after Run B (~Oct 4) | C5 causal, or C4 stays descriptive |
| **G2** | after Run C (~Oct 4) | Keep or drop the uniqueness clause (C6) |
| **G3** | after E1 (~Oct 13) | **Venue** (see §9) |
| **G4** | after E3 (~Oct 15) | C7 in the abstract, in the body, or one line |

---

## 7. Paper outline and figures

1. **Introduction** — why backprop-free fine-tuning matters (hardware, on-device); DFA fails to fine-tune; feedback-weight matching and its limits; our contributions.
2. **Related work** — DFA family; feedback-weight matching; conditioned DFA; EBD; weight mirrors; feature distortion in fine-tuning; zeroth-order fine-tuning (and why it is a different regime).
3. **Method** — OCF; Proposition 1; relation to EBD (no label term), to DFA (data-estimated rather than random feedback), and to Σ⁻¹ conditioning (opposite spectral direction).
4. **Experiments**
   - 4.1 Protocol — splits, stopping-only selection, pre-registration, held-out assessment.
   - 4.2 Feedback-weight matching's benchmark (E1).
   - 4.3 Convolutional fine-tuning across backbones (Run A) with DFA/DKP (E2).
   - 4.4 Why it works — regularization signature (C4), mechanism (Run B), standard regularizers (Run C).
   - 4.5 Robustness under shift (E3).
   - 4.6 Where it stops working (C8).
5. **Discussion** — regime-dependent spectral weighting (Σ for fine-tuning, Σ⁻¹ for from-scratch training); limitations: `classes × width` memory, scale, a single CNN family for the positive result.

| Figure | Content |
| --- | --- |
| 1 | Schematic: backprop vs DFA vs OCF credit paths |
| 2 | E1 bar chart: BP, DFA, FWM, OCF on FWM's benchmark |
| 3 | Δ(OCF − BP) against backbone source accuracy — the regime map |
| 4 | Displacement vs training loss vs validation accuracy (C4) |
| 5 | The crossing: `E[J]Σ` vs `E[J]` on weak and strong backbones |
| 6 | Accuracy vs corruption severity (E3) |

---

## 8. Risks and mitigations

| Risk | Likelihood | Mitigation |
| --- | --- | --- |
| OCF loses to FWM on FWM's MLP benchmark | Real | C3 fallback: the convolutional result stands alone, since FWM cannot run there |
| FWM cannot be replicated exactly | Moderate | Implement and run all four methods ourselves under one protocol; cite reported numbers separately |
| "OCF is a minor variant of EBD" | Real | State the relationship in the method section, and show EBD fails to fine-tune where OCF succeeds |
| Run B's crossing fails | Real (warning already recorded) | C4 survives as a described signature; C5 is dropped |
| Regularizers reproduce OCF (Run C) | Moderate | Drop only the uniqueness clause |
| "The accuracies are low" | Certain to be raised | Decomposition table (data budget, backbone strength); the ResNet row at 80.6%; the literature norm (~67% CIFAR-10 in conditioned DFA) |
| Scale | Certain | FWM's accepted scale is comparable (MLPs, ViT-Tiny); state the `classes × width` limit openly |
| Reframing again after a bad result | The historical failure mode | The claims register fixes the fallback wording **now**, before results |

---

## 9. Venue strategy

Exact 2027 deadlines are to be verified; typical cycles are given.

| G3 outcome | Target |
| --- | --- |
| OCF > FWM on its benchmark, and > DFA/DKP on CNNs | ICML 2027 (deadline typically late January) — time remains to strengthen; arXiv once the draft is complete |
| OCF ≈ FWM | TMLR (rolling) or ICML 2027 |
| OCF < FWM on MLPs | TMLR with the convolutional result as the contribution; a backprop-alternatives workshop in parallel |

---

## 10. Standing rules

1. Every run's readings are written and hashed **before** launch.
2. Selection on the stopping half only; scoring never selects; grid edges are reported, never silently extended. A declared amendment is allowed only before the run it affects and must rest on data from other seeds.
3. The assessment partition is read once, for final numbers, after every recipe is locked.
4. **No new directions.** The claims register above, with its fallbacks, is the paper. If a result is bad, apply its fallback wording; do not reframe.
