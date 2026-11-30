> **REJECTED after verification on 4 October 2026 — kept only as a record.** Proposition 2 holds only for representation-level credit at an affine readout and is practically irrelevant: a digital twin with 40% random device error keeps credit cosine 0.93, so the guarantee doesn't separate OCF from a twin (OCF's own operator at that layer measures only 0.06–0.24 on eleven real backbones, and alignment does not decide accuracy anyway). Prior work already owns model-free physical learning, twin-mismatch correction and drift compensation. See [HARDWARE_PIVOT_VERIFICATION_20261004.md](HARDWARE_PIVOT_VERIFICATION_20261004.md); the adopted direction is [FINAL_RESEARCH_DIRECTION.md](FINAL_RESEARCH_DIRECTION.md).

# Final Research Direction

## Fine-Tuning Without a Model of the Machine: Output-Covariance Feedback for In-Situ Learning on Imperfect Hardware

*Decided 4 October 2026. This document supersedes the framing in [PROJECT_PLAN.md](PROJECT_PLAN.md) while keeping all of its evidence, protocol and comparator work. It is the reference for Report 2 (19 November 2026), the course demo, and the research paper that follows.*

---

## 1. Summary

AI hardware deployed at the edge — analog in-memory accelerators, neuromorphic chips, physical neural networks — must often adapt a pretrained model in place: to a new task, or to recover accuracy as its own devices drift. It cannot run exact backpropagation. Either it has no backward pass at all, or the backward pass runs through a **digital model** of the hardware, and that model is wrong: devices are programmed imprecisely, add read noise, and drift over time.

We propose **output-covariance feedback (OCF)** as a *measurement-based* learning rule for this setting. Each hidden layer is updated from the output error broadcast through `F_k = Cov(ŷ, h_k)`, a statistic **measured on the device itself**. OCF needs no backward pass, no transposed weights and no model of the hardware. We prove that at the last hidden layer OCF's feedback equals the hardware's **true** effective readout times the activity covariance, whatever the device error. Its credit therefore never points against the true credit, while a digital twin's credit can. We evaluate OCF against the realistic alternatives — backpropagation through a digital twin (physics-aware training), direct feedback alignment, zeroth-order optimization, and feedback-weight matching — on ideal hardware and on simulated imperfect hardware across a sweep of mismatch and drift.

---

## 2. Why this direction — the rethink

**What the evidence says.** Across two independent target seeds, OCF matches or beats learning-rate-tuned backpropagation when fine-tuning weakly pretrained CNNs (+4.58 and +3.58 on the weakest), ties on mid-strength backbones and loses on strong ones. But two controlled runs showed that **wherever exact backpropagation is available, regularized backpropagation matches or beats OCF**: BP with dropout recovered 70% of OCF's lead on the weak backbone and beat it by 2.10 on another (Run C), and OCF's covariance weighting is not the cause of its advantage (Run B). Asking *"where does OCF beat exact backprop?"* has a disappointing answer.

**The better question.** *Where do backpropagation's assumptions fail?* Backprop needs an exact, differentiable model of the computation. Deployed hardware violates that in two ways:

| Setting | What happens to backprop | What OCF needs |
| --- | --- | --- |
| **I. Backprop unavailable** — no backward pass on the device | Not usable; only backprop-free rules remain | Only forward-pass statistics and a broadcast error |
| **II. Backprop biased** — the backward pass uses a digital twin that does not match the device | Gradients are computed for the *wrong* network, and the error grows with mismatch and drift | The same, measured on the real device, so it reflects the device as it actually is |

**The theory we already have predicts the win.** Proposition 1 says `Cov(Wh, h) = WΣ`. Applied to a device whose true readout is an unknown `W̃`, the covariance OCF *measures* is `W̃Σ` — the true one. Backprop through a twin uses the nominal `W`. That is Proposition 2 (§5): a two-line, certain result that turns OCF's defining property — it learns from what the hardware *does*, not from what we think it is — into a guarantee.

**Why not the alternatives.**
- *OCF as a general fine-tuning method:* the evidence shows exact, regularized backprop is as good or better when available.
- *A pure benchmark paper:* low-risk research, but the course requires a novel proposed method, and a benchmark has the weakest demo. Its rigour is kept here as Setting I.
- *A new learning rule:* another outcome-dependent bet.

This direction keeps everything already built. It stops competing where backprop is strong and moves to the setting where backprop is structurally handicapped and the existing theorem already favours OCF.

---

## 3. The real-world problem

> An image classifier, pretrained offline, is programmed onto an analog in-memory accelerator in a deployed edge device. Programming error and read noise cost accuracy immediately, and conductance drift erodes it further over weeks. The device must recover — and sometimes learn a new label set — **on the chip**, with no accurate model of its own imperfect hardware and without shipping data back to a server.

This is not hypothetical. Programming error, read noise and drift are measured properties of phase-change and resistive memories, and *hardware-aware training* exists precisely because deployed accuracy degrades. The standard way to train physical hardware, physics-aware training, uses a digital model for the backward pass and works only while that model is "approximately aligned" with the device.

---

## 4. Research questions

| RQ | Question | Setting |
| --- | --- | --- |
| **RQ1** | Can a backprop-free rule fine-tune the *convolutional* layers of a pretrained network competitively — beating the rules that exist (DFA, zeroth-order, feedback-weight matching)? | I |
| **RQ2** | Is OCF's credit provably robust to unknown hardware mismatch, where a digital twin's is not? | Theory |
| **RQ3** | As mismatch and drift grow, where does model-free OCF overtake backpropagation through a digital twin? | II |
| **RQ4** | Can OCF recover drift-degraded accuracy on-device, with no model of the hardware? | II (demo) |

---

## 5. Method and theory

### OCF, fully backpropagation-free

Every hidden layer — convolutions **and** FC3 — is updated by OCF; the readout by its local delta rule. *(The controlled variant used in Runs A–C trained FC3 by backprop in every arm; it remains as an ablation, not as the main method.)* On a device, OCF requires:
1. The forward pass, run on the hardware.
2. Each layer's measured activity (digitized between layers on in-memory accelerators) and the measured output.
3. A broadcast of the output `ŷ` and error `e` to every layer.
4. A running estimate `F_k = Cov(ŷ, h_k)` and a local outer-product update — the update form analog crossbars implement natively.

### Proposition 1 (proved, verified to 6.4×10⁻¹⁵)

For a linear readout `ŷ = W h_L + c`: `Cov(ŷ, h_L) = W Σ_L`, so OCF's signal is the backprop signal preconditioned by `Σ_L`.

### Proposition 2 (new) — mismatch-robust credit

Suppose the device's readout computes `ŷ = W̃ h_L + c + η`, where `W̃ = W + Δ` is **unknown** to the learner (programming error, drift) and `η` is zero-mean noise independent of `h_L`. Then:

1. The measured feedback is `F_L = Cov(ŷ, h_L) = W̃ Σ_L` — the *true* readout, for any `Δ`.
2. OCF's credit `s_OCF = Σ_L W̃ᵀe` satisfies `⟨s_OCF, g⟩ = gᵀ Σ_L g ≥ 0` for every error `e` and every mismatch `Δ`, where `g = W̃ᵀe` is the true credit. **It never points against the true credit.**
3. Twin credit `s_twin = Wᵀe` satisfies `⟨s_twin, g⟩ = ‖g‖² − ⟨Δᵀe, g⟩`, which turns **negative** once the mismatch component is large enough.
4. Independent zero-mean measurement noise on `h_L` leaves `F_L` unbiased.

*Proof:* `Cov(W̃h + c + η, h) = W̃ Cov(h) + Cov(η, h) = W̃Σ`; the inner products follow from `Σ ⪰ 0`. ∎

**Remarks.** (i) For deeper layers, Stein's lemma gives `Cov(ŷ, h_k) ≈ E[J̃_k] Σ_k`, the device's own averaged Jacobian — approximate, but it targets the *true* device, unlike a twin. (ii) Under drift, the moving average tracks `W̃(t)` with a lag of about `1/(1−ρ)` = 100 updates, while a twin's error accumulates until it is recalibrated. (iii) The guarantee is stated for the credit reaching the layer's activity; after the activation mask it is not guaranteed pointwise, which is why RQ3 needs experiments.

---

## 6. Experimental design

### Setting I — ideal hardware, backprop unavailable (RQ1)

- **Backbones:** the existing CIFAR-100 CNN ladder (BP-tiny 16.4%, BP-short 26.0%, BP 34.4–36.8%, BP-long 31.6%, EBD 14.6–16.6%) and ResNet-20 (67.8%).
- **Target:** CIFAR-10, 500 images per class, plus the 2,000-per-class data-scale check.
- **Methods:** OCF (fully BP-free), DFA, zeroth-order (MeZO-style SPSA, compared at matched forward passes), feedback-weight matching (on the dense layers FC3 and readout, the part it supports, and on its own CIFAR-100→SVHN MLP benchmark), linear probe as the floor, and exact BP as the upper bound.
- **Already measured:** OCF vs exact BP on five backbones × two seeds (Run A), the mechanism test (Run B), and the regularization controls (Run C).

### Setting II — imperfect hardware, backprop biased (RQ2–RQ4)

**Hardware model** — applied to every layer's forward pass, with severities swept rather than claimed device-exact:

| Non-ideality | Model | Sweep |
| --- | --- | --- |
| Programming error | `W̃ = W ⊙ (1 + σ_p ε)`, `ε ~ N(0,1)` fixed after programming | `σ_p ∈ {0, 0.05, 0.1, 0.2, 0.4}` |
| Read noise | each layer's output `+ N(0, σ_r²·s²)` per evaluation | `σ_r ∈ {0, 0.02, 0.05}` |
| Conductance drift | `W̃(t) = W̃(t₀) ⊙ (t/t₀)^(−ν)`, `ν` drawn per device, with global drift compensation for all methods | mean and spread around published phase-change memory values |
| ADC quantization | 8-bit activations between layers | on / off |

**Methods** — all fine-tune the same deployed network through the same noisy forward pass:

| Method | Needs a model of the device? | Role |
| --- | --- | --- |
| BP with a perfect model (knows `W̃`) | yes, exact | Oracle upper bound — not deployable |
| **Physics-aware training** (digital twin with nominal `W`) | yes, mismatched | The realistic backprop baseline |
| Feedback-weight matching | yes, nominal weights | Backprop-free SOTA (dense layers) |
| DFA | no — random feedback | Model-free SOTA |
| Zeroth-order (SPSA) | no — perturbations | Model-free SOTA |
| **OCF (proposed)** | **no — measured covariance** | |
| No adaptation | — | Lower reference |

**Experiments:**
- **E-mismatch:** accuracy versus mismatch severity, on a weak (BP-tiny) and a strong (BP) backbone, two seeds. *Output: a crossover curve — the severity σ\* beyond which OCF overtakes the twin.*
- **E-drift:** accuracy over simulated deployment time with drift; methods adapt continuously or periodically. *Output: accuracy-versus-time curves — the demo figure.*
- **E-transfer:** learning a new task (CIFAR-10) on imperfect hardware.
- **E-credit:** measured cosine of each method's credit with the device's true credit, across severities, as a direct test of Proposition 2.

### Metrics

Five classification metrics as committed in Report 1 — **accuracy, macro precision, macro recall, macro F1, macro AUC** — plus: accuracy recovered relative to pre-drift, updates and forward passes needed to recover, credit cosine with the true device gradient, and weight displacement.

### Protocol (unchanged)

Training partition only, with disjoint stopping/scoring halves; each method selects its rate and epoch on the stopping half; every protocol and prediction SHA-256-hashed before running; every run audited; the protected assessment partition evaluated once, at the end.

---

## 7. Claims register — every claim has a fallback

| ID | Claim | Status | If it fails |
| --- | --- | --- | --- |
| **C1** | OCF's feedback is exactly `WΣ` at the readout | ✅ proved and verified | — |
| **C2** | Under unknown mismatch, OCF's last-layer credit never opposes the true credit; a twin's can | ✅ provable (§5) | — |
| **C3** | OCF fine-tunes convolutional layers competitively with exact BP on weakly pretrained backbones | ✅ two seeds | — |
| **C4** | OCF outperforms other backprop-free rules (DFA, zeroth-order, feedback-weight matching) | ⏳ Setting I | "Matches the best backprop-free rule, and is the only one that handles convolutions without a device model" |
| **C5** | **Beyond a mismatch severity σ\*, OCF overtakes backpropagation through a digital twin** | ⏳ Setting II — the headline | Report each method's robustness margin as a regime map, with OCF as the model-free option carrying a guarantee |
| **C6** | OCF recovers drift-degraded accuracy on-device with no hardware model | ⏳ Setting II | Report partial recovery and the recovery-versus-model-access trade-off |
| **C7** | OCF's benefit over exact BP behaves like regularization and is not unique (dropout reproduces it) | ✅ Run C | — |
| **C8** | On strongly pretrained networks with exact backprop available, BP wins | ✅ | — |

---

## 8. Risk ledger

| Level | What it rests on | Confidence |
| --- | --- | --- |
| **Floor** | C1, C2, C3, C7, C8 — proved or measured | Certain |
| **Likely** | C4 — DFA is documented to fail at fine-tuning; zeroth-order is slow at matched budgets | High |
| **Upside** | C5, C6 — the headline | Uncertain until the pilot |

**If the upside fails, the paper still exists:** an exact theory of covariance feedback, a provable robustness guarantee, the first competitive backprop-free fine-tuning of convolutional layers, and a regime map of when each method survives hardware mismatch.

### Gate E0 — a one-day pilot that decides the headline

- **Setup:** BP-tiny and BP backbones; programming error `σ_p ∈ {0, 0.1, 0.3}`, first on the readout and FC3 only, then on all layers; fully BP-free OCF against physics-aware training, oracle BP and DFA; one seed, 40 epochs.
- **Question:** does the twin degrade with mismatch while OCF holds?
- **Readings, fixed before running:**
  - Twin falls below OCF at `σ_p = 0.3` on either backbone → C5 is the headline; run the full Setting II.
  - Twin stays above OCF at every severity → C5 becomes a robustness regime map; the headline reverts to C4, and Setting II shrinks to E-credit and E-drift.
- **Cost:** about a day to implement the hardware simulator and the twin; about two hours of GPU time.

---

## 9. Demo

A live, side-by-side **"drift and recover"** demonstration:
1. Deploy the pretrained CNN onto the simulated accelerator — show the accuracy drop from programming error.
2. Advance simulated time — show drift eroding accuracy further.
3. Press **adapt**: three panels run concurrently — no adaptation, digital-twin backprop, OCF — with accuracy curves updating live, a counter of backward passes (OCF: **0**), and a "device model required" indicator (OCF: **no**).
4. Add a **new label set** on the chip, as the transfer case.

It shows the real-world problem, the method and the result in one picture.

---

## 10. What is reused and what is new

| Already built | New |
| --- | --- |
| OCF, DFA, Kolen–Pollack and EBD implementations; mean-Jacobian oracles; ResNet-20 OCF port | Hardware non-ideality simulator (forward-pass wrapper) |
| Uniform outcome protocol, stopping/scoring splits, audits, pre-registration | Physics-aware-training baseline (hardware forward, nominal-model backward) |
| 11 pretrained CNN backbones and ResNet-20 | Zeroth-order (SPSA) baseline; feedback-weight matching |
| Runs A, B, C; the 2,000-per-class config | Proposition 2 and the credit-cosine measurement |
| Dropout support (141 tests) | Demo application |
| Report 1 (its introduction already motivates neuromorphic, physical and edge hardware) | Report 2 |

*Note:* the earlier direct Kolen–Pollack port failed in stage 2A. It is used as a comparator only if it first reproduces a published result; otherwise zeroth-order replaces it among the four state-of-the-art methods.

---

## 11. Work plan

| Dates | Work |
| --- | --- |
| **Oct 4–7** | Finalize and submit Report 1 (optionally adding Setting II and Proposition 2 to the methodology) |
| **Oct 8–10** | Hardware simulator, twin baseline, fully BP-free OCF config, tests; **Gate E0** |
| **Oct 11–24** | Setting I comparators (DFA, zeroth-order, feedback-weight matching); Setting II: E-mismatch, E-credit, E-drift |
| **Oct 25 – Nov 5** | E-transfer; data-scale run; analysis and figures; demo build |
| **Nov 6–19** | Report 2 (8–10 pages), code release, final assessment-partition evaluation |
| **Late Nov** | Presentation and demo |
| **Dec – Jan** | Paper version: ResNet-20 under Setting II, device-calibrated models (e.g. IBM's analog hardware toolkit), ICML 2027 submission (deadline typically late January — verify) |

---

## 12. Why this is the strongest option for the class

| Rubric item | How this direction meets it |
| --- | --- |
| Real-world problem | On-chip adaptation of deployed AI hardware that drifts — concrete and current |
| Novel methodology | OCF, plus a new provable guarantee (Proposition 2) |
| 1 proposed + 4 SOTA | OCF vs physics-aware training, DFA, zeroth-order, feedback-weight matching (plus exact BP as oracle) |
| 5 metrics | Accuracy, macro precision, recall, F1, AUC — already computed per arm |
| Analysis depth | Two theorems, a mismatch regime map, credit-alignment measurements, a regularization analysis |
| Demo | Drift-and-recover, live and side by side |
| Rigour | Pre-registered, multi-seed, audited — beyond typical course work |

Being best in the class can't be guaranteed — it depends on execution and on the others' work. But this direction scores on every rubric line, has a theorem almost no course project will have, and has a demo that explains itself.

---

## 13. Publication path

- **Paper:** *Fine-Tuning Without a Model of the Machine: Output-Covariance Feedback for In-Situ Learning on Imperfect Hardware.*
- **Venues:** NeurIPS or ICLR (ML for hardware and learning rules), ICML 2027; a strong hardware-validated version could suit *Nature Communications*-type venues later. TMLR is the floor.
- **Strengthening after the course:** ResNet-20 and ViT-Tiny under Setting II; device-calibrated non-ideality models; real hardware access if a collaborator can provide it.

---

## 14. Key references

- Rumelhart, Hinton & Williams, *Nature* 1986 — backpropagation.
- Nøkland, NeurIPS 2016 — direct feedback alignment.
- Akrout et al., NeurIPS 2019 — weight mirrors and Kolen–Pollack learning.
- Wright et al., [*Deep physical neural networks trained with backpropagation*](https://pmc.ncbi.nlm.nih.gov/articles/PMC8791835/), *Nature* 2022 — physics-aware training.
- Momeni et al., [*Backpropagation-free training of deep physical neural networks*](https://www.science.org/doi/10.1126/science.adi8474), *Science* 2023.
- Malladi et al., NeurIPS 2023 — zeroth-order fine-tuning (MeZO).
- Rasch et al., [*Hardware-aware training for large-scale and diverse deep learning inference workloads using in-memory computing-based accelerators*](https://www.nature.com/articles/s41467-023-40770-4), *Nat. Commun.* 2023.
- Joshi et al., [*Accurate deep neural network inference using computational phase-change memory*](https://arxiv.org/pdf/1906.03138), *Nat. Commun.* 2020.
- Erdogan, Pehlevan & Erdogan, NeurIPS 2025 — EBD.
- Lee & Lee, ICLR 2026 — feedback-weight matching.
- [Low-power spike-based wearable analytics on RRAM crossbars](https://arxiv.org/html/2502.06736v1), 2025 — DFA for on-chip adaptation of pretrained networks.
- Model-free in-situ alternatives: [zeroth-order training of metasurface networks](https://pmc.ncbi.nlm.nih.gov/articles/PMC13439180/) (2026); [reinforcement-learning training of optical processors](https://www.nature.com/articles/s41377-025-02148-7) (2026).
- Momeni et al., [*Training of physical neural networks*](https://arxiv.org/pdf/2406.03372) — review.
