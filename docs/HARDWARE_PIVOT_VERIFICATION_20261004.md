# Hardware-pivot verification — 4 October 2026

**Question:** should the project commit to [the hardware pivot](HARDWARE_PIVOT_PROPOSAL_20261004.md) — OCF as model-free in-situ fine-tuning on imperfect hardware, headlined by "Proposition 2"?

**Verdict: no.**
- Proposition 2 holds only in a narrow form, and even there it doesn't separate OCF from a realistic digital twin.
- Prior work already covers model-free physical learning, correcting twin mismatch, post-deployment drift compensation, and backprop-free adaptation of pretrained networks on crossbars.
- The direction is neither new enough nor strong enough to lead the paper.

The adopted direction is in [FINAL_RESEARCH_DIRECTION.md](FINAL_RESEARCH_DIRECTION.md). Report 1 is unaffected: its hardware material says only that backpropagation is unavailable on such hardware, which remains true.

---

## 1. Is Proposition 2 valid, and how far does it extend?

**Setting.** The last hidden layer is `h_L = φ(u_L)` with `u_L = W_L h_{L−1}`. It feeds a device readout `ŷ = W̃ h_L + c + η`, where the learner does not know `W̃`.

| Claim | Status | Evidence |
| --- | --- | --- |
| **Representation-level credit**, with an affine readout and zero-mean noise uncorrelated with `h_L`: `g_OCF = Σ_h g_true`, so `g_trueᵀ g_OCF = g_trueᵀ Σ_h g_true ≥ 0` | **Valid** | Follows from `Σ_h ⪰ 0`. Numerically, 0 negatives in 4,000 examples |
| Extends to the **parameter gradient** of the layer producing `h_L` | **Not guaranteed** | The per-example inner product is `gᵀ D Σ g ‖h_{L−1}‖²`, where `D` is the ReLU mask. A two-unit counterexample gives **−0.80**: one unit active, two units correlated at −0.9. A synthetic ReLU network produced no negatives (0% of examples and of 500 batches). Typical, then, but not guaranteed |
| Extends to **deeper layers** | **No** | Only Stein's approximation `Cov(ŷ, h_k) ≈ E[J̃_k] Σ_k` applies. It is loose: the measured Stein residual is 0.27–0.77 across the convolutional layers of eleven backbones |
| Survives **non-affine readouts** (ADC saturation, IR drop, nonlinear I–V) | **No** | Then `Cov(ŷ, h) ≠ W̃Σ`. Exactness is lost under precisely the effects real crossbars add |
| Covers the **realized weight change** on the device | **No** | The proposition is about the credit signal. The realized change still passes through the device's own update non-idealities (§4) |

### Why even the valid part does not help

Proposition 2 guarantees only the *sign* of OCF's credit. Its selling point was the contrast with a digital twin, whose credit *can* turn against the true credit. Under random device mismatch, the twin's credit does not turn:

| Device error σ in `W̃ = W(1+σε)` | Twin credit cosine, mean (min) | Operator cosine `cos(W, W̃)` | Negative cases |
| --- | ---: | ---: | ---: |
| 0.05 | 0.999 (0.998) | 0.999 | 0 / 12,800 |
| 0.1 | 0.995 (0.992) | 0.995 | 0 / 12,800 |
| 0.2 | 0.981 (0.969) | 0.981 | 0 / 12,800 |
| 0.4 | 0.929 (0.878) | 0.929 | 0 / 12,800 |
| 1.0 | 0.708 (0.542) | 0.708 | 0 / 12,800 |
| 2.0 | 0.445 (0.187) | 0.446 | 0 / 12,800 |

Three consequences follow.

1. **The guarantee does not separate the methods.** Even at 200% random device error, the twin never produced anti-aligned credit. Systematic mismatch can do worse, but that is exactly what dual adaptive training corrects (§2).
2. **Alignment does not decide accuracy in any case.** OCF's own operator at fc3 has cosine `cos(W̃Σ, W̃)` of only 0.06–0.24 across the eleven backbones measured: 0.06–0.08 on EBD backbones and 0.14–0.24 on backprop-pretrained ones. That is lower than the twin's at σ = 2, yet OCF fine-tunes well on weak backbones, and P0 found it does best where it is *least* aligned.
3. **The accuracy question therefore reduces to one already answered.** At realistic mismatch, a twin gives backpropagation with a nearly correct gradient. "OCF versus backpropagation" is what Runs A–C measured. OCF wins only on weakly pretrained backbones, and there backprop with dropout recovers 70% of OCF's lead on one backbone and beats it on another (Run C). A crossover would need mismatch so severe that the obvious response is to recalibrate the twin.

These cosines are for a single layer. Errors compound through a deep twin, but physics-aware training needs only approximate alignment (§2).

**Sources:**
- Script and output: [`verify_prop2.py`](../runs/hardware_pivot_verification_20261004/verify_prop2.py) and [`output.txt`](../runs/hardware_pivot_verification_20261004/output.txt).
- OCF's fc3 cosines: `ocf_vs_mean_jacobian` at fc3 in `runs/anchor_predictors_*/results.json`. At fc3 the mean Jacobian is the readout, so this is exactly `cos(W̃Σ, W̃)`.
- Stein residuals: the same files.

---

## 2. How robust is physics-aware training to twin mismatch?

- **By design.** Physics-aware training runs the forward pass on the hardware. The digital model need only produce a gradient "approximately aligned with the true gradient", which often makes it a drop-in replacement for in-silico training ([Wright et al., *Nature* 2022](https://pmc.ncbi.nlm.nih.gov/articles/PMC8791835/)).
- **Systematic errors are already handled.** Dual adaptive training adds systematic-error prediction networks. It adapts to substantial systematic errors and outperforms state-of-the-art in-situ training ([Zheng et al., *Nat. Mach. Intell.* 2023](https://www.nature.com/articles/s42256-023-00723-4)).
- **Robustness transfers.** Sharpness-aware training gives physical networks robustness that carries over to imperfect hardware ([*Nat. Commun.* 2026](https://www.nature.com/articles/s41467-026-68470-9)).
- **A stale twin can be recalibrated.** That is the first answer a reviewer will give to any "stale twin" scenario.

**On the proposed 2D phase diagram** (device degradation × twin staleness): it is the right design for locating a crossover, but the expected result contains no new finding.
- **On weak backbones**, OCF leads everywhere, even with no mismatch, because it already leads exact backprop there (Run A). Run C showed that this lead is largely recovered by regularizing backprop, so a fair diagram needs physics-aware training with dropout.
- **On strong backbones**, the twin leads until the mismatch is severe enough to call for recalibration.

At most an appendix.

---

## 3. Who already owns the idea?

| Claim | Prior work |
| --- | --- |
| Model-free physical learning | <ul><li>Physical local learning (PhyLL), which trains without a model of the physical layers ([Momeni et al., *Science* 2023](https://www.science.org/doi/10.1126/science.adi8474))</li><li>Fully forward mode training, in-situ training that reaches ideal-model accuracy ([*Nature* 2024](https://www.nature.com/articles/s41586-024-07687-4))</li><li>Agnostic equilibrium propagation, which learns without knowing the system's parameters ([Scellier et al. 2022](https://arxiv.org/pdf/2205.15021))</li><li>Zeroth-order gradients estimated from measured feedback ([metasurface networks, 2026](https://pmc.ncbi.nlm.nih.gov/articles/PMC13439180/))</li><li>Reinforcement-learning training of optical processors ([2026](https://www.nature.com/articles/s41377-025-02148-7))</li><li>Bio-inspired backprop-free optical training ([2026](https://www.nature.com/articles/s41377-026-02394-3))</li></ul> |
| Correcting twin mismatch | Physics-aware training (2022), dual adaptive training (2023), sharpness-aware training (2026), all above |
| Post-deployment drift recovery | <ul><li>Global drift compensation ([Joshi et al. 2020](https://arxiv.org/pdf/1906.03138))</li><li>Batch-norm recalibration without rewriting devices</li><li>Lightweight digital compensation vectors ([VeRA+, 2026](https://arxiv.org/pdf/2603.26016))</li><li>Neural-network calibration of crossbars ([ACM](https://dl.acm.org/doi/10.1145/3767110.3767124))</li><li>In-situ memristor learning ([*Nat. Commun.* 2018](https://www.nature.com/articles/s41467-018-04484-2))</li></ul> |
| **Model-free post-deployment adaptation of pretrained networks** | DFA for online adaptation of pretrained spiking networks on RRAM crossbars ([2025](https://arxiv.org/html/2502.06736v1)) |

**Does narrowing the claim rescue it?** Narrowed to "model-free post-deployment fine-tuning or recovery of pretrained networks after drift", it amounts to *a different feedback matrix than DFA's*. In that setting, simpler compensation methods already recover drift without any learning rule. The contribution would be incremental, and it would face strong, cheap baselines.

---

## 4. Is the imperfection suite realistic and sufficient?

**No.** The proposal modelled programming error, read noise, drift and ADC quantization. Diagnostic studies built on AIHWKit use six representative perturbation classes ([AIHWKit](https://arxiv.org/html/2307.09357v2); [controlled diagnostic study, 2026](https://arxiv.org/pdf/2605.09416)):
- read noise
- device variability
- drift
- **stuck-at faults**
- **IR drop**
- ADC discretization

On-chip *learning* adds update non-idealities on top:
- **asymmetric, state-dependent updates** ([2025](https://arxiv.org/pdf/2502.06309); [2026](https://arxiv.org/html/2602.21321v2))
- **limited conductance states** ([2025](https://arxiv.org/pdf/2510.02516))

Two of these omissions matter in particular:
- **IR drop and saturation** are the non-affine effects that break Proposition 2's exactness. Leaving them out would have hidden the proposition's main limitation.
- **Limited conductance states** threaten OCF specifically. On backprop-pretrained backbones it moves conv2 3.5–7.4× less than backprop does over a run (Run A), so its small updates risk falling below the smallest change a device can make.

---

## 5. Decision

- **Not adopted**, neither as the headline nor as a pivot.
- **One narrow statement may appear as a remark.** OCF's feedback is estimated from forward-pass statistics, so at the last hidden layer it reflects the readout the hardware actually computes, with no model of that hardware. The remark supports Report 1's motivation and claims nothing beyond it. In particular, it makes no claim that OCF beats a calibrated model.
- **Adopted direction:** backprop-free fine-tuning of the convolutional layers of pretrained networks, the framing already in Report 1. See [FINAL_RESEARCH_DIRECTION.md](FINAL_RESEARCH_DIRECTION.md).
- **Report 1:** unchanged by this verification.
