# E1 — FWM's fully connected benchmark: results (24 November 2026)

Protocol: [E1_FWM_BENCHMARK_PROTOCOL_20261123.md](E1_FWM_BENCHMARK_PROTOCOL_20261123.md), hashed in `PROTOCOLS_20261123.sha256` before the run.
Run: `runs/e1_fwm_benchmark_20261123`; summary in `e1_summary.md` / `.json` there.
300 arms: 2 targets × 3 seeds × 50. Source MLP: 33.8% CIFAR-100 development accuracy.

## Declared readings

Mean over seeds 61–63, scoring half, 95% t interval with df = 2.

**CIFAR-100 → CIFAR-10**

| | Linear probe | BP | DFA | FWM (our port) | OCF |
| --- | ---: | ---: | ---: | ---: | ---: |
| Accuracy | 54.46 | **56.85** | 54.08 | 47.12 | 52.97 |
| Macro F1 | 54.19 | 56.94 | 53.84 | 47.10 | 52.75 |
| Macro AUC | 87.46 | 88.15 | 87.07 | 74.72 | 86.74 |

OCF minus each method:
- FWM: **+5.85** [+4.50, +7.19], win
- DFA: −1.11 [−1.56, −0.66], loss
- BP: −3.88 [−5.39, −2.37], loss
- Linear probe: **−1.49** [−2.34, −0.65], loss

**CIFAR-100 → SVHN**

| | Linear probe | BP | DFA | FWM (our port) | OCF |
| --- | ---: | ---: | ---: | ---: | ---: |
| Accuracy | 48.72 | **80.46** | 77.47 | 76.81 | 77.13 |
| Macro F1 | 47.90 | 80.44 | 77.51 | 76.82 | 77.16 |
| Macro AUC | 81.22 | 94.43 | 93.25 | 89.03 | 94.16 |

OCF minus each method:
- FWM: +0.33 [−2.76, +3.41], tie
- DFA: −0.34 [−3.41, +2.73], tie
- BP: −3.33 [−5.65, −1.00], loss
- Linear probe: +28.41, win

## What this does and does not support

1. **The CIFAR-10 "win over FWM" cannot be read as beating FWM.**
   - Our FWM port scores *below* our DFA on CIFAR-10 (47.1 vs 54.1), the opposite of the paper's finding that FWM improves on DFA.
   - The likely causes are on our side:
     - a 30-epoch budget, where the released scripts allow up to 5,000 epochs with test-set selection;
     - FWM re-drawing layer 0 at random (released `pretrained=False`), which turns fine-tuning into training from scratch under a short budget;
     - our one deviation in the feedback-training loss.
   - The declared label "win" is kept, but the claim it would license is withheld. The fixed wording becomes: "our port of FWM underperformed DFA in our protocol; a faithful comparison needs FWM's own training budget."
2. **On SVHN, OCF ties FWM and DFA.** All three are far above the linear probe (+28 points) and 3.3–3.7 points below BP.
3. **On CIFAR-10, OCF is below DFA and below the linear probe.** On this MLP, OCF's hidden-layer updates did not help.
4. **DFA fine-tunes this MLP without difficulty.** It is near the linear probe on CIFAR-10 and +28.8 above it on SVHN. In our protocol, the premise "DFA cannot fine-tune BP-pretrained fully connected networks" does not reproduce.
5. **C3 on MLPs: not supported.** OCF does not outperform the other backprop-free rules here. PLAN.md §7 assigns this outcome the following wording: "the MLP result is reported as a limitation; C3 rests on the CNN result (E2b)."

## Notes

- **OCF with SGD diverged in 26 of 30 arms** (non-finite parameters). OCF's covariance feedback is unnormalized, so plain SGD at the shared grid was unstable. Every selected OCF arm used AdamW.
  - On CIFAR-10, seed 61, OCF selected AdamW 1e-5, **the bottom edge** of its grid. This is reported, not extended.
- No other method failed.
- Selected epochs are spread across 6–30. Several sit at 30, which is the horizon, so longer training could change some results. This matters most for FWM, which re-trains layer 0.
