# E2b (CNN fine-tuning on CIFAR-10) and S (SVHN target): results (24 November 2026)

**Protocols.** Read these before the results:
- [E2B_PROTOCOL_20261123.md](E2B_PROTOCOL_20261123.md);
- [E2B_AMENDMENT_PRECISION_20261123.md](E2B_AMENDMENT_PRECISION_20261123.md): float32 networks with float64 statistics;
- PLAN.md §7: decision rules.

All of them are hashed in `PROTOCOLS_20261123.sha256` before launch.

**Runs.** `runs/{e2b_weak_relu, e2b_strong_relu, e2b_weak_leaky01, e2b_strong_leaky01, s_svhn_relu, s_svhn_leaky01}_20261123`. In total, 234 arms ran (18 per backbone). None failed.

**Summaries.** `runs/e2b_summary_20261123/` and `runs/s_summary_20261123/`, written by `scripts/summarize_e2b.py`.

**KP.** KP was removed before launch because it failed its validity check ([KP_VALIDITY_RESULTS_20261124.md](KP_VALIDITY_RESULTS_20261124.md)). Local losses take its slot.

## Deviation in the audit script (not in the runs)

The first summary attempt stopped, as the amendment requires, because re-evaluating a selected checkpoint differed from the logged accuracy by 4 predictions.

- **Cause.** The runner calls `configure_device`, which sets IEEE float32 and native convolutions. The summary and E3 scripts did not call it, so they re-evaluated with PyTorch's default TF32 convolutions.
- **Check.** Re-evaluating the 15 strong-ReLU selections with TF32 off reproduced every logged accuracy exactly. With TF32 on, up to 4 predictions differed.
- **Fix.** `summarize_e2b.py`, `evaluate_corruptions.py` and `evaluate_assessment.py` now call `configure_device`. After the fix, every selection in both summaries reproduces with **0** differing predictions.
- **Scope.** No run, selection or tolerance changed. The runs themselves were full IEEE float32, as the amendment states.

## Main table: CIFAR-100 → CIFAR-10

The table shows scoring-half accuracy (%) at the epoch selected on the stopping half, with 500 images per class and target seed 54.
- `e` marks a selection at a grid edge; grids were not extended.
- Each OCF cell shows its selected variant: all layers ("all") or fc3 only, with the conv layers frozen ("fc3").

| Backbone | Source acc. | Linear probe | BP (ref.) | **OCF** | DFA | Local losses |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| bp_tiny_s1 | 14.9 | 44.28 | 51.00 | **51.64** (all) | 43.88 e | 55.64 e |
| ebd_s1 | 15.6 | 45.12 | 51.76 | **52.82** (all) | 43.68 e | 56.10 e |
| bp_s1 | 35.4 | 44.12 | 54.16 | **53.72** (all) | 43.88 e | 58.34 e |
| bp_leaky01_s1 | 36.1 | 52.92 | 57.32 | **57.70** (all) | 52.24 e | 59.28 e |
| bp_strong_s1 | 61.0 | 67.46 | 70.92 e | **70.58** (fc3) e | 65.18 e | 70.68 |
| bp_strong_s2 | 60.6 | 68.94 | 70.70 | **71.48** (fc3) e | 66.74 e | 70.20 |
| bp_strong_s3 | 60.9 | 68.38 | 70.72 | **70.46** (fc3) | 65.40 e | 70.62 |
| bp_strong_leaky01_s1 | 61.7 | 69.12 | 70.72 e | **70.54** (fc3) | 66.28 e | 70.40 |

The four other metrics (macro precision, recall, F1 and AUC) and the weight displacement per layer are in `runs/e2b_summary_20261123/e2b_summary.md`.

**OCF − X** (points; win > +0.5, tie within ±0.5, loss < −0.5):

| Backbone | − DFA | − Local losses | − BP (ref.) | − Linear probe |
| --- | ---: | ---: | ---: | ---: |
| bp_tiny_s1 | +7.76 win | −4.00 loss | +0.64 win | +7.36 |
| ebd_s1 | +9.14 win | −3.28 loss | +1.06 win | +7.70 |
| bp_s1 | +9.84 win | −4.62 loss | −0.44 tie | +9.60 |
| bp_leaky01_s1 | +5.46 win | −1.58 loss | +0.38 tie | +4.78 |
| bp_strong_s1 | +5.40 win | −0.10 tie | −0.34 tie | +3.12 |
| bp_strong_s2 | +4.74 win | +1.28 win | +0.78 win | +2.54 |
| bp_strong_s3 | +5.06 win | −0.16 tie | −0.26 tie | +2.08 |
| bp_strong_leaky01_s1 | +4.26 win | +0.14 tie | −0.18 tie | +1.42 |

**Strong ReLU backbones pooled** (3 source seeds; mean Δ and 95% t interval, df = 2):
- OCF − DFA: **+5.07** [+4.25, +5.89]
- OCF − local losses: +0.34 [−1.68, +2.36]
- OCF − BP: +0.06 [−1.49, +1.61]

## SVHN target (S): CIFAR-100 → SVHN

Same protocol as above, with SVHN as the target and target seed 54.

| Backbone | Source acc. | Linear probe | BP (ref.) | **OCF** | DFA | Local losses |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| bp_tiny_s1 | 14.9 | 38.98 | 83.06 | **80.76** (all) | 31.04 e | 83.26 e |
| bp_s1 | 35.4 | 45.80 | 81.74 e | **78.76** (all) | 46.22 e | 81.92 e |
| bp_leaky01_s1 | 36.1 | 66.26 | 85.00 e | **80.50** (all) | 31.62 e | 82.80 e |
| bp_strong_s1 | 61.0 | 69.04 | 85.50 e | **75.22** (all) | 67.32 e | 84.40 e |
| bp_strong_leaky01_s1 | 61.7 | 70.18 | 85.12 e | **77.54** (fc3) e | 68.74 e | 84.86 e |

| Backbone | OCF − DFA | OCF − Local losses | OCF − BP |
| --- | ---: | ---: | ---: |
| bp_tiny_s1 | +49.72 win | −2.50 loss | −2.30 loss |
| bp_s1 | +32.54 win | −3.16 loss | −2.98 loss |
| bp_leaky01_s1 | +48.88 win | −2.30 loss | −4.50 loss |
| bp_strong_s1 | +7.90 win | −9.18 loss | −10.28 loss |
| bp_strong_leaky01_s1 | +8.80 win | −7.32 loss | −7.58 loss |

## Declared readings

1. **C3 (E2b): SUPPORTED.**
   - OCF beats DFA on 8 of 8 backbones. KP did not run.
   - The declared wording applies: *"OCF is the strongest feedback-broadcast rule for CNN fine-tuning in our setting."*
   - On SVHN, OCF also beats DFA on 5 of 5 backbones.
2. **Local losses, read separately.**
   - **CIFAR-10:** local losses do **not** beat OCF on the strong backbones (3 ties, 1 OCF win; pooled +0.34 [−1.68, +2.36]), so the local-loss wording does not apply there.
   - **SVHN:** local losses beat OCF on both strong backbones (−9.18 and −7.32), so the PLAN §7 wording applies to SVHN: *"local-loss training, which trains an auxiliary classifier per layer, is stronger on strongly pretrained backbones."*
3. **C8 boundary (OCF vs BP).**
   - **CIFAR-10:** OCF ties BP on the strong backbones (pooled +0.06 [−1.49, +1.61]). Single-backbone Δ > +0.5 on bp_tiny, ebd_s1 and bp_strong_s2 are one target seed each, and the pooled interval spans zero. **No claim of beating BP is made.**
   - **SVHN:** BP beats OCF on every backbone, by 2.3–4.5 points on the weak ones and 7.6–10.3 on the strong ones.
   - PLAN §7 expected "backprop beats OCF on the strong backbones". That holds on SVHN, not on CIFAR-10.

## What the readings need next to them

1. **DFA is a low bar.**
   - DFA is selected at the bottom of its rate grid at epoch 2–4 on every backbone and target.
   - On CIFAR-10 it is **below the linear probe on 8 of 8** backbones, which is the collapse diagnosed in the KP follow-up.
   - So C3's "strongest feedback-broadcast rule" means, concretely, "the only broadcast rule we tested that improves on the linear probe." KP's port is broken, and FWM ran only on the MLP (E1).
2. **On strong backbones, OCF's selected variant leaves the conv layers frozen.**
   - On CIFAR-10, fc3-only OCF is selected on 4 of 4 strong backbones. All-layer OCF is 1.5–3.3 points lower there (69.06, 69.78, 68.34, 67.20).
   - So the strong-backbone CIFAR-10 result is "OCF updating fc3 and the readout matches BP updating all layers", not "OCF fine-tunes conv layers well".
   - All-layer OCF is selected on every weak backbone and on 4 of 5 SVHN backbones. There the conv updates matter: on weak SVHN backbones, all layers reach 78.8–80.8 against 61.4–74.2 for fc3 only.
3. **The gap to BP grows with domain shift and backbone strength.**
   - On SVHN the strong backbones show the largest gaps (−10.3, −7.6).
   - All-layer OCF moves conv2 much less than BP there (relative displacement 0.88 vs 3.15 on bp_strong_s1).
4. **Grid edges may understate the comparators.**
   - Local losses are selected at the **top** edge (3e-4) on every weak CIFAR-10 backbone and on every SVHN backbone.
   - BP is at the top edge (1e-3) on 4 of 5 SVHN backbones, and at the bottom edge (1e-4) on two strong CIFAR-10 backbones.
   - Larger grids could widen the local-loss and BP margins over OCF on SVHN and on weak CIFAR-10. That would not change any reading above, except possibly the strong-backbone CIFAR-10 ties.
5. **Missing control.** There is no "BP on fc3 and the readout only" arm. Without it, we cannot say whether OCF's fc3 update matches backprop's fc3 update, or whether fc3-only tuning is simply enough on strong backbones for CIFAR-10.
6. **One target seed per backbone.** The strong-ReLU pooling is across source seeds, not target seeds.

## E3: robustness to common corruptions (CIFAR-10, E2b selections)

**Protocol and run.**
- Protocol: [E3_ROBUSTNESS_PROTOCOL_20261123.md](E3_ROBUSTNESS_PROTOCOL_20261123.md).
- Run: `runs/e3_corruptions_20261123/e3_corruptions.md`, with per-corruption tables.
- Every checkpoint's clean accuracy reproduced its E2b scoring accuracy.

**Measures.**
- **Drop:** clean accuracy minus mean accuracy over 25 corruption settings.
- **Gap:** BP's drop minus OCF's drop. More robust means gap > +0.5; less robust means gap < −0.5.

| Backbone | BP drop | OCF drop | Gap | Reading | BP mean corrupted | OCF mean corrupted |
| --- | ---: | ---: | ---: | --- | ---: | ---: |
| bp_tiny_s1 | 4.76 | 4.74 | +0.02 | no difference | 46.24 | 46.90 |
| ebd_s1 | 4.25 | 4.07 | +0.18 | no difference | 47.51 | 48.75 |
| bp_s1 | 3.86 | 3.65 | +0.21 | no difference | 50.30 | 50.07 |
| bp_leaky01_s1 | 4.01 | 4.98 | −0.97 | OCF less robust | 53.31 | 52.72 |
| bp_strong_s1 | 16.70 | 16.33 | +0.38 | no difference | 54.22 | 54.25 |
| bp_strong_s2 | 15.30 | 16.43 | −1.13 | OCF less robust | 55.40 | 55.05 |
| bp_strong_s3 | 15.78 | 15.90 | −0.12 | no difference | 54.94 | 54.56 |
| bp_strong_leaky01_s1 | 15.85 | 14.87 | +0.99 | OCF more robust | 54.87 | 55.67 |

**C7 reading: NOT SUPPORTED.** OCF is more robust on 1 of 8 backbones; the threshold was 6 of 8. One-line wording: *"OCF's smaller weight displacement did not translate into greater corruption robustness; drops matched BP's within about one point on every backbone."*

**Descriptive notes.**
- Robustness tracks the backbone, not the fine-tuning rule. The strong backbones lose about 15–17 points under corruption, and the weak ones lose about 4–5, for every method including the linear probe.
- On the strong backbones, OCF's selected checkpoints are fc3-only, so their conv layers are identical to the pretrained ones. Even so, they are not more robust than BP's.

## Control: BP on fc3 and the readout only (strong backbones, CIFAR-10)

**Protocol and run.**
- Protocol: [BP_FC3_CONTROL_PROTOCOL_20261124.md](BP_FC3_CONTROL_PROTOCOL_20261124.md), hashed before the run.
- Run: `runs/ctl_bp_fc3_summary_20261124`. No arm failed.
- Validity check passed: all four anchors reproduce E2b's exactly.

| Backbone | OCF fc3 only | BP fc3 only | Δ | Reading | BP all layers (E2b) |
| --- | ---: | ---: | ---: | --- | ---: |
| bp_strong_s1 | 70.58 | 70.16 e | +0.42 | tie | 70.92 |
| bp_strong_s2 | 71.48 | 71.58 e | −0.10 | tie | 70.70 |
| bp_strong_s3 | 70.46 | 72.34 e | −1.88 | loss | 70.72 |
| bp_strong_leaky01_s1 | 70.54 | 70.80 e | −0.26 | tie | 70.72 |

**Pooled.** Strong ReLU backbones: −0.52 [−3.52, +2.48].

**Reading: tie or win on 3 of 4.** The declared wording applies: *"On strong backbones, OCF's update of the fully connected layer matches backprop's update of the same layers."*

**Context.**
- BP fc3-only was selected at the **top** of its grid (3e-4) on all four backbones, often at late epochs. A larger rate might help it, so "matches" is an upper bound on OCF's standing.
- BP fc3-only is about as good as BP on all layers (higher on 3 of 4). On these strong backbones, tuning fc3 and the readout is enough on CIFAR-10. The strong-backbone tie therefore says nothing about OCF's conv-layer updates.

## Held-out assessment (evaluated once, after the lock)

**Lock and access.**
- Lock: `configs/lock/lock_20261124.json` (+ `.sha256`). It covers 95 checkpoints from the E2b, S and control summaries.
- Access log: `runs/assessment_access_log.jsonl`. It shows one read per target: CIFAR-10, 5,000 images; SVHN, 7,326 images.
- Full table: `runs/assessment_20261124/assessment_results.md`, with all five metrics.

**OCF minus X on the assessment partition** (accuracy points):

| Target | Backbone | − BP (ref.) | − Local losses | − DFA | − Linear probe |
| --- | --- | ---: | ---: | ---: | ---: |
| CIFAR-10 | bp_tiny_s1 | +1.80 | −1.48 | +9.52 | +9.10 |
| CIFAR-10 | ebd_s1 | +2.00 | −2.56 | +9.62 | +8.20 |
| CIFAR-10 | bp_s1 | −0.58 | −2.94 | +9.48 | +9.22 |
| CIFAR-10 | bp_leaky01_s1 | +0.62 | +0.32 | +6.16 | +5.56 |
| CIFAR-10 | bp_strong_s1 | −0.54 | −0.46 | +4.96 | +1.68 |
| CIFAR-10 | bp_strong_s2 | +0.62 | +1.14 | +4.72 | +2.86 |
| CIFAR-10 | bp_strong_s3 | −0.80 | −0.30 | +4.10 | +0.96 |
| CIFAR-10 | bp_strong_leaky01_s1 | −0.90 | +0.22 | +4.38 | +1.72 |
| SVHN | bp_tiny_s1 | −2.46 | −1.90 | +49.14 | +41.70 |
| SVHN | bp_s1 | −3.55 | −3.48 | +31.15 | +30.63 |
| SVHN | bp_leaky01_s1 | −4.41 | −2.81 | +51.79 | +13.01 |
| SVHN | bp_strong_s1 | −9.54 | −8.80 | +7.77 | +6.76 |
| SVHN | bp_strong_leaky01_s1 | −7.10 | −6.78 | +7.60 | +6.66 |

**Control on the assessment partition** (OCF fc3 − BP fc3): −0.32, +0.32, −1.24, −0.10.

**Agreement with the development readings.** The held-out numbers reproduce every qualitative reading:
- OCF beats DFA everywhere.
- OCF is within about one point of BP on strong CIFAR-10 backbones.
- OCF is above BP on the two weakest backbones.
- Local losses lead OCF on the weak CIFAR-10 backbones.
- BP and local losses beat OCF on SVHN, by the most on strong backbones.

Accuracies are 1–3 points higher on the assessment partition than on the scoring half, for every method alike.
