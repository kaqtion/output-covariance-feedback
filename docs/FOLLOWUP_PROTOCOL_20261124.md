# Follow-ups for submission: grid extension (G), data scale (D) and a second target seed (T2) (protocol, 24 November 2026)

Written and hashed before any of these runs. Everything not stated here is unchanged from:
- [E2B_PROTOCOL_20261123.md](E2B_PROTOCOL_20261123.md);
- its precision amendment;
- [BP_FC3_CONTROL_PROTOCOL_20261124.md](BP_FC3_CONTROL_PROTOCOL_20261124.md).

That includes arms, optimizer, epochs, float32_stats64, the validation split, stopping-half selection, ties, and the win/tie/loss margin of ±0.5.

## G: grid extension (target seed 54)

**Why.** Several selections in E2b, S and the control sit at a grid edge. Following the earlier rule, these were reported, not extended. For the paper, every method's grid is extended **by one half-decade step at each end where that method was selected at an edge on any backbone**. The same rule applies to OCF and to its comparators.

**Arms added to every E2b and S backbone (7):**

| Arm | Edge it extends |
| --- | --- |
| `bp_conv_3e-05` | BP at 1e-4 (bottom), strong CIFAR-10 |
| `bp_conv_0.003` | BP at 1e-3 (top), SVHN |
| `ocf_all_3e-06` | OCF all-layer at 1e-5 (bottom), bp_strong_s3 |
| `ocf_fc3_3e-05` | OCF fc3-only at 1e-4 (bottom of its grid) |
| `ocf_fc3_0.001` | OCF fc3-only at 3e-4 (top) |
| `dfa_all_1e-06` | DFA at 3e-6 (bottom) |
| `local_all_0.001` | Local losses at 3e-4 (top) |

On the four strong CIFAR-10 backbones, one more arm is added: `bp_fc3_0.001`, extending BP fc3-only at 3e-4 (top).

**Selection.** The E2b rule applies to the union of the original arms and the added arms of each cell. A cell is a backbone at 500 images per class and target seed 54. The summary merges them only if both runs used the identical validation split and reproduce the identical anchor. A selection on a new edge is reported as an edge; there is no further extension.

**Status of the readings.**
- The extended-grid selection becomes the **primary** result for the paper. The original-grid readings stay in the record, as already reported, and every reading that changes is listed explicitly.
- The C3, local-loss, C8 and control readings are recomputed with the same rules.
- E3 is re-run on any changed CIFAR-10 selection.

## D: data scale (2,000 images per class)

**Why.** Report 1 promised this. The question is whether the CIFAR-10 readings hold with four times more target data.

**Setup.** Two backbones: `bp_tiny_s1` (weak) and `bp_strong_s1` (strong).
- CIFAR-10, 2,000 images per class, target seed 54.
- All 25 arms: the 18 original arms plus the 7 G arms.
- Epochs, rates and everything else are unchanged.

**Readings.** These are the same per-backbone rules as E2b, at 2,000 per class: OCF vs DFA, vs local losses and vs BP (win / tie / loss).
- **"Holds at scale"** for a comparison means that its reading at 2,000 per class equals its reading at 500 per class, using the G-extended selection.
- Otherwise, the change is reported.

There is one target seed, so this is indicative.

## T2: second target seed (43)

**Why.** Most differences are 0.3–1 point, and each cell so far has one target seed.

**Setup.** This is every E2b and S cell (13 backbone–target pairs) with target seed 43, using all 25 arms. The four strong CIFAR-10 backbones also get `bp_fc3_1e-4`, `bp_fc3_3e-4` and `bp_fc3_0.001`. Everything else is identical to seed 54.

**Readings.** These are computed by `scripts/pool_target_seeds.py` from the seed-54 summary (G-extended) and the seed-43 summary.
- **Per backbone:** Δ = OCF − X, averaged over the two target seeds. Win, tie or loss uses ±0.5 on the mean. The table also notes whether the two seeds agree in sign.
- **Strong ReLU pooled:** for each source seed (s1–s3), take the two-seed mean. Report the mean of the three with a 95% t interval (df = 2).
- **C3, local-loss and C8 readings:** the E2b rules applied to the two-seed means.
- **Control:** OCF fc3-only − BP fc3-only, using the same treatment.

These two-seed readings **replace** the single-seed readings as the paper's primary readings. The single-seed readings remain in the record.

## Held-out assessment

The held-out data is not read until every run here is finished and summarized.
- Then a new lock covers every new selected checkpoint (G, D and T2), and `evaluate_assessment.py` reads each target's assessment partition once under that lock.
- The first lock's results (24 November) stay as reported.
- No selection uses the assessment partition, and no recipe changes after this protocol.

## Order and budget

The runs go in the order G → D → T2, one after another on the GPU. The estimate is about 4 h, 8 h and 13 h. If a stage fails, the stages after it still run, and the failure is reported.
