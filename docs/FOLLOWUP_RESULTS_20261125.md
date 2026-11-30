# Follow-up results: G (wider grids), D (2,000 per class), T2 (second target seed)

Protocol: `docs/FOLLOWUP_PROTOCOL_20261124.md` (sha256 2ee6567c…, unchanged; verified 25 Nov).
Runs: queue `scripts/queue_followups_20261124.sh`, 24 Nov 21:18 to 25 Nov 23:15 (+04:00); every arm finished, none failed.
All numbers are accuracy points on the **scoring half** unless marked *held-out*. Δ = OCF − X; reading at ±0.5 (|Δ| = 0.5 is a tie).

Primary results from now on (per the protocol): the G-extended seed-54 selections, the two-seed means (seeds 54 and 43), and the held-out read under `lock_20261125`.

## Deviation (audit script only)

`scripts/evaluate_corruptions.py` failed on the merged G summary: a merged backbone's `run` field reads `"run_a + run_b"`.
- **Fix:** the script now uses the first listed run for `protocol.json` and `validation.json`.
- **Why that is safe:** `summarize_e2b.merge_cells` refuses to merge runs unless they share the target, an identical `validation.json` and identical validation halves.
- E3 was re-run after the fix. No training run or selection changed.

## Headline

1. **OCF beats DFA everywhere** (C3): 8/8 CIFAR-10 and 5/5 SVHN backbones, on both seeds, on held-out data and at 2,000 per class.
   - Caveat, now stronger: DFA is selected at the new lowest rate (1e-6) on 13 of 13 backbones at seed 54 and 12 of 13 at seed 43 and stays at or below the linear probe. DFA is effectively not moving, so this win is over a comparator that does not train in this setting.
2. **OCF vs full BP is mixed and does not scale.**
   - CIFAR-10, two seeds:
     - wins on bp_tiny (+1.48) and ebd (+0.92);
     - loses on bp_s1 (−1.94);
     - bp_leaky is −0.84 (a loss), but its seeds disagree in sign;
     - strong ReLU pooled: +0.46 [+0.23, +0.69], a tie by the ±0.5 rule.
   - At 2,000 per class OCF loses to BP on both backbones tested (tiny −1.82, strong −2.02). **OCF vs BP does not hold at scale.**
   - SVHN: OCF loses to BP on every backbone, by 2.2–10.3 points, on both seeds.
3. **The strong-backbone parity with BP is a last-layer effect, and BP's own last-layer update is better.**
   - On strong CIFAR-10, OCF's selection is fc3-only (`ocf_fc3_0.001`) on 4/4 backbones at seed 54.
   - BP fc3-only (`bp_fc3_0.001`) beats OCF fc3-only on 3/4 backbones (two-seed: −0.49 tie, −0.83, −1.27, −1.48), pooled strong ReLU −0.86 [−1.83, +0.11].
   - BP fc3-only also beats full BP by 0.3–1.8 points on every strong backbone and seed (8/8). So "OCF ≥ BP (reference)" on strong backbones only means OCF beats an all-layer BP that is weaker than BP restricted to fc3.
4. **Local losses beat OCF on every weak CIFAR-10 backbone and every SVHN backbone.** On strong CIFAR-10 OCF is ahead (pooled +0.76 [+0.24, +1.29]), again through the fc3-only OCF arm against all-layer local losses.

## G: wider grids (seed 54)

The new arms change the selection on these backbones (every other selection is unchanged):

| Change | Where |
| --- | --- |
| DFA 3e-6 → 1e-6 (new bottom edge) | all CIFAR-10 and SVHN backbones |
| OCF and OCF fc3-only 3e-4 or 1e-4 → 1e-3 (new top edge) | bp_strong_s1, s2, s3 (CIFAR-10); bp_strong_leaky01_s1 (SVHN) |
| BP fc3-only 3e-4 → 1e-3 (new top edge) | all 4 strong CIFAR-10 backbones |
| OCF fc3-only 1e-4 → 3e-5 (new bottom edge) | bp_leaky01_s1 (CIFAR-10) |
| OCF fc3-only 3e-4 → 1e-3 | bp_strong_s1 (SVHN) |
| Local losses 3e-4 → 1e-3 (new top edge) | bp_s1, bp_strong_s1, bp_strong_leaky01_s1 (SVHN) |

**Readings that changed** (scoring half, seed 54):

| Backbone | Comparison | Original grid | Extended grid |
| --- | --- | --- | --- |
| bp_strong_s2 | OCF − BP (reference) | +0.78 win | +0.42 tie |
| bp_strong_s2 | OCF fc3 − BP fc3 | −0.10 tie | −0.94 loss |
| bp_strong_s3 | OCF − Local losses | −0.16 tie | +0.66 win |
| bp_strong_s3 | OCF − BP (reference) | −0.26 tie | +0.56 win |
| bp_strong_leaky01_s1 | OCF fc3 − BP fc3 | −0.26 tie | −0.96 loss |

No SVHN reading changed.

**Edges that remain** are reported, not extended, as the protocol declares:
- DFA at 1e-6, at the bottom;
- OCF fc3-only and BP fc3-only at 1e-3 on strong CIFAR-10, at the top;
- local losses at 1e-3 on three SVHN backbones, at the top.

The control comparison (OCF fc3 vs BP fc3) therefore compares two methods that are both at the top edge of their grids.

Seed-54 extended-grid summaries are in `runs/g_e2b_summary_20261124/` (CIFAR-10, merged with the original runs and the control) and `runs/g_s_summary_20261124/` (SVHN).

## T2: two target seeds (primary readings)

Source: `runs/t2_pooled_cifar10_20261124/pooled.md` and `runs/t2_pooled_svhn_20261124/pooled.md`.

### CIFAR-10, two-seed mean Δ (reading; seeds agree in sign unless marked)

| Backbone | vs DFA | vs Local losses | vs BP (reference) | vs Linear probe | OCF fc3 − BP fc3 |
| --- | ---: | ---: | ---: | ---: | ---: |
| bp_s1 | +8.42 win | −5.61 loss | −1.94 loss | +8.06 win | |
| bp_tiny_s1 | +8.38 win | −2.71 loss | +1.48 win | +8.16 win | |
| ebd_s1 | +9.07 win | −2.71 loss | +0.92 win | +7.37 win | |
| bp_leaky01_s1 | +4.27 win | −1.42 loss | −0.84 loss (signs differ) | +3.94 win | |
| bp_strong_s1 | +5.92 win | +0.73 win | +0.56 win | +3.49 win | −0.49 tie |
| bp_strong_s2 | +5.42 win | +0.99 win | +0.38 tie | +2.93 win | −0.83 loss |
| bp_strong_s3 | +5.59 win | +0.57 win | +0.43 tie | +2.70 win | −1.27 loss |
| bp_strong_leaky01_s1 | +4.54 win | −0.09 tie (signs differ) | −0.37 tie | +1.52 win | −1.48 loss |

Strong ReLU pooled (mean of two-seed means, t95, df = 2):

| Comparison | Mean | t95 |
| --- | ---: | --- |
| OCF − DFA | +5.64 | [+5.01, +6.27] |
| OCF − Local losses | +0.76 | [+0.24, +1.29] |
| OCF − BP (reference) | +0.46 | [+0.23, +0.69] |
| OCF − Linear probe | +3.04 | [+2.03, +4.05] |
| OCF fc3 − BP fc3 | −0.86 | [−1.83, +0.11] |

Rule outcomes:
- **C3:** SUPPORTED (8/8 wins).
- **Local losses beat OCF on strong backbones:** no (0/4).
- **C8 (OCF vs BP):** 3 wins (tiny, ebd, strong_s1), 3 ties, 2 losses.

### SVHN, two-seed mean Δ

| Backbone | vs DFA | vs Local losses | vs BP (reference) | vs Linear probe |
| --- | ---: | ---: | ---: | ---: |
| bp_s1 | +33.97 win | −2.87 loss | −2.19 loss | +34.13 win |
| bp_strong_s1 | +8.18 win | −9.40 loss | −10.27 loss | +6.63 win |
| bp_tiny_s1 | +43.85 win | −3.11 loss | −2.87 loss | +41.67 win |
| bp_leaky01_s1 | +17.55 win | −2.77 loss | −4.31 loss | +14.05 win |
| bp_strong_leaky01_s1 | +9.06 win | −6.83 loss | −7.16 loss | +7.40 win |

The seeds agree in sign on every SVHN comparison.
- **C3:** SUPPORTED (5/5).
- **C8:** loss on 5/5.
- **Local losses beat OCF on the strong backbones:** yes (2/2).

## D: 2,000 images per class (seed 54, extended grid; indicative, one seed)

Source: `runs/d2000_summary_20261124/`.

| Backbone | Comparison | 500/class | 2,000/class | Holds at scale? |
| --- | --- | --- | --- | --- |
| bp_tiny_s1 | OCF − DFA | +7.76 win | +20.32 win | holds |
| bp_tiny_s1 | OCF − Local losses | −4.00 loss | −4.42 loss | holds |
| bp_tiny_s1 | OCF − BP (reference) | +0.64 win | −1.82 loss | **changes** |
| bp_tiny_s1 | OCF − Linear probe | +7.36 win | +15.50 win | holds |
| bp_strong_s1 | OCF − DFA | +5.80 win | +7.82 win | holds |
| bp_strong_s1 | OCF − Local losses | +0.26 tie | −0.28 tie | holds |
| bp_strong_s1 | OCF − BP (reference) | +0.02 tie | −2.02 loss | **changes** |
| bp_strong_s1 | OCF − Linear probe | +3.48 win | +4.56 win | holds |

At 2,000 per class, DFA is again at its bottom edge and below the linear probe on both backbones (tiny: 42.00 vs 46.82; strong: 70.12 vs 73.38). OCF on the strong backbone again selects fc3 only.

## Held-out assessment (lock_20261125)

- **Lock:** `configs/lock/lock_20261125.json` (sha256 dcf7a5c8…). It covers 204 checkpoints:
  - the G-extended seed-54 selections, CIFAR-10 (including the BP fc3 control) and SVHN;
  - D;
  - T2 (CIFAR-10 and SVHN).
- **Reads:** each target's assessment partition was read once (CIFAR-10 5,000 images, SVHN 7,326), logged in `runs/assessment_access_log.jsonl` at 2026-11-25 19:16 and 19:18 UTC.
- **Results:** `runs/assessment_20261125/assessment_results.{json,md}`, with the Δ tables in `runs/assessment_20261125/held_out_deltas.md`.
- **Do not read the assessment partition again under this lock.**

### Held-out two-seed mean Δ, CIFAR-10

| Backbone | vs DFA | vs Local losses | vs BP (reference) | vs Linear probe | OCF fc3 − BP fc3 |
| --- | ---: | ---: | ---: | ---: | ---: |
| bp_s1 | +9.07 win | −3.63 loss | −0.88 loss | +8.90 win | |
| bp_tiny_s1 | +8.32 win | −0.97 loss | +1.56 win | +8.24 win | |
| ebd_s1 | +9.45 win | −3.46 loss | +1.16 win | +7.51 win | |
| bp_leaky01_s1 | +5.08 win | +0.09 tie* | −0.44 tie* | +4.74 win | |
| bp_strong_s1 | +5.70 win | +0.67 win | +0.49 tie | +2.92 win | +0.24 tie* |
| bp_strong_s2 | +4.85 win | +1.25 win | +0.24 tie | +2.91 win | +0.08 tie* |
| bp_strong_s3 | +5.35 win | +0.28 tie | +0.14 tie* | +1.97 win | −0.71 loss |
| bp_strong_leaky01_s1 | +4.03 win | −0.40 tie* | −1.19 loss | +1.22 win | −1.13 loss |

\* The two seeds disagree in sign.

### Held-out two-seed mean Δ, SVHN

| Backbone | vs DFA | vs Local losses | vs BP (reference) | vs Linear probe |
| --- | ---: | ---: | ---: | ---: |
| bp_s1 | +32.05 win | −2.20 loss | −2.72 loss | +31.54 win |
| bp_strong_s1 | +8.26 win | −9.51 loss | −9.72 loss | +6.69 win |
| bp_tiny_s1 | +43.59 win | −2.33 loss | −2.95 loss | +41.17 win |
| bp_leaky01_s1 | +18.08 win | −3.35 loss | −4.48 loss | +13.50 win |
| bp_strong_leaky01_s1 | +8.51 win | −6.05 loss | −7.21 loss | +6.66 win |

### Held-out, 2,000 per class (one seed)

| Backbone | vs DFA | vs Local losses | vs BP (reference) | vs Linear probe |
| --- | ---: | ---: | ---: | ---: |
| bp_tiny_s1 | +20.52 | −1.80 | −0.12 | +15.10 |
| bp_strong_s1 | +6.30 | −1.72 | −1.86 | +3.84 |

**Held-out vs scoring-half two-seed readings.**
- **Unchanged:** every SVHN reading, and every comparison against DFA and the linear probe.
- **Changed, all within about ±1.2 points:**

| Backbone | Comparison | Scoring half | Held-out |
| --- | --- | --- | --- |
| bp_leaky01_s1 | vs Local losses | −1.42 loss | +0.09 tie |
| bp_leaky01_s1 | vs BP (reference) | −0.84 loss | −0.44 tie |
| bp_strong_s1 | vs BP (reference) | +0.56 win | +0.49 tie |
| bp_strong_s3 | vs Local losses | +0.57 win | +0.28 tie |
| bp_strong_leaky01_s1 | vs BP (reference) | −0.37 tie | −1.19 loss |
| bp_strong_s2 | OCF fc3 − BP fc3 | −0.83 loss | +0.08 tie |

- **2,000 per class:** bp_tiny vs BP is −0.12 held-out (a tie) against −1.82 on the scoring half (a loss).
- **Reading:** comparisons within about 1 point of zero are not stable across evaluation sets. Every comparison larger than about 1.5 points keeps its reading.

## E3 rerun on the G-extended selections

Source: `runs/e3_g_corruptions_20261124/`. Reading: BP drop − OCF drop under corruption, in points; ±0.5.

| Backbone | BP drop − OCF drop | Reading |
| --- | ---: | --- |
| bp_s1 | +0.21 | no difference |
| bp_tiny_s1 | +0.02 | no difference |
| ebd_s1 | +0.18 | no difference |
| bp_leaky01_s1 | −0.97 | OCF less robust |
| bp_strong_s1 | −0.40 | no difference |
| bp_strong_s2 | −1.95 | OCF less robust |
| bp_strong_s3 | −0.12 | no difference |
| bp_strong_leaky01_s1 | +0.99 | OCF more robust |

**C7: NOT SUPPORTED** (OCF more robust on 1/8), the same outcome as on the original grid.

## What this means for the paper

- **Supported claim:** OCF is a backprop-free fine-tuning rule that clearly beats DFA and the linear probe on every backbone, seed, dataset and data size we tested.
  - The DFA result has to be stated together with the fact that DFA barely trains here.
- **Not supported as a general claim:** "OCF matches backprop."
  - It matches or beats all-layer BP only at 500 images per class on CIFAR-10, either on weak backbones (all-layer OCF) or through fc3-only training on strong backbones, where BP's own fc3-only update is better.
  - It falls behind BP at 2,000 per class and on SVHN.
- **Not supported:** "OCF beats local losses" outside strong CIFAR-10 backbones.
