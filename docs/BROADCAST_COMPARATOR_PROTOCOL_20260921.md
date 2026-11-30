**Broadcast-rule comparator — protocol and readings, declared 21 September 2026**

Written before launch. This is the first experiment aimed at a method paper rather than at the compatibility question, and it is the table any local-learning venue will require: how output-covariance feedback compares with the other broadcast rules, not only with backpropagation.

**What the paper would claim, and what this tests**

The practical claim is *for locally-pretrained networks, OCF is the better fine-tuner* — supported so far by +1.14 on nine fresh EBD cells, 9/9, surviving rate tuning and an L2-SP anchor penalty. The causal claim that **local pretraining is what makes OCF win is not supported**: at matched source quality the backprop-pretrained `bp_tiny` (16.4%, Δ = +4.58) showed a larger advantage than `ebd_s1` (16.0%, Δ = +0.64) in [the uniform run](P3_RESULTS_20260921.md). Representation strength, not pretraining locality, is the live explanation. This protocol does not settle that; it establishes whether the practical claim survives fair tuning and whether OCF beats the other broadcast rules.

**Design**

- **Backbones:** `ebd_s1` (local pretraining, 16.0%), `bp_tiny_s1` (backprop, 16.4%, the quality-matched control), `bp_s1` (backprop, 35%, the strong case OCF is expected to lose).
- **Target seed 53**, unused by any prior work. 500 images per class, 40 epochs, the `regime-check-validation-v1` stopping/scoring split, no weight decay.
- **Every broadcast arm trains fc3 with BP at `1e-4`** and the readout with its exact gradient, so only convolutional credit differs between rules.
- **Rules and grids.** The three broadcast rules — OCF, DFA (fixed random feedback), DKP (Kolen–Pollack learned feedback) — get the **identical** grid `1e-6, 3e-6, 1e-5, 3e-5, 1e-4`. Backpropagation gets convolutional rates `1e-4, 3e-4, 1e-3, 3e-3`. Head-only at `1e-4` is the reference. 20 arms per backbone, 60 in total.
- **Why the grid moved down.** In the previous run OCF selected the bottom rate on five of six backbones, so it was under-tuned exactly where the new result appeared. The grid is extended downward by a decade and a half. This is a declared correction of a known defect, applied equally to all three broadcast rules, not a re-selection after seeing outcomes.
- **Selection.** Each rule picks its own rate and epoch on the stopping half, ties to the smaller rate. Scoring never selects. A selected grid edge is reported and not extended.

**Readings, fixed now**

1. **Best broadcast rule.** OCF is the best broadcast rule if its scoring accuracy exceeds both DFA's and DKP's on all three backbones. This is the method paper's central table and does not depend on beating backpropagation anywhere.
2. **The EBD claim under fair tuning.** It survives if Δ(ebd_s1) = OCF − BP is positive on the scoring half **and** OCF's selected rate is interior to the new grid. If OCF's advantage on EBD features disappears once OCF is tuned on a wider grid, the practical claim fails and the method paper loses its headline.
3. **Replication of the weak-backprop result.** `bp_tiny` replicates if Δ(bp_tiny_s1) > 0 on this fresh target seed with a corrected grid. The earlier +4.58 was measured on a selection cell at a grid edge and is treated as unconfirmed until this reading.
4. **Expected loss.** Δ(bp_s1) is expected to be negative. A positive value would contradict the representation-strength explanation and would need investigating before anything is written.

**What each outcome means**

- **1 holds and 2 holds:** proceed to the method paper. Next steps are three target seeds, the remaining backbones, an honest memory and wall-clock measurement against backpropagation, and implementing DFA pretraining to obtain a genuine second local pretraining rule.
- **1 holds and 2 fails:** OCF is the best broadcast rule but does not beat backpropagation anywhere reliable. That is still publishable in the local-learning literature, with a weaker claim and no fine-tuning recommendation.
- **1 fails:** OCF is not the best broadcast rule, and the method paper does not exist. Report and stop.

**Scope.** One target seed, one source seed per backbone, one architecture, one target task, no confirmation cells. Nothing here is an effect-size estimate, and the assessment partition has no evaluation path. A positive reading licenses the next experiment, not a claim.

**Cost not yet measured.** OCF tracks a feedback matrix of shape `[classes × full activity width]`, which at conv1 is 10 × 131,072 in float64. Any efficiency claim in the eventual paper must rest on a measurement, and the measurement may well be unfavourable. None is made here.
