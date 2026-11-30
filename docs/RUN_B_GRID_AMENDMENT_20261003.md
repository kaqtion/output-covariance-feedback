**Run B grid — calibration result and one declared amendment, 3 October 2026**

Written after the oracle calibration finished and **before Run B started**. No Run B arm, and nothing at target seed 54 for either oracle, existed when this was written.

**Calibration result** (`bp_tiny_s1`, seed 53, 10 epochs; stopping-half accuracy, selected epoch in parentheses; the anchor is 45.12):

| Oracle | `1e-6` | `1e-5` | `1e-4` | `1e-3` |
| --- | --- | --- | --- | --- |
| `E[J]Σ` | 45.74 (10) | 48.02 (10) | **48.06 (4)** | 45.12 (0) |
| `E[J]` | 45.94 (10) | 49.18 (10) | **52.86 (10)** | 45.12 (0) |

Both oracles' best rate is `1e-4`, interior to the calibration grid. Under the rule declared in [the paper-runs protocol](PAPER_RUNS_PROTOCOL_20261003.md) — best rate plus one half-decade either side — both Run B grids would be `{3e-5, 1e-4, 3e-4}`.

**Amendment: one extra half-decade below, for both oracles.** Run B grids become `{1e-5, 3e-5, 1e-4, 3e-4}`.

Reason: a 10-epoch calibration systematically favours faster rates. `E[J]Σ` at `1e-4` peaked at epoch 4 and declined, while `1e-5` was still rising at the horizon; at seed 43 and 40 epochs, OCF — which `E[J]Σ` approximates — selected `3e-5` on `bp_tiny_s1`, the bottom of that run's grid, and on `bp_s1` collapsed already at `1e-4`. Without a lower rate, Run B would predictably repeat the bottom-edge defect that Run A was extended specifically to fix. The amendment is applied identically to both oracles so their grids stay matched. It rests only on seed-53 calibration and seed-43 behaviour.

**Recorded for transparency, not as a reading.** At 10 epochs `E[J]` leads `E[J]Σ` on the weak backbone by 4.8 points, the opposite direction to B1's prediction there. It is not a test of B1, which concerns stopping-selected generalization at 40 epochs, and faster early optimization by the more accurate oracle is what the mechanism expects. But `E[J]` was still rising at its horizon, so this is noted now as a warning that the weak-backbone half of the crossing may fail.

Run B: two oracles × four rates × two backbones = 16 arms. All other settings, and readings B1–B3, are unchanged.
