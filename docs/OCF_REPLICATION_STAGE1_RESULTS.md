**OCF replication, stage 1 — 12 September 2026**

The declared primary contrast is supported. Output-covariance feedback (OCF) at learning rate `1e-5` improved final CIFAR-10 development accuracy over continued head-only training by **+1.46 ± 0.72 points, positive in 9 of 9 BP-backbone cells**. Native EBD failed in every cell, as predicted. The declared alignment criterion was **not** met: averaged over cells, OCF's cosine with the task gradient was positive in conv1, conv2 and fc3 but zero in conv3. BP fine-tuning at its best rate stayed 1.32 points ahead of OCF. This shows local hidden-layer adaptation improving on head-only in a 100-images-per-class screen; it does not show parity with backpropagation or a locked confirmation.

**What ran**

The [protocol](OCF_REPLICATION_PROTOCOL.md) and [configuration](../configs/transfer/ocf_replication_stage1.json) were fixed before execution. Three BP backbones trained for 25,000 updates on the protected CIFAR-100 training partition reached **35.40%, 34.92% and 34.84%** on the complete CIFAR-100 development partition; each run audit passed with exact saved-state replay. Nine BP-backbone cells (three backbones × three target seeds) and three random-backbone cells ran 147 arms without failure. Every arm started from its cell's post-warmup anchor and was scored on all 5,000 CIFAR-10 development examples.

The [screen audit](../runs/ocf_replication_stage1/audit.json) verified 33 archived code files, four backbone checkpoints, train-only stratified subsets and all 147 final metrics recomputed from saved scores. Assessment and official-test data were not loaded.

**BP backbones: final development accuracy after 10 adaptation epochs**

Means ± standard deviations over nine cells; paired differences are within cell. The post-warmup anchor averaged 40.00%.

| Arm | Final accuracy (%) | Δ vs head-only (points) | Cells above head-only | Final MSE | Conv2 zero fraction |
| --- | ---: | ---: | ---: | ---: | ---: |
| `head_only` | 39.96 ± 0.61 | – | – | 0.092 | 0.476 |
| `bp_lr1e-5` | 40.62 ± 0.59 | +0.66 ± 0.48 | 9/9 | 0.104 | 0.459 |
| `bp_lr3e-5` | 40.21 ± 0.61 | +0.25 ± 0.61 | 6/9 | 0.112 | 0.450 |
| `bp_lr1e-4` | 42.74 ± 0.77 | +2.78 ± 0.86 | 9/9 | 0.093 | 0.485 |
| **`ocf_lr1e-5`** | **41.42 ± 0.57** | **+1.46 ± 0.72** | **9/9** | 0.097 | 0.459 |
| `ocf_lr3e-5` | 41.07 ± 1.03 | +1.11 ± 1.16 | 8/9 | 0.103 | 0.467 |
| `ocf_lr1e-4` | 39.95 ± 2.05 | −0.00 ± 2.29 | 4/9 | 0.099 | 0.498 |
| `dfa_lr1e-5` | 22.00 ± 5.80 | −17.96 ± 5.71 | 0/9 | 1.567 | 0.477 |
| `dfa_lr3e-5` | 15.56 ± 2.84 | −24.40 ± 3.06 | 0/9 | 11.08 | 0.359 |
| `dfa_lr1e-4` | 11.15 ± 1.18 | −28.81 ± 1.28 | 0/9 | 69.56 | 0.406 |
| `ebd_native_lr1e-5` | 20.97 ± 3.14 | −18.98 ± 3.35 | 0/9 | 0.677 | 0.740 |
| `ebd_native_lr3e-5` | 23.47 ± 4.49 | −16.49 ± 4.29 | 0/9 | 0.136 | 0.829 |
| `ebd_native_lr1e-4` | 18.67 ± 3.35 | −21.29 ± 3.30 | 0/9 | 0.283 | 0.826 |
| `restore_lr1e-5` (hybrid) | 36.55 ± 0.72 | −3.41 ± 0.39 | 0/9 | 0.090 | 0.517 |

**Declared analysis**

1. **Primary — supported.** `ocf_lr1e-5` minus `head_only` averaged +1.46 points (threshold +1.0) and was positive in all nine cells (threshold 7). Backbone-seed means were +1.95, +0.99 and +1.45. Target seeds are nested within backbone seeds, so the nine cells are not independent; across the three backbone means the mean/standard-error ratio is 5.3 with two degrees of freedom, a descriptive summary rather than a confirmatory test.
2. **EBD failure — replicated.** Every native-EBD arm averaged 18.7–23.5%, below head-only in all cells, with conv2 zero fractions of 0.74–0.83 against 0.48 for head-only.
3. **Mechanism — not met.** The criterion required OCF's mean cosine to be positive in all four hidden blocks; conv3 averaged −0.005. The EBD label term was negative in three blocks as required.

| Signal (mean cosine with task gradient, 9 cells) | conv1 | conv2 | conv3 | fc3 |
| --- | ---: | ---: | ---: | ---: |
| OCF | +0.265 | +0.172 | −0.005 | +0.347 |
| EBD label term −Cov(y, h) | −0.298 | −0.171 | +0.055 | −0.374 |
| EBD centered | −0.315 | −0.086 | +0.189 | −0.309 |
| EBD uncentered | −0.331 | −0.246 | +0.345 | −0.228 |
| EBD exact own surrogate | +0.080 | +0.067 | +0.173 | +0.088 |
| EBD native random history | −0.011 | +0.013 | −0.068 | −0.003 |
| DFA | +0.005 | +0.016 | −0.031 | +0.006 |

Per cell, OCF's conv3 cosine ranged from −0.166 to +0.279 and was negative in four cells; in those cells the label term was positive (+0.16 to +0.17). The identity "centered EBD signal = OCF signal + label term" held to a maximum relative error of 2.1e-14. The alignment account is consistent in conv1, conv2 and fc3; conv3 needs a separate explanation, and this screen does not attribute the accuracy gain to individual layers.

**Secondary observations**

- **OCF against BP.** At matched learning rates OCF exceeded BP by +0.80 points at `1e-5` (9/9 cells) and +0.86 at `3e-5` (8/9), and trailed it by 2.79 at `1e-4` (1/9). The best development result for each rule was BP at `1e-4` (42.74%) and OCF at `1e-5` (41.42%); BP led by 1.32 points in every cell. Choosing the best rate on the evaluation partition is optimistic for both rules. Matching nominal Adam learning rates does not equate update magnitudes across rules.
- **OCF was still improving.** `ocf_lr1e-5` rose between epochs 5 and 10 in 7/9 cells (+0.47 points on average); longer horizons are untested. At `1e-4` OCF was unstable (cell standard deviation 2.05) and moved conv2 by 21% of its weight norm, against 8% for BP at the same rate.
- **Random feedback and native EBD damaged pretrained features.** DFA's outputs grew until MSE reached 1.6–70 depending on rate. Native EBD suppressed conv2 activity.
- **Exact restoration** kept activity intact but ended 3.41 points below head-only in every cell, although its exact surrogate gradient was weakly aligned with the task gradient in all blocks.
- **Random backbone (three cells).** Pretraining was worth +5.83 points for head-only accuracy (seed 311). Without pretrained features, OCF improved on head-only by +0.77, +2.28 and +3.53 points at the three rates, and BP by +2.88, +3.27 and +3.05; OCF at `1e-4` minus BP at `3e-5` was +0.26, within noise.
- **Cost (training loops only, 620 updates).** Head-only 8.3 s, BP 15.6 s, OCF 23.2 s, DFA 22.9 s, native EBD 51.0 s, hybrid restoration 85.7 s. Peak allocations of 744–907 MiB include periodic development evaluation and are not optimized memory measurements.

| Random backbone arm | Final accuracy (%) | Δ vs head-only (points) | Cells above |
| --- | ---: | ---: | ---: |
| `head_only` | 34.03 ± 0.63 | – | – |
| `bp_lr1e-5` / `3e-5` / `1e-4` | 36.91 / 37.31 / 37.08 | +2.88 / +3.27 / +3.05 | 3/3 each |
| `ocf_lr1e-5` / `3e-5` / `1e-4` | 34.80 / 36.31 / 37.57 | +0.77 / +2.28 / +3.53 | 3/3 each |

**Limits**

Three backbone seeds with nested target seeds; 100 target images per class; one architecture, loss and transfer pair; modest 10-epoch backbones; a development partition used in earlier work and for rate comparison here; no locked holdout evaluation. OCF broadcasts the output as well as the error. Direct Kolen–Pollack and weight-derived feedback comparators were not run. The conv3 alignment failure is unexplained.

**Stage 2 candidates (to be declared before execution)**

Longer adaptation at `1e-5`/`3e-5`; a displacement bound or weight anchoring for larger OCF steps; per-layer attribution, including conv3-frozen and conv3-BP variants; 500 images per class at the stage-1 rates; EBD-pretrained backbones for the cross-rule interaction; direct Kolen–Pollack and weight-derived feedback comparators; a whitened variant for dense layers.

**Artifacts and commands**

- [Manifest](../runs/ocf_replication_stage1/manifest.json), [summary](../runs/ocf_replication_stage1/summary.json), [audit](../runs/ocf_replication_stage1/audit.json), per-cell records under `runs/ocf_replication_stage1/cells/`
- Backbones: `runs/bp_backbone_cifar100_s{1,2,3}`

```powershell
.\.venv\Scripts\python.exe scripts/report_transfer_screen.py runs/ocf_replication_stage1
.\.venv\Scripts\python.exe scripts/audit_transfer_screen.py runs/ocf_replication_stage1
```
