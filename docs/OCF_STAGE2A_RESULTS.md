**OCF stage 2A — selection and attribution, 12 September 2026**

Stage 2A ran as fixed in the [stage-2 protocol](OCF_STAGE2_PROTOCOL.md): 18 arms on nine BP-backbone cells and 7 arms on three random-backbone cells, each for 30 epochs, 183 arm runs in 6.6 hours. The [audit](../runs/ocf_stage2a/audit.json) verified all records, code, backbone checkpoints and recomputed final metrics; no arm failed.

The declared selection rule chose **OCF at `1e-4`, epoch 20 (43.10%)**, **BP at `1e-4`, epoch 30 (43.79%)** and **head-only at epoch 10 (39.80%)**. The selected OCF recipe trails the selected BP recipe by 0.69 ± 0.97 points and is ahead in 2/9 cells. That is below the declared −0.5-point threshold, so stage 2B carries no noninferiority endpoint. Selected OCF exceeds selected head-only by +3.30 ± 0.98 points in 9/9 cells; this is optimistic because selection and evaluation used the same cells. All results use 100 CIFAR-10 images per class and the development partition.

**BP backbones: mean development accuracy (cell standard deviation)**

| Arm | Epoch 10 | Epoch 20 | Epoch 30 |
| --- | ---: | ---: | ---: |
| `head_only` | 39.80 (0.76) | 39.67 (0.76) | 39.51 (0.74) |
| `bp_lr1e-5` / `3e-5` | 40.26 / 39.75 | 39.76 / 39.55 | 39.42 / 39.94 |
| **`bp_lr1e-4`** | 42.22 (0.64) | 42.96 (0.60) | **43.79 (0.67)** |
| `ocf_lr1e-5` | 40.92 (0.78) | 41.13 (0.69) | 39.84 (1.72) |
| `ocf_lr3e-5` | 40.19 (1.28) | 39.84 (1.67) | 40.54 (1.57) |
| **`ocf_lr1e-4`** | 39.07 (2.10) | **43.10 (0.96)** | 42.79 (2.68) |
| `ocf_lr1e-4_ball0.10` / `0.25` | 36.90 / 39.61 | 36.86 / 39.14 | 36.93 / 38.53 |
| `ocf_lr1e-5_conv3_frozen` | 41.06 (0.79) | 41.14 (0.58) | 40.18 (1.51) |
| `ocf_lr1e-5_fc3_only` | 41.00 (0.89) | 41.35 (0.80) | 41.11 (0.65) |
| `hybrid_ocf_lr1e-5_conv3_bp` | 40.88 (0.83) | 41.04 (0.73) | 40.32 (0.97) |
| `jacfb_lr1e-5` / `1e-4` (E[J]) | 40.73 / 41.86 | 41.06 / 42.08 | 41.22 / 40.90 |
| `jacpre_lr1e-5` / `1e-4` (E[J]Σ) | 41.21 / 24.15 | 41.29 / 22.83 | 39.90 / 23.12 |
| `dkp_lr1e-5` / `1e-4` | 13.09 / 10.60 | 15.43 / 9.87 | 13.98 / 10.37 |

**Declared decisions (paired over nine BP cells)**

| Decision | Contrast | Mean ± sd (points) | Cells positive | Outcome |
| --- | --- | ---: | ---: | --- |
| Gap | selected OCF − selected BP | −0.69 ± 0.97 | 2/9 | Below −0.5: no noninferiority endpoint |
| Attribution | conv3 frozen − OCF (`1e-5`, epoch 30) | +0.34 ± 0.99 | 4/9 | Does not matter |
| Attribution | hybrid conv3-BP − OCF (`1e-5`, epoch 30) | +0.48 ± 1.14 | 5/9 | Does not matter |
| Attribution | fc3-only − head-only (`1e-5`, epoch 30) | +1.60 ± 0.74 | 9/9 | Matters |
| Estimation | E[J]Σ − OCF at `1e-5` (epochs 10/20/30) | +0.29 / +0.16 / +0.06 | 6/5/6 of 9 | Small |
| Estimation | E[J]Σ − OCF at `1e-4` (epochs 10/20/30) | −14.9 / −20.3 / −19.7 | 1/0/1 of 9 | Oracle collapses; OCF does not |
| Preconditioning | E[J] − E[J]Σ at `1e-5` (epochs 10/20/30) | −0.48 / −0.23 / +1.33 | 2/3/7 of 9 | Small |
| Preconditioning | E[J] − E[J]Σ at `1e-4` (epochs 10/20/30) | +17.7 / +19.3 / +17.8 | 8/9/9 of 9 | Large |
| Learned feedback | DKP-style − OCF, both rates, all epochs | −25.7 to −33.2 | 0/9 | DKP-style port fails |

**Findings**

1. **Horizon and stability.** At `1e-4`, OCF dipped to 39.1% at epoch 10, peaked at 43.1% at epoch 20 and varied more across cells than BP, which improved steadily to 43.8% at epoch 30. At `1e-5`, all-layer OCF declined after epoch 20.
2. **Displacement balls hurt.** Both radii ended below unconstrained OCF and below head-only, so bounding displacement does not address OCF's instability.
3. **Attribution.** Freezing conv3, or training it by backpropagation, changed OCF by less than the declared practical threshold and with inconsistent sign. Conv3 is not identified as a bottleneck. OCF restricted to fc3 improved on head-only in every cell. At epoch 30 it was the most stable low-rate variant (41.11%, sd 0.65), while all-layer OCF at the same rate fell to 39.84%.
4. **Estimation and preconditioning.**
   - At `1e-5`, OCF performed within 0.3 point of its exact preconditioned oracle, and removing the preconditioning changed little.
   - At `1e-4`, the fixed preconditioned oracle collapsed to 23–24% with cell standard deviations above 10 points. The fixed mean-Jacobian oracle stayed near 42%, and tracked OCF reached 43.1% at epoch 20.
   - Preconditioning with fixed statistics is therefore destructive at large steps. OCF's tracked estimate avoided that failure in these runs, but this screen does not isolate why.
5. **DKP-style port.** It collapsed at both rates. Conv2 activity inflated (zero fraction 0.26 at `1e-5`, against 0.48 for head-only), and convolutional alignment fell to −0.7 to −0.9. The port tracks the uncentered negative error/activity moment; this is evidence about our port, not about published direct Kolen–Pollack.
6. **Trajectory alignment.** OCF's convolutional alignment decayed from +0.20–0.26 at the anchor to about zero by epoch 10 at both rates, and was negative by epoch 30 at `1e-5`. fc3 stayed positive (+0.20 to +0.35). Fixed mean-Jacobian feedback became more aligned during training (convolutions rose from about +0.2 to +0.4–0.6), consistent with forward weights aligning to fixed feedback.
7. **Random backbone (three cells, one seed block).** OCF at `1e-4` kept improving to 40.43% at epoch 30. The best BP result was 36.83% (`1e-5`, epoch 30) and head-only reached 33.27%.

**Trajectory alignment (mean cosine with task gradient at epochs 0 → 10 → 30)**

| Arm | conv1 | conv2 | conv3 | fc3 |
| --- | --- | --- | --- | --- |
| `ocf_lr1e-5` | +0.26 → −0.04 → −0.18 | +0.20 → −0.02 → −0.25 | −0.22 → −0.06 → −0.17 | +0.35 → +0.32 → +0.20 |
| `ocf_lr1e-4` | +0.26 → −0.06 → +0.12 | +0.20 → +0.01 → +0.11 | −0.22 → −0.04 → +0.23 | +0.35 → +0.32 → +0.27 |
| `jacfb_lr1e-4` | +0.21 → +0.58 → +0.47 | +0.19 → +0.49 → +0.41 | −0.08 → +0.45 → +0.42 | +1.00 → +1.00 → +1.00 |
| `jacpre_lr1e-4` | +0.22 → +0.05 → +0.13 | +0.16 → +0.16 → +0.12 | −0.24 → +0.13 → −0.09 | +0.35 → +0.22 → +0.25 |
| `dkp_lr1e-5` | −0.00 → −0.74 → −0.89 | −0.03 → −0.66 → −0.91 | −0.03 → −0.69 → −0.70 | +0.00 → −0.05 → −0.13 |

**Locked stage-2B configuration**

[`configs/transfer/ocf_stage2b.json`](../configs/transfer/ocf_stage2b.json) was generated mechanically by `scripts/select_stage2_recipes.py`.

- **Backbones:** three BP backbones, three EBD backbones (gate decision *include*) and the seed-311 random initialization.
- **Cells:** 500 images per class, target seeds 7–9.
- **Arms:** head-only (epoch 10), BP `1e-4` (30), OCF `1e-4` (20), DKP-style `1e-5` (20), E[J] `1e-4` (20), E[J]Σ `1e-5` (10), native EBD `3e-5` (10), DFA `1e-5` (10).

The primary endpoint is locked OCF minus locked head-only on BP backbones.

**Risks for stage 2B**

- **High-variance OCF recipe.** The locked recipe peaked between a dip and a decline at 100 images per class.
- **Epoch locking.** Locked epochs mean five times more updates at 500 images per class, a regime stage 2A did not observe.
- **Weak convolutional updates.** The decay of OCF's convolutional alignment and the stability of fc3-only OCF suggest that much of the low-rate benefit comes from fc3.
- **DKP comparator.** The DKP-style port is not a meaningful comparator in its current form.
