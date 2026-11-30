**Functional EBD-source gate — 12 September 2026**

**Decision: include.** The three EBD backbones met all declared criteria in [the stage-2 protocol](OCF_STAGE2_PROTOCOL.md) and enter stage 2B, including the cross-rule interaction. Their frozen features transfer, but more weakly than BP's. That quality gap is part of the interaction's interpretation and is not a reason to exclude them.

**What ran**

- **EBD backbones.** Seeds 311/321/331 were trained in the same seed blocks as the BP backbones: same initialization and data order, 25,000 updates, constant rate `1e-4`, float64, native random histories and memory, native hidden regularizers, mean-MSE readout with covariance coefficient `2e-9`. Each run completed, and each audit passed with exact saved-state replay at steps 0 and 25,000.
- **Gate screen.** [`configs/transfer/ocf_stage2_gate.json`](../configs/transfer/ocf_stage2_gate.json) ran head-only transfer for the EBD, BP and seed-matched random backbones. It used 100 CIFAR-10 images per class, target seeds 1–3 and the complete development partition. The [audit](../runs/ocf_stage2_gate/audit.json) verified 27 cells, 9 backbone checkpoints and all recomputed final metrics.
- **Reproduction.** All 12 cells shared with stage 1 (three BP backbones and the seed-311 random initialization) reproduced their anchor hashes and final head-only accuracy exactly.

**Gate measurements**

U is final head-only development accuracy minus that of the seed-matched random initialization.

| Seed block / target seed | Random | BP | EBD | U_BP | U_EBD | EBD conv2 zero fraction (random) | EBD all-zero conv2 examples |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| s1 / t1 | 33.72 | 40.90 | 37.32 | +7.18 | +3.60 | 0.397 (0.505) | 0 |
| s1 / t2 | 33.62 | 39.54 | 36.44 | +5.92 | +2.82 | 0.397 (0.505) | 0 |
| s1 / t3 | 34.76 | 39.16 | 38.10 | +4.40 | +3.34 | 0.397 (0.505) | 0 |
| s2 / t1 | 34.44 | 39.58 | 37.52 | +5.14 | +3.08 | 0.364 (0.504) | 0 |
| s2 / t2 | 35.14 | 39.72 | 36.68 | +4.58 | +1.54 | 0.364 (0.504) | 0 |
| s2 / t3 | 36.46 | 40.96 | 39.14 | +4.50 | +2.68 | 0.364 (0.504) | 0 |
| s3 / t1 | 34.68 | 40.16 | 35.68 | +5.48 | +1.00 | 0.459 (0.556) | 0 |
| s3 / t2 | 34.92 | 39.68 | 35.02 | +4.76 | +0.10 | 0.459 (0.556) | 0 |
| s3 / t3 | 35.56 | 39.92 | 37.60 | +4.36 | +2.04 | 0.459 (0.556) | 0 |

| Criterion | Threshold | Observed | Met |
| --- | --- | --- | --- |
| Utility | mean U_EBD ≥ 1.0 point; positive in ≥ 7/9 pairs | +2.24 points; 9/9 | yes |
| Relative utility | mean U_EBD ≥ 0.25 × mean U_BP | 2.24 / 5.15 = 0.44 | yes |
| Feature health | ≤ 5 all-zero conv2 examples and conv2 zero fraction ≤ random + 0.15 in every pair | 0 examples; EBD below random in every pair | yes |

Full CIFAR-100 development accuracy, reported but not used: EBD 15.60/16.46/15.48%, BP 35.40/34.92/34.84%, random initializations 0.96–1.18%.

**Comparison with the draft gate**

The draft gate (CIFAR-100 accuracy ≥ 5% and mean EBD head-only accuracy ≥ the seed-311 random backbone + 2.0 points) would also have passed. It measures utility as +3.03 points against that single random seed, versus +2.24 with seed-matched pairs. The functional gate therefore did not change the decision here. It did give a better-calibrated utility estimate and quantified the quality gap (44% of BP's frozen-feature gain). It also showed that seed block 3 is weak (mean +1.05 points) and confirmed that EBD pretraining did not suppress convolutional activity.

**Alignment at EBD-backbone anchors (descriptive)**

Mean cosine with the task gradient over nine cells:

| Signal | conv1 | conv2 | conv3 | fc3 |
| --- | ---: | ---: | ---: | ---: |
| OCF | +0.252 | +0.258 | +0.261 | +0.061 |
| EBD label term | −0.016 | −0.035 | −0.083 | −0.077 |
| EBD centered | +0.217 | +0.215 | +0.187 | +0.009 |
| Mean Jacobian E[J] | +0.777 | +0.934 | +0.979 | +1.000 |
| Preconditioned Jacobian E[J]Σ | +0.155 | +0.282 | +0.263 | +0.061 |
| DFA | −0.022 | −0.005 | +0.022 | −0.016 |

OCF's feedback similarity to E[J]Σ was 0.83/0.88/0.90/1.00. On EBD-pretrained features, native EBD's centered signal is positively aligned in the convolutions, and its label term is small. On BP-pretrained features in stage 1 the centered signal averaged −0.315/−0.086/+0.189/−0.309. The mean Jacobian of EBD-trained networks is also far more uniform across examples than that of BP-trained networks. These are anchor measurements of representation-dependent compatibility, not accuracy results; stage 2B's interaction tests the accuracy consequence.

**Implications for stage 2B**

EBD backbones enter the locked stage-2B design. The interaction must be read alongside the source-quality gap: EBD features give 44% of BP's frozen-feature gain, and CIFAR-100 accuracy is about 16% against 35%. No quality-matched BP checkpoints exist (BP runs saved only steps 0 and 25,000), so a quality-matched sensitivity analysis would need a separately declared BP rerun with intermediate checkpoints.

EBD backbone training also retained its random error-correlation initialization. After 25,000 updates, accumulated data was 0.5–1.6% of the retained initial norm in seed 1. Probe MSE ended above the all-zero score while accuracy reached 15–17%.
