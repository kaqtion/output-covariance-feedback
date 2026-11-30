# E2b summary (scoring half, selection on stopping half)

## bp_s1 (CIFAR-100 source 35.4%, anchor 45.52)

| Method | Arm | Epoch | Acc | Macro P | Macro R | Macro F1 | Macro AUC | conv2 disp. | Edge |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :-: |
| Linear probe | head_1e-4 | 2 | 45.80 | 44.36 | 45.80 | 44.53 | 80.49 | 0.000 |  |
| BP (reference) | bp_conv_0.001 | 28 | 81.74 | 81.80 | 81.74 | 81.75 | 95.71 | 3.626 | edge |
| OCF | ocf_all_0.0001 | 24 | 78.76 | 79.03 | 78.76 | 78.57 | 95.20 | 0.895 |  |
| OCF all layers | ocf_all_0.0001 | 24 | 78.76 | 79.03 | 78.76 | 78.57 | 95.20 | 0.895 |  |
| OCF fc3 only | ocf_fc3_0.0003 | 16 | 71.74 | 72.13 | 71.74 | 71.85 | 92.73 | 0.000 | edge |
| DFA | dfa_all_3e-06 | 2 | 46.22 | 45.46 | 46.22 | 45.16 | 80.83 | 0.015 | edge |
| Local losses | local_all_0.0003 | 40 | 81.92 | 82.08 | 81.92 | 81.93 | 96.19 | 3.502 | edge |

OCF minus: DFA +32.54 (win); Local losses -3.16 (loss); BP (reference) -2.98 (loss); Linear probe +32.96 (win)

## bp_strong_s1 (CIFAR-100 source 61.0%, anchor 65.10)

| Method | Arm | Epoch | Acc | Macro P | Macro R | Macro F1 | Macro AUC | conv2 disp. | Edge |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :-: |
| Linear probe | head_1e-4 | 24 | 69.04 | 69.41 | 69.04 | 68.80 | 91.24 | 0.000 |  |
| BP (reference) | bp_conv_0.001 | 26 | 85.50 | 85.60 | 85.50 | 85.50 | 97.19 | 3.149 | edge |
| OCF | ocf_all_0.0001 | 40 | 75.22 | 76.60 | 75.22 | 75.50 | 94.63 | 0.880 |  |
| OCF all layers | ocf_all_0.0001 | 40 | 75.22 | 76.60 | 75.22 | 75.50 | 94.63 | 0.880 |  |
| OCF fc3 only | ocf_fc3_0.0003 | 22 | 75.50 | 75.75 | 75.50 | 75.58 | 94.06 | 0.000 | edge |
| DFA | dfa_all_3e-06 | 2 | 67.32 | 66.98 | 67.32 | 67.03 | 90.71 | 0.012 | edge |
| Local losses | local_all_0.0003 | 32 | 84.40 | 84.51 | 84.40 | 84.39 | 96.87 | 2.292 | edge |

OCF minus: DFA +7.90 (win); Local losses -9.18 (loss); BP (reference) -10.28 (loss); Linear probe +6.18 (win)

## bp_tiny_s1 (CIFAR-100 source 14.9%, anchor 36.80)

| Method | Arm | Epoch | Acc | Macro P | Macro R | Macro F1 | Macro AUC | conv2 disp. | Edge |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :-: |
| Linear probe | head_1e-4 | 34 | 38.98 | 38.23 | 38.98 | 37.87 | 74.60 | 0.000 |  |
| BP (reference) | bp_conv_0.0003 | 34 | 83.06 | 83.09 | 83.06 | 83.05 | 96.32 | 3.119 |  |
| OCF | ocf_all_0.0001 | 36 | 80.76 | 81.07 | 80.76 | 80.82 | 96.05 | 1.351 |  |
| OCF all layers | ocf_all_0.0001 | 36 | 80.76 | 81.07 | 80.76 | 80.82 | 96.05 | 1.351 |  |
| OCF fc3 only | ocf_fc3_0.0003 | 32 | 61.42 | 61.31 | 61.42 | 61.28 | 87.86 | 0.000 | edge |
| DFA | dfa_all_3e-06 | 2 | 31.04 | 37.32 | 31.04 | 28.33 | 72.09 | 0.029 | edge |
| Local losses | local_all_0.0003 | 40 | 83.26 | 83.59 | 83.26 | 83.28 | 96.33 | 5.470 | edge |

OCF minus: DFA +49.72 (win); Local losses -2.50 (loss); BP (reference) -2.30 (loss); Linear probe +41.78 (win)

## bp_leaky01_s1 (CIFAR-100 source 36.1%, anchor 65.72)

| Method | Arm | Epoch | Acc | Macro P | Macro R | Macro F1 | Macro AUC | conv2 disp. | Edge |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :-: |
| Linear probe | head_1e-4 | 36 | 66.26 | 66.02 | 66.26 | 65.53 | 89.65 | 0.000 |  |
| BP (reference) | bp_conv_0.001 | 24 | 85.00 | 85.04 | 85.00 | 84.99 | 96.75 | 3.999 | edge |
| OCF | ocf_all_0.0001 | 36 | 80.50 | 80.48 | 80.50 | 80.42 | 95.96 | 1.045 |  |
| OCF all layers | ocf_all_0.0001 | 36 | 80.50 | 80.48 | 80.50 | 80.42 | 95.96 | 1.045 |  |
| OCF fc3 only | ocf_fc3_0.0001 | 16 | 74.16 | 74.15 | 74.16 | 74.08 | 93.14 | 0.000 | edge |
| DFA | dfa_all_3e-06 | 2 | 31.62 | 58.84 | 31.62 | 31.52 | 81.58 | 0.097 | edge |
| Local losses | local_all_0.0003 | 28 | 82.80 | 82.85 | 82.80 | 82.74 | 96.18 | 3.260 | edge |

OCF minus: DFA +48.88 (win); Local losses -2.30 (loss); BP (reference) -4.50 (loss); Linear probe +14.24 (win)

## bp_strong_leaky01_s1 (CIFAR-100 source 61.7%, anchor 67.02)

| Method | Arm | Epoch | Acc | Macro P | Macro R | Macro F1 | Macro AUC | conv2 disp. | Edge |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :-: |
| Linear probe | head_1e-4 | 34 | 70.18 | 70.09 | 70.18 | 69.75 | 91.95 | 0.000 |  |
| BP (reference) | bp_conv_0.001 | 30 | 85.12 | 85.10 | 85.12 | 85.08 | 97.08 | 2.646 | edge |
| OCF | ocf_fc3_0.0003 | 24 | 77.54 | 77.58 | 77.54 | 77.52 | 94.74 | 0.000 | edge |
| OCF all layers | ocf_all_0.0001 | 30 | 75.84 | 76.79 | 75.84 | 75.70 | 94.43 | 0.710 |  |
| OCF fc3 only | ocf_fc3_0.0003 | 24 | 77.54 | 77.58 | 77.54 | 77.52 | 94.74 | 0.000 | edge |
| DFA | dfa_all_3e-06 | 2 | 68.74 | 68.49 | 68.74 | 68.41 | 91.33 | 0.012 | edge |
| Local losses | local_all_0.0003 | 40 | 84.86 | 85.01 | 84.86 | 84.89 | 96.95 | 2.315 | edge |

OCF minus: DFA +8.80 (win); Local losses -7.32 (loss); BP (reference) -7.58 (loss); Linear probe +7.36 (win)

## Strong ReLU backbones pooled (mean Δ, t95 across source seeds)

- OCF − DFA: +7.90
- OCF − Local losses: -9.18
- OCF − BP (reference): -10.28

## C3 reading: SUPPORTED (vs DFA; no loss on any backbone: True; won 5/5)
