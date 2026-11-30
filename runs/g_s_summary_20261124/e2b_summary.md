# E2b summary (scoring half, selection on stopping half)

## bp_s1 (CIFAR-100 source 35.4%, anchor 45.52)

| Method | Arm | Epoch | Acc | Macro P | Macro R | Macro F1 | Macro AUC | conv2 disp. | Edge |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :-: |
| Linear probe | head_1e-4 | 2 | 45.80 | 44.36 | 45.80 | 44.53 | 80.49 | 0.000 |  |
| BP (reference) | bp_conv_0.001 | 28 | 81.74 | 81.80 | 81.74 | 81.75 | 95.71 | 3.626 |  |
| OCF | ocf_all_0.0001 | 24 | 78.76 | 79.03 | 78.76 | 78.57 | 95.20 | 0.895 |  |
| OCF all layers | ocf_all_0.0001 | 24 | 78.76 | 79.03 | 78.76 | 78.57 | 95.20 | 0.895 |  |
| OCF fc3 only | ocf_fc3_0.0003 | 16 | 71.74 | 72.13 | 71.74 | 71.85 | 92.73 | 0.000 |  |
| DFA | dfa_all_1e-06 | 8 | 46.26 | 45.67 | 46.26 | 45.16 | 80.78 | 0.021 | edge |
| Local losses | local_all_0.001 | 28 | 82.68 | 82.77 | 82.68 | 82.67 | 96.43 | 6.442 | edge |

OCF minus: DFA +32.50 (win); Local losses -3.92 (loss); BP (reference) -2.98 (loss); Linear probe +32.96 (win)

## bp_strong_s1 (CIFAR-100 source 61.0%, anchor 65.10)

| Method | Arm | Epoch | Acc | Macro P | Macro R | Macro F1 | Macro AUC | conv2 disp. | Edge |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :-: |
| Linear probe | head_1e-4 | 24 | 69.04 | 69.41 | 69.04 | 68.80 | 91.24 | 0.000 |  |
| BP (reference) | bp_conv_0.001 | 26 | 85.50 | 85.60 | 85.50 | 85.50 | 97.19 | 3.149 |  |
| OCF | ocf_all_0.0001 | 40 | 75.22 | 76.60 | 75.22 | 75.50 | 94.63 | 0.880 |  |
| OCF all layers | ocf_all_0.0001 | 40 | 75.22 | 76.60 | 75.22 | 75.50 | 94.63 | 0.880 |  |
| OCF fc3 only | ocf_fc3_0.001 | 12 | 76.50 | 76.86 | 76.50 | 76.47 | 94.85 | 0.000 | edge |
| DFA | dfa_all_1e-06 | 8 | 67.08 | 66.72 | 67.08 | 66.75 | 90.70 | 0.015 | edge |
| Local losses | local_all_0.001 | 22 | 84.58 | 84.70 | 84.58 | 84.57 | 97.20 | 4.606 | edge |

OCF minus: DFA +8.14 (win); Local losses -9.36 (loss); BP (reference) -10.28 (loss); Linear probe +6.18 (win)

## bp_tiny_s1 (CIFAR-100 source 14.9%, anchor 36.80)

| Method | Arm | Epoch | Acc | Macro P | Macro R | Macro F1 | Macro AUC | conv2 disp. | Edge |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :-: |
| Linear probe | head_1e-4 | 34 | 38.98 | 38.23 | 38.98 | 37.87 | 74.60 | 0.000 |  |
| BP (reference) | bp_conv_0.0003 | 34 | 83.06 | 83.09 | 83.06 | 83.05 | 96.32 | 3.119 |  |
| OCF | ocf_all_0.0001 | 36 | 80.76 | 81.07 | 80.76 | 80.82 | 96.05 | 1.351 |  |
| OCF all layers | ocf_all_0.0001 | 36 | 80.76 | 81.07 | 80.76 | 80.82 | 96.05 | 1.351 |  |
| OCF fc3 only | ocf_fc3_0.0003 | 32 | 61.42 | 61.31 | 61.42 | 61.28 | 87.86 | 0.000 |  |
| DFA | dfa_all_1e-06 | 2 | 36.62 | 37.11 | 36.62 | 34.97 | 73.89 | 0.008 | edge |
| Local losses | local_all_0.0003 | 40 | 83.26 | 83.59 | 83.26 | 83.28 | 96.33 | 5.470 |  |

OCF minus: DFA +44.14 (win); Local losses -2.50 (loss); BP (reference) -2.30 (loss); Linear probe +41.78 (win)

## bp_leaky01_s1 (CIFAR-100 source 36.1%, anchor 65.72)

| Method | Arm | Epoch | Acc | Macro P | Macro R | Macro F1 | Macro AUC | conv2 disp. | Edge |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :-: |
| Linear probe | head_1e-4 | 36 | 66.26 | 66.02 | 66.26 | 65.53 | 89.65 | 0.000 |  |
| BP (reference) | bp_conv_0.001 | 24 | 85.00 | 85.04 | 85.00 | 84.99 | 96.75 | 3.999 |  |
| OCF | ocf_all_0.0001 | 36 | 80.50 | 80.48 | 80.50 | 80.42 | 95.96 | 1.045 |  |
| OCF all layers | ocf_all_0.0001 | 36 | 80.50 | 80.48 | 80.50 | 80.42 | 95.96 | 1.045 |  |
| OCF fc3 only | ocf_fc3_0.0001 | 16 | 74.16 | 74.15 | 74.16 | 74.08 | 93.14 | 0.000 |  |
| DFA | dfa_all_1e-06 | 2 | 60.98 | 65.57 | 60.98 | 61.26 | 88.88 | 0.017 | edge |
| Local losses | local_all_0.0003 | 28 | 82.80 | 82.85 | 82.80 | 82.74 | 96.18 | 3.260 |  |

OCF minus: DFA +19.52 (win); Local losses -2.30 (loss); BP (reference) -4.50 (loss); Linear probe +14.24 (win)

## bp_strong_leaky01_s1 (CIFAR-100 source 61.7%, anchor 67.02)

| Method | Arm | Epoch | Acc | Macro P | Macro R | Macro F1 | Macro AUC | conv2 disp. | Edge |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :-: |
| Linear probe | head_1e-4 | 34 | 70.18 | 70.09 | 70.18 | 69.75 | 91.95 | 0.000 |  |
| BP (reference) | bp_conv_0.001 | 30 | 85.12 | 85.10 | 85.12 | 85.08 | 97.08 | 2.646 |  |
| OCF | ocf_fc3_0.001 | 18 | 78.44 | 78.68 | 78.44 | 78.40 | 95.14 | 0.000 | edge |
| OCF all layers | ocf_all_0.0001 | 30 | 75.84 | 76.79 | 75.84 | 75.70 | 94.43 | 0.710 |  |
| OCF fc3 only | ocf_fc3_0.001 | 18 | 78.44 | 78.68 | 78.44 | 78.40 | 95.14 | 0.000 | edge |
| DFA | dfa_all_1e-06 | 4 | 69.14 | 68.92 | 69.14 | 68.82 | 91.38 | 0.009 | edge |
| Local losses | local_all_0.001 | 40 | 84.74 | 84.82 | 84.74 | 84.74 | 96.97 | 5.121 | edge |

OCF minus: DFA +9.30 (win); Local losses -6.30 (loss); BP (reference) -6.68 (loss); Linear probe +8.26 (win)

## Strong ReLU backbones pooled (mean Δ, t95 across source seeds)

- OCF − DFA: +8.14
- OCF − Local losses: -9.36
- OCF − BP (reference): -10.28

## C3 reading: SUPPORTED (vs DFA; no loss on any backbone: True; won 5/5)
