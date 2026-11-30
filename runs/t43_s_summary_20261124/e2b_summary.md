# E2b summary (scoring half, selection on stopping half)

## bp_s1 (CIFAR-100 source 35.4%, anchor 45.40)

| Method | Arm | Epoch | Acc | Macro P | Macro R | Macro F1 | Macro AUC | conv2 disp. | Edge |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :-: |
| Linear probe | head_1e-4 | 14 | 45.30 | 44.06 | 45.30 | 43.99 | 80.28 | 0.000 |  |
| BP (reference) | bp_conv_0.001 | 40 | 82.00 | 82.04 | 82.00 | 81.97 | 96.02 | 4.423 |  |
| OCF | ocf_all_0.0001 | 32 | 80.60 | 80.63 | 80.60 | 80.48 | 95.92 | 1.020 |  |
| OCF all layers | ocf_all_0.0001 | 32 | 80.60 | 80.63 | 80.60 | 80.48 | 95.92 | 1.020 |  |
| OCF fc3 only | ocf_fc3_0.0003 | 8 | 71.70 | 71.96 | 71.70 | 71.65 | 92.75 | 0.000 |  |
| DFA | dfa_all_1e-06 | 2 | 45.16 | 43.82 | 45.16 | 43.87 | 80.28 | 0.004 | edge |
| Local losses | local_all_0.0003 | 38 | 82.42 | 82.62 | 82.42 | 82.45 | 96.46 | 3.449 |  |

OCF minus: DFA +35.44 (win); Local losses -1.82 (loss); BP (reference) -1.40 (loss); Linear probe +35.30 (win)

## bp_strong_s1 (CIFAR-100 source 61.0%, anchor 63.74)

| Method | Arm | Epoch | Acc | Macro P | Macro R | Macro F1 | Macro AUC | conv2 disp. | Edge |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :-: |
| Linear probe | head_1e-4 | 26 | 68.24 | 68.12 | 68.24 | 68.03 | 91.42 | 0.000 |  |
| BP (reference) | bp_conv_0.001 | 32 | 85.58 | 85.65 | 85.58 | 85.57 | 96.93 | 3.627 |  |
| OCF | ocf_fc3_0.001 | 16 | 75.32 | 76.00 | 75.32 | 75.53 | 94.57 | 0.000 | edge |
| OCF all layers | ocf_all_0.0001 | 38 | 75.34 | 75.84 | 75.34 | 75.00 | 94.53 | 0.858 |  |
| OCF fc3 only | ocf_fc3_0.001 | 16 | 75.32 | 76.00 | 75.32 | 75.53 | 94.57 | 0.000 | edge |
| DFA | dfa_all_1e-06 | 2 | 67.10 | 67.14 | 67.10 | 66.98 | 90.52 | 0.006 | edge |
| Local losses | local_all_0.001 | 32 | 84.76 | 84.96 | 84.76 | 84.77 | 97.79 | 5.939 | edge |

OCF minus: DFA +8.22 (win); Local losses -9.44 (loss); BP (reference) -10.26 (loss); Linear probe +7.08 (win)

## bp_tiny_s1 (CIFAR-100 source 14.9%, anchor 36.00)

| Method | Arm | Epoch | Acc | Macro P | Macro R | Macro F1 | Macro AUC | conv2 disp. | Edge |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :-: |
| Linear probe | head_1e-4 | 40 | 38.00 | 37.63 | 38.00 | 36.82 | 74.52 | 0.000 |  |
| BP (reference) | bp_conv_0.001 | 38 | 83.00 | 83.06 | 83.00 | 82.95 | 96.20 | 5.875 |  |
| OCF | ocf_all_3e-05 | 40 | 79.56 | 80.12 | 79.56 | 79.11 | 95.50 | 0.931 |  |
| OCF all layers | ocf_all_3e-05 | 40 | 79.56 | 80.12 | 79.56 | 79.11 | 95.50 | 0.931 |  |
| OCF fc3 only | ocf_fc3_0.0001 | 40 | 61.86 | 61.88 | 61.86 | 61.56 | 87.86 | 0.000 |  |
| DFA | dfa_all_1e-06 | 2 | 36.00 | 35.79 | 36.00 | 34.50 | 73.32 | 0.009 | edge |
| Local losses | local_all_0.0003 | 30 | 83.28 | 83.32 | 83.28 | 83.24 | 96.47 | 4.689 |  |

OCF minus: DFA +43.56 (win); Local losses -3.72 (loss); BP (reference) -3.44 (loss); Linear probe +41.56 (win)

## bp_leaky01_s1 (CIFAR-100 source 36.1%, anchor 65.70)

| Method | Arm | Epoch | Acc | Macro P | Macro R | Macro F1 | Macro AUC | conv2 disp. | Edge |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :-: |
| Linear probe | head_1e-4 | 38 | 66.44 | 66.31 | 66.44 | 65.87 | 89.59 | 0.000 |  |
| BP (reference) | bp_conv_0.001 | 38 | 84.42 | 84.49 | 84.42 | 84.43 | 96.87 | 4.552 |  |
| OCF | ocf_all_0.0001 | 30 | 80.30 | 80.40 | 80.30 | 80.22 | 95.89 | 1.062 |  |
| OCF all layers | ocf_all_0.0001 | 30 | 80.30 | 80.40 | 80.30 | 80.22 | 95.89 | 1.062 |  |
| OCF fc3 only | ocf_fc3_0.0001 | 12 | 74.82 | 74.83 | 74.82 | 74.74 | 93.01 | 0.000 |  |
| DFA | dfa_all_1e-06 | 2 | 64.72 | 65.39 | 64.72 | 63.74 | 89.33 | 0.010 | edge |
| Local losses | local_all_0.0003 | 40 | 83.54 | 83.75 | 83.54 | 83.57 | 96.62 | 4.015 |  |

OCF minus: DFA +15.58 (win); Local losses -3.24 (loss); BP (reference) -4.12 (loss); Linear probe +13.86 (win)

## bp_strong_leaky01_s1 (CIFAR-100 source 61.7%, anchor 67.20)

| Method | Arm | Epoch | Acc | Macro P | Macro R | Macro F1 | Macro AUC | conv2 disp. | Edge |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :-: |
| Linear probe | head_1e-4 | 32 | 71.24 | 71.00 | 71.24 | 70.94 | 92.33 | 0.000 |  |
| BP (reference) | bp_conv_0.001 | 38 | 85.42 | 85.50 | 85.42 | 85.43 | 97.22 | 3.155 |  |
| OCF | ocf_fc3_0.001 | 16 | 77.78 | 78.08 | 77.78 | 77.77 | 95.28 | 0.000 | edge |
| OCF all layers | ocf_all_0.0001 | 34 | 76.52 | 76.92 | 76.52 | 76.45 | 94.91 | 0.767 |  |
| OCF fc3 only | ocf_fc3_0.001 | 16 | 77.78 | 78.08 | 77.78 | 77.77 | 95.28 | 0.000 | edge |
| DFA | dfa_all_1e-06 | 2 | 68.96 | 68.92 | 68.96 | 68.86 | 91.21 | 0.007 | edge |
| Local losses | local_all_0.0003 | 34 | 85.14 | 85.36 | 85.14 | 85.20 | 97.13 | 2.084 |  |

OCF minus: DFA +8.82 (win); Local losses -7.36 (loss); BP (reference) -7.64 (loss); Linear probe +6.54 (win)

## Strong ReLU backbones pooled (mean Δ, t95 across source seeds)

- OCF − DFA: +8.22
- OCF − Local losses: -9.44
- OCF − BP (reference): -10.26

## C3 reading: SUPPORTED (vs DFA; no loss on any backbone: True; won 5/5)
