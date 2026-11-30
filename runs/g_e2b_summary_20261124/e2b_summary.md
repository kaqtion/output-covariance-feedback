# E2b summary (scoring half, selection on stopping half)

## bp_s1 (CIFAR-100 source 35.4%, anchor 44.14)

| Method | Arm | Epoch | Acc | Macro P | Macro R | Macro F1 | Macro AUC | conv2 disp. | Edge |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :-: |
| Linear probe | head_1e-4 | 6 | 44.12 | 43.49 | 44.12 | 43.68 | 81.32 | 0.000 |  |
| BP (reference) | bp_conv_0.0003 | 40 | 54.16 | 53.83 | 54.16 | 53.78 | 86.11 | 1.082 |  |
| OCF | ocf_all_0.0001 | 36 | 53.72 | 53.75 | 53.72 | 53.34 | 87.68 | 0.812 |  |
| OCF all layers | ocf_all_0.0001 | 36 | 53.72 | 53.75 | 53.72 | 53.34 | 87.68 | 0.812 |  |
| OCF fc3 only | ocf_fc3_0.0003 | 6 | 52.30 | 51.89 | 52.30 | 51.80 | 84.88 | 0.000 |  |
| DFA | dfa_all_1e-06 | 4 | 43.94 | 43.31 | 43.94 | 43.36 | 81.40 | 0.009 | edge |
| Local losses | local_all_0.0003 | 40 | 58.34 | 58.49 | 58.34 | 58.35 | 88.10 | 2.692 |  |

OCF minus: DFA +9.78 (win); Local losses -4.62 (loss); BP (reference) -0.44 (tie); Linear probe +9.60 (win)

## bp_tiny_s1 (CIFAR-100 source 14.9%, anchor 43.82)

| Method | Arm | Epoch | Acc | Macro P | Macro R | Macro F1 | Macro AUC | conv2 disp. | Edge |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :-: |
| Linear probe | head_1e-4 | 40 | 44.28 | 43.68 | 44.28 | 43.28 | 83.85 | 0.000 |  |
| BP (reference) | bp_conv_0.0003 | 32 | 51.00 | 50.80 | 51.00 | 50.83 | 84.14 | 2.516 |  |
| OCF | ocf_all_3e-05 | 36 | 51.64 | 50.73 | 51.64 | 50.80 | 87.82 | 0.721 |  |
| OCF all layers | ocf_all_3e-05 | 36 | 51.64 | 50.73 | 51.64 | 50.80 | 87.82 | 0.721 |  |
| OCF fc3 only | ocf_fc3_0.0001 | 40 | 47.74 | 47.45 | 47.74 | 47.21 | 83.47 | 0.000 |  |
| DFA | dfa_all_1e-06 | 2 | 43.88 | 43.88 | 43.88 | 42.80 | 83.74 | 0.007 | edge |
| Local losses | local_all_0.0003 | 40 | 55.64 | 55.95 | 55.64 | 55.70 | 86.01 | 4.781 |  |

OCF minus: DFA +7.76 (win); Local losses -4.00 (loss); BP (reference) +0.64 (win); Linear probe +7.36 (win)

## ebd_s1 (CIFAR-100 source 15.6%, anchor 38.66)

| Method | Arm | Epoch | Acc | Macro P | Macro R | Macro F1 | Macro AUC | conv2 disp. | Edge |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :-: |
| Linear probe | head_1e-4 | 28 | 45.12 | 45.23 | 45.12 | 44.69 | 82.74 | 0.000 |  |
| BP (reference) | bp_conv_0.0003 | 8 | 51.76 | 51.67 | 51.76 | 51.29 | 85.17 | 0.549 |  |
| OCF | ocf_all_0.0001 | 38 | 52.82 | 52.27 | 52.82 | 51.91 | 87.78 | 0.457 |  |
| OCF all layers | ocf_all_0.0001 | 38 | 52.82 | 52.27 | 52.82 | 51.91 | 87.78 | 0.457 |  |
| OCF fc3 only | ocf_fc3_0.0001 | 34 | 46.94 | 47.08 | 46.94 | 46.93 | 83.00 | 0.000 |  |
| DFA | dfa_all_1e-06 | 6 | 43.86 | 43.39 | 43.86 | 43.14 | 82.11 | 0.009 | edge |
| Local losses | local_all_0.0003 | 40 | 56.10 | 56.22 | 56.10 | 56.02 | 86.76 | 1.650 |  |

OCF minus: DFA +8.96 (win); Local losses -3.28 (loss); BP (reference) +1.06 (win); Linear probe +7.70 (win)

## bp_leaky01_s1 (CIFAR-100 source 36.1%, anchor 52.28)

| Method | Arm | Epoch | Acc | Macro P | Macro R | Macro F1 | Macro AUC | conv2 disp. | Edge |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :-: |
| Linear probe | head_1e-4 | 6 | 52.92 | 52.36 | 52.92 | 52.40 | 86.08 | 0.000 |  |
| BP (reference) | bp_conv_0.0003 | 24 | 57.32 | 57.49 | 57.32 | 57.23 | 87.33 | 1.176 |  |
| OCF | ocf_all_0.0001 | 40 | 57.70 | 58.46 | 57.70 | 57.64 | 89.99 | 0.968 |  |
| OCF all layers | ocf_all_0.0001 | 40 | 57.70 | 58.46 | 57.70 | 57.64 | 89.99 | 0.968 |  |
| OCF fc3 only | ocf_fc3_3e-05 | 6 | 55.10 | 54.71 | 55.10 | 54.61 | 86.82 | 0.000 | edge |
| DFA | dfa_all_1e-06 | 2 | 52.44 | 51.78 | 52.44 | 51.50 | 85.97 | 0.007 | edge |
| Local losses | local_all_0.0003 | 36 | 59.28 | 59.68 | 59.28 | 59.11 | 87.78 | 2.946 |  |

OCF minus: DFA +5.26 (win); Local losses -1.58 (loss); BP (reference) +0.38 (tie); Linear probe +4.78 (win)

## bp_strong_s1 (CIFAR-100 source 61.0%, anchor 62.76)

| Method | Arm | Epoch | Acc | Macro P | Macro R | Macro F1 | Macro AUC | conv2 disp. | Edge |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :-: |
| Linear probe | head_1e-4 | 38 | 67.46 | 67.16 | 67.46 | 67.10 | 92.26 | 0.000 |  |
| BP (reference) | bp_conv_0.0001 | 8 | 70.92 | 71.00 | 70.92 | 70.89 | 93.17 | 0.204 |  |
| OCF | ocf_fc3_0.001 | 26 | 70.94 | 71.43 | 70.94 | 71.10 | 93.88 | 0.000 | edge |
| OCF all layers | ocf_all_3e-05 | 36 | 69.06 | 69.03 | 69.06 | 68.97 | 93.04 | 0.352 |  |
| OCF fc3 only | ocf_fc3_0.001 | 26 | 70.94 | 71.43 | 70.94 | 71.10 | 93.88 | 0.000 | edge |
| BP fc3 only | bp_fc3_0.001 | 22 | 71.24 | 71.52 | 71.24 | 71.29 | 93.75 | 0.000 | edge |
| DFA | dfa_all_1e-06 | 12 | 65.14 | 64.88 | 65.14 | 64.88 | 90.95 | 0.019 | edge |
| Local losses | local_all_3e-05 | 20 | 70.68 | 70.51 | 70.68 | 70.56 | 92.98 | 0.219 |  |

OCF minus: DFA +5.80 (win); Local losses +0.26 (tie); BP (reference) +0.02 (tie); Linear probe +3.48 (win)

## bp_strong_s2 (CIFAR-100 source 60.6%, anchor 63.26)

| Method | Arm | Epoch | Acc | Macro P | Macro R | Macro F1 | Macro AUC | conv2 disp. | Edge |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :-: |
| Linear probe | head_1e-4 | 10 | 68.94 | 68.75 | 68.94 | 68.77 | 92.81 | 0.000 |  |
| BP (reference) | bp_conv_0.0003 | 40 | 70.70 | 70.59 | 70.70 | 70.58 | 93.07 | 1.097 |  |
| OCF | ocf_fc3_0.001 | 34 | 71.12 | 71.94 | 71.12 | 71.39 | 94.07 | 0.000 | edge |
| OCF all layers | ocf_all_3e-05 | 10 | 69.78 | 69.46 | 69.78 | 69.54 | 93.20 | 0.118 |  |
| OCF fc3 only | ocf_fc3_0.001 | 34 | 71.12 | 71.94 | 71.12 | 71.39 | 94.07 | 0.000 | edge |
| BP fc3 only | bp_fc3_0.001 | 6 | 72.06 | 72.19 | 72.06 | 71.95 | 93.68 | 0.000 | edge |
| DFA | dfa_all_1e-06 | 14 | 66.72 | 66.66 | 66.72 | 66.65 | 91.88 | 0.020 | edge |
| Local losses | local_all_0.0001 | 16 | 70.20 | 70.30 | 70.20 | 70.13 | 92.91 | 0.459 |  |

OCF minus: DFA +4.40 (win); Local losses +0.92 (win); BP (reference) +0.42 (tie); Linear probe +2.18 (win)

## bp_strong_s3 (CIFAR-100 source 60.9%, anchor 63.16)

| Method | Arm | Epoch | Acc | Macro P | Macro R | Macro F1 | Macro AUC | conv2 disp. | Edge |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :-: |
| Linear probe | head_1e-4 | 20 | 68.38 | 68.18 | 68.38 | 68.24 | 92.49 | 0.000 |  |
| BP (reference) | bp_conv_0.0003 | 6 | 70.72 | 71.53 | 70.72 | 70.60 | 93.18 | 0.405 |  |
| OCF | ocf_fc3_0.001 | 30 | 71.28 | 71.45 | 71.28 | 71.23 | 94.15 | 0.000 | edge |
| OCF all layers | ocf_all_1e-05 | 26 | 68.34 | 68.05 | 68.34 | 68.12 | 92.75 | 0.114 |  |
| OCF fc3 only | ocf_fc3_0.001 | 30 | 71.28 | 71.45 | 71.28 | 71.23 | 94.15 | 0.000 | edge |
| BP fc3 only | bp_fc3_0.001 | 8 | 72.28 | 72.13 | 72.28 | 72.15 | 93.65 | 0.000 | edge |
| DFA | dfa_all_1e-06 | 6 | 65.38 | 65.20 | 65.38 | 65.14 | 91.22 | 0.013 | edge |
| Local losses | local_all_0.0001 | 16 | 70.62 | 70.41 | 70.62 | 70.34 | 92.81 | 0.425 |  |

OCF minus: DFA +5.90 (win); Local losses +0.66 (win); BP (reference) +0.56 (win); Linear probe +2.90 (win)

## bp_strong_leaky01_s1 (CIFAR-100 source 61.7%, anchor 63.98)

| Method | Arm | Epoch | Acc | Macro P | Macro R | Macro F1 | Macro AUC | conv2 disp. | Edge |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :-: |
| Linear probe | head_1e-4 | 4 | 69.12 | 68.94 | 69.12 | 68.93 | 92.47 | 0.000 |  |
| BP (reference) | bp_conv_0.0001 | 4 | 70.72 | 70.98 | 70.72 | 70.55 | 93.31 | 0.128 |  |
| OCF | ocf_fc3_0.0001 | 10 | 70.54 | 70.37 | 70.54 | 70.41 | 92.94 | 0.000 |  |
| OCF all layers | ocf_all_0.0001 | 10 | 67.20 | 67.48 | 67.20 | 67.06 | 92.86 | 0.299 |  |
| OCF fc3 only | ocf_fc3_0.0001 | 10 | 70.54 | 70.37 | 70.54 | 70.41 | 92.94 | 0.000 |  |
| BP fc3 only | bp_fc3_0.001 | 20 | 71.50 | 71.78 | 71.50 | 71.53 | 93.61 | 0.000 | edge |
| DFA | dfa_all_1e-06 | 12 | 66.24 | 65.94 | 66.24 | 66.04 | 91.42 | 0.025 | edge |
| Local losses | local_all_3e-05 | 16 | 70.40 | 70.45 | 70.40 | 70.23 | 93.01 | 0.175 |  |

OCF minus: DFA +4.30 (win); Local losses +0.14 (tie); BP (reference) -0.18 (tie); Linear probe +1.42 (win)

## Strong ReLU backbones pooled (mean Δ, t95 across source seeds)

- OCF − DFA: +5.37 [+3.28, +7.45]
- OCF − Local losses: +0.61 [-0.21, +1.44]
- OCF − BP (reference): +0.33 [-0.36, +1.03]

## C3 reading: SUPPORTED (vs DFA; no loss on any backbone: True; won 8/8)
