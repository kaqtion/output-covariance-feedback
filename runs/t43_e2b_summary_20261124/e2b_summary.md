# E2b summary (scoring half, selection on stopping half)

## bp_s1 (CIFAR-100 source 35.4%, anchor 44.46)

| Method | Arm | Epoch | Acc | Macro P | Macro R | Macro F1 | Macro AUC | conv2 disp. | Edge |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :-: |
| Linear probe | head_1e-4 | 2 | 44.50 | 43.79 | 44.50 | 44.00 | 81.70 | 0.000 |  |
| BP (reference) | bp_conv_0.0003 | 38 | 54.46 | 54.39 | 54.46 | 54.33 | 86.22 | 1.035 |  |
| OCF | ocf_fc3_0.0003 | 4 | 51.02 | 50.27 | 51.02 | 50.28 | 85.77 | 0.000 |  |
| OCF all layers | ocf_all_3e-05 | 14 | 50.90 | 50.07 | 50.90 | 50.20 | 84.53 | 0.199 |  |
| OCF fc3 only | ocf_fc3_0.0003 | 4 | 51.02 | 50.27 | 51.02 | 50.28 | 85.77 | 0.000 |  |
| DFA | dfa_all_1e-06 | 18 | 43.96 | 43.05 | 43.96 | 42.73 | 81.65 | 0.037 | edge |
| Local losses | local_all_0.0003 | 40 | 57.62 | 57.78 | 57.62 | 57.58 | 87.58 | 2.829 |  |

OCF minus: DFA +7.06 (win); Local losses -6.60 (loss); BP (reference) -3.44 (loss); Linear probe +6.52 (win)

## bp_tiny_s1 (CIFAR-100 source 14.9%, anchor 43.60)

| Method | Arm | Epoch | Acc | Macro P | Macro R | Macro F1 | Macro AUC | conv2 disp. | Edge |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :-: |
| Linear probe | head_1e-4 | 40 | 43.84 | 43.28 | 43.84 | 42.93 | 83.80 | 0.000 |  |
| BP (reference) | bp_conv_0.0003 | 34 | 50.48 | 50.46 | 50.48 | 50.40 | 83.80 | 2.554 |  |
| OCF | ocf_all_0.0001 | 32 | 52.80 | 52.70 | 52.80 | 52.46 | 87.72 | 1.512 |  |
| OCF all layers | ocf_all_0.0001 | 32 | 52.80 | 52.70 | 52.80 | 52.46 | 87.72 | 1.512 |  |
| OCF fc3 only | ocf_fc3_0.0001 | 32 | 48.78 | 48.18 | 48.78 | 48.23 | 84.48 | 0.000 |  |
| DFA | dfa_all_1e-06 | 2 | 43.80 | 43.13 | 43.80 | 42.88 | 83.72 | 0.008 | edge |
| Local losses | local_all_0.0003 | 28 | 54.22 | 53.96 | 54.22 | 53.97 | 85.33 | 3.599 |  |

OCF minus: DFA +9.00 (win); Local losses -1.42 (loss); BP (reference) +2.32 (win); Linear probe +8.96 (win)

## ebd_s1 (CIFAR-100 source 15.6%, anchor 36.56)

| Method | Arm | Epoch | Acc | Macro P | Macro R | Macro F1 | Macro AUC | conv2 disp. | Edge |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :-: |
| Linear probe | head_1e-4 | 32 | 45.40 | 44.83 | 45.40 | 44.86 | 82.54 | 0.000 |  |
| BP (reference) | bp_conv_0.001 | 40 | 51.66 | 51.26 | 51.66 | 51.41 | 84.75 | 3.272 |  |
| OCF | ocf_all_0.0001 | 38 | 52.44 | 52.83 | 52.44 | 51.36 | 87.71 | 0.455 |  |
| OCF all layers | ocf_all_0.0001 | 38 | 52.44 | 52.83 | 52.44 | 51.36 | 87.71 | 0.455 |  |
| OCF fc3 only | ocf_fc3_0.0003 | 24 | 46.86 | 47.35 | 46.86 | 46.83 | 82.75 | 0.000 |  |
| DFA | dfa_all_3e-06 | 4 | 43.26 | 42.44 | 43.26 | 42.59 | 80.85 | 0.023 |  |
| Local losses | local_all_0.0003 | 40 | 54.58 | 54.43 | 54.58 | 54.23 | 86.19 | 1.631 |  |

OCF minus: DFA +9.18 (win); Local losses -2.14 (loss); BP (reference) +0.78 (win); Linear probe +7.04 (win)

## bp_leaky01_s1 (CIFAR-100 source 36.1%, anchor 53.28)

| Method | Arm | Epoch | Acc | Macro P | Macro R | Macro F1 | Macro AUC | conv2 disp. | Edge |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :-: |
| Linear probe | head_1e-4 | 4 | 53.42 | 52.89 | 53.42 | 52.95 | 86.37 | 0.000 |  |
| BP (reference) | bp_conv_0.0003 | 40 | 58.58 | 58.75 | 58.58 | 58.64 | 88.30 | 1.496 |  |
| OCF | ocf_all_0.0001 | 38 | 56.52 | 56.57 | 56.52 | 55.98 | 89.52 | 0.935 |  |
| OCF all layers | ocf_all_0.0001 | 38 | 56.52 | 56.57 | 56.52 | 55.98 | 89.52 | 0.935 |  |
| OCF fc3 only | ocf_fc3_3e-05 | 8 | 54.52 | 54.37 | 54.52 | 54.19 | 86.95 | 0.000 | edge |
| DFA | dfa_all_1e-06 | 2 | 53.24 | 52.69 | 53.24 | 52.53 | 86.19 | 0.008 | edge |
| Local losses | local_all_0.0003 | 36 | 57.78 | 57.98 | 57.78 | 57.69 | 87.88 | 2.937 |  |

OCF minus: DFA +3.28 (win); Local losses -1.26 (loss); BP (reference) -2.06 (loss); Linear probe +3.10 (win)

## bp_strong_s1 (CIFAR-100 source 61.0%, anchor 64.64)

| Method | Arm | Epoch | Acc | Macro P | Macro R | Macro F1 | Macro AUC | conv2 disp. | Edge |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :-: |
| Linear probe | head_1e-4 | 18 | 68.12 | 68.04 | 68.12 | 67.96 | 92.34 | 0.000 |  |
| BP (reference) | bp_conv_3e-05 | 4 | 70.52 | 70.81 | 70.52 | 70.56 | 93.16 | 0.050 | edge |
| OCF | ocf_fc3_0.001 | 30 | 71.62 | 71.91 | 71.62 | 71.63 | 94.16 | 0.000 | edge |
| OCF all layers | ocf_all_3e-05 | 36 | 69.84 | 70.01 | 69.84 | 69.84 | 93.30 | 0.378 |  |
| OCF fc3 only | ocf_fc3_0.001 | 30 | 71.62 | 71.91 | 71.62 | 71.63 | 94.16 | 0.000 | edge |
| BP fc3 only | bp_fc3_0.001 | 16 | 72.30 | 72.71 | 72.30 | 72.35 | 93.48 | 0.000 | edge |
| DFA | dfa_all_1e-06 | 10 | 65.58 | 65.60 | 65.58 | 65.49 | 91.33 | 0.016 | edge |
| Local losses | local_all_3e-05 | 18 | 70.42 | 70.46 | 70.42 | 70.34 | 92.98 | 0.202 |  |

OCF minus: DFA +6.04 (win); Local losses +1.20 (win); BP (reference) +1.10 (win); Linear probe +3.50 (win)

## bp_strong_s2 (CIFAR-100 source 60.6%, anchor 62.46)

| Method | Arm | Epoch | Acc | Macro P | Macro R | Macro F1 | Macro AUC | conv2 disp. | Edge |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :-: |
| Linear probe | head_1e-4 | 20 | 68.68 | 68.62 | 68.68 | 68.51 | 92.86 | 0.000 |  |
| BP (reference) | bp_conv_0.0003 | 8 | 72.02 | 71.81 | 72.02 | 71.87 | 93.56 | 0.506 |  |
| OCF | ocf_fc3_0.001 | 36 | 72.36 | 73.24 | 72.36 | 72.58 | 94.21 | 0.000 | edge |
| OCF all layers | ocf_all_3e-05 | 28 | 70.76 | 70.53 | 70.76 | 70.52 | 93.56 | 0.286 |  |
| OCF fc3 only | ocf_fc3_0.001 | 36 | 72.36 | 73.24 | 72.36 | 72.58 | 94.21 | 0.000 | edge |
| BP fc3 only | bp_fc3_0.001 | 6 | 73.08 | 73.33 | 73.08 | 73.13 | 93.84 | 0.000 | edge |
| DFA | dfa_all_1e-06 | 16 | 65.92 | 65.68 | 65.92 | 65.72 | 91.68 | 0.022 | edge |
| Local losses | local_all_0.0001 | 12 | 71.30 | 72.16 | 71.30 | 71.55 | 93.26 | 0.374 |  |

OCF minus: DFA +6.44 (win); Local losses +1.06 (win); BP (reference) +0.34 (tie); Linear probe +3.68 (win)

## bp_strong_s3 (CIFAR-100 source 60.9%, anchor 65.20)

| Method | Arm | Epoch | Acc | Macro P | Macro R | Macro F1 | Macro AUC | conv2 disp. | Edge |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :-: |
| Linear probe | head_1e-4 | 22 | 69.06 | 69.17 | 69.06 | 69.06 | 92.65 | 0.000 |  |
| BP (reference) | bp_conv_0.0003 | 8 | 71.26 | 71.70 | 71.26 | 71.38 | 93.16 | 0.489 |  |
| OCF | ocf_fc3_0.001 | 22 | 71.56 | 72.18 | 71.56 | 71.63 | 93.79 | 0.000 | edge |
| OCF all layers | ocf_all_3e-05 | 38 | 69.58 | 69.68 | 69.58 | 69.24 | 93.57 | 0.363 |  |
| OCF fc3 only | ocf_fc3_0.001 | 22 | 71.56 | 72.18 | 71.56 | 71.63 | 93.79 | 0.000 | edge |
| BP fc3 only | bp_fc3_0.001 | 24 | 73.10 | 73.27 | 73.10 | 73.08 | 93.95 | 0.000 | edge |
| DFA | dfa_all_1e-06 | 2 | 66.28 | 66.12 | 66.28 | 66.10 | 91.31 | 0.006 | edge |
| Local losses | local_all_0.0003 | 6 | 71.08 | 71.52 | 71.08 | 70.90 | 93.37 | 0.507 |  |

OCF minus: DFA +5.28 (win); Local losses +0.48 (tie); BP (reference) +0.30 (tie); Linear probe +2.50 (win)

## bp_strong_leaky01_s1 (CIFAR-100 source 61.7%, anchor 63.18)

| Method | Arm | Epoch | Acc | Macro P | Macro R | Macro F1 | Macro AUC | conv2 disp. | Edge |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :-: |
| Linear probe | head_1e-4 | 28 | 68.82 | 68.67 | 68.82 | 68.69 | 92.59 | 0.000 |  |
| BP (reference) | bp_conv_3e-05 | 6 | 71.00 | 71.02 | 71.00 | 70.89 | 93.40 | 0.065 | edge |
| OCF | ocf_fc3_0.001 | 8 | 70.44 | 70.23 | 70.44 | 70.23 | 92.84 | 0.000 | edge |
| OCF all layers | ocf_all_3e-05 | 32 | 68.80 | 69.03 | 68.80 | 68.78 | 93.35 | 0.324 |  |
| OCF fc3 only | ocf_fc3_0.001 | 8 | 70.44 | 70.23 | 70.44 | 70.23 | 92.84 | 0.000 | edge |
| BP fc3 only | bp_fc3_0.001 | 26 | 72.44 | 72.65 | 72.44 | 72.40 | 94.16 | 0.000 | edge |
| DFA | dfa_all_1e-06 | 12 | 65.66 | 65.48 | 65.66 | 65.45 | 91.25 | 0.022 | edge |
| Local losses | local_all_3e-05 | 16 | 70.76 | 70.75 | 70.76 | 70.70 | 93.23 | 0.175 |  |

OCF minus: DFA +4.78 (win); Local losses -0.32 (tie); BP (reference) -0.56 (loss); Linear probe +1.62 (win)

## Strong ReLU backbones pooled (mean Δ, t95 across source seeds)

- OCF − DFA: +5.92 [+4.46, +7.38]
- OCF − Local losses: +0.91 [-0.04, +1.86]
- OCF − BP (reference): +0.58 [-0.54, +1.70]

## C3 reading: SUPPORTED (vs DFA; no loss on any backbone: True; won 8/8)
