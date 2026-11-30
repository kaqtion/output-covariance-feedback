# E2b summary (scoring half, selection on stopping half)

## bp_tiny_s1 (CIFAR-100 source 14.9%, anchor 46.50)

| Method | Arm | Epoch | Acc | Macro P | Macro R | Macro F1 | Macro AUC | conv2 disp. | Edge |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :-: |
| Linear probe | head_1e-4 | 38 | 46.82 | 46.23 | 46.82 | 45.77 | 85.44 | 0.000 |  |
| BP (reference) | bp_conv_0.0003 | 8 | 64.14 | 64.12 | 64.14 | 63.75 | 90.67 | 3.148 |  |
| OCF | ocf_all_3e-05 | 40 | 62.32 | 61.73 | 62.32 | 61.52 | 92.55 | 1.267 |  |
| OCF all layers | ocf_all_3e-05 | 40 | 62.32 | 61.73 | 62.32 | 61.52 | 92.55 | 1.267 |  |
| OCF fc3 only | ocf_fc3_0.0001 | 28 | 56.10 | 55.60 | 56.10 | 55.55 | 87.65 | 0.000 |  |
| DFA | dfa_all_1e-06 | 2 | 42.00 | 46.18 | 42.00 | 40.29 | 82.99 | 0.062 | edge |
| Local losses | local_all_0.0001 | 34 | 66.74 | 67.53 | 66.74 | 66.95 | 91.14 | 3.509 |  |

OCF minus: DFA +20.32 (win); Local losses -4.42 (loss); BP (reference) -1.82 (loss); Linear probe +15.50 (win)

## bp_strong_s1 (CIFAR-100 source 61.0%, anchor 67.76)

| Method | Arm | Epoch | Acc | Macro P | Macro R | Macro F1 | Macro AUC | conv2 disp. | Edge |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :-: |
| Linear probe | head_1e-4 | 28 | 73.38 | 73.44 | 73.38 | 73.14 | 94.71 | 0.000 |  |
| BP (reference) | bp_conv_0.0001 | 12 | 79.96 | 80.28 | 79.96 | 80.05 | 96.29 | 0.577 |  |
| OCF | ocf_fc3_0.0001 | 12 | 77.94 | 77.81 | 77.94 | 77.80 | 96.04 | 0.000 |  |
| OCF all layers | ocf_all_1e-05 | 32 | 73.62 | 73.51 | 73.62 | 73.50 | 95.10 | 0.345 |  |
| OCF fc3 only | ocf_fc3_0.0001 | 12 | 77.94 | 77.81 | 77.94 | 77.80 | 96.04 | 0.000 |  |
| DFA | dfa_all_1e-06 | 10 | 70.12 | 69.76 | 70.12 | 69.81 | 93.50 | 0.036 | edge |
| Local losses | local_all_3e-05 | 32 | 78.22 | 78.41 | 78.22 | 78.22 | 95.83 | 0.637 |  |

OCF minus: DFA +7.82 (win); Local losses -0.28 (tie); BP (reference) -2.02 (loss); Linear probe +4.56 (win)

## Strong ReLU backbones pooled (mean Δ, t95 across source seeds)

- OCF − DFA: +7.82
- OCF − Local losses: -0.28
- OCF − BP (reference): -2.02

## C3 reading: SUPPORTED (vs DFA; no loss on any backbone: True; won 2/2)
