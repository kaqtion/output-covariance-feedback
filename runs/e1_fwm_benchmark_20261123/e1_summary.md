# E1: FWM's fully connected benchmark (scoring half; selection on stopping half; mean over target seeds)

## CIFAR-100 → cifar10

| Method | Acc | Macro P | Macro R | Macro F1 | Macro AUC | Selected arms |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| head | 54.46 | 54.23 | 54.46 | 54.19 | 87.46 | head_sgd_0.003, head_adam_0.0001, head_sgd_0.003 |
| bp | 56.85 | 57.12 | 56.85 | 56.94 | 88.15 | bp_sgd_0.03, bp_sgd_0.1, bp_sgd_0.1 |
| dfa | 54.08 | 53.85 | 54.08 | 53.84 | 87.07 | dfa_sgd_0.003, dfa_sgd_0.01, dfa_sgd_0.003 |
| fwm | 47.12 | 47.43 | 47.12 | 47.10 | 74.72 | fwm_adam_0.0001, fwm_adam_3e-05, fwm_adam_3e-05 |
| ocf | 52.97 | 52.76 | 52.97 | 52.75 | 86.74 | ocf_adam_1e-05, ocf_adam_3e-05, ocf_adam_3e-05 |

OCF minus: fwm +5.85 [+4.50, +7.19] (win); dfa -1.11 [-1.56, -0.66] (loss); bp -3.88 [-5.39, -2.37] (loss); head -1.49 [-2.34, -0.65] (loss)

## CIFAR-100 → svhn

| Method | Acc | Macro P | Macro R | Macro F1 | Macro AUC | Selected arms |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| head | 48.72 | 48.36 | 48.72 | 47.90 | 81.22 | head_adam_0.001, head_sgd_0.03, head_adam_0.001 |
| bp | 80.46 | 80.59 | 80.46 | 80.44 | 94.43 | bp_adam_0.0001, bp_adam_0.0001, bp_sgd_0.1 |
| dfa | 77.47 | 78.04 | 77.47 | 77.51 | 93.25 | dfa_adam_0.0001, dfa_adam_0.0001, dfa_adam_0.0001 |
| fwm | 76.81 | 77.14 | 76.81 | 76.82 | 89.03 | fwm_adam_3e-05, fwm_adam_3e-05, fwm_adam_0.0001 |
| ocf | 77.13 | 77.40 | 77.13 | 77.16 | 94.16 | ocf_adam_0.0001, ocf_adam_0.0003, ocf_adam_0.0003 |

OCF minus: fwm +0.33 [-2.76, +3.41] (tie); dfa -0.34 [-3.41, +2.73] (tie); bp -3.33 [-5.65, -1.00] (loss); head +28.41 [+25.08, +31.75] (win)

