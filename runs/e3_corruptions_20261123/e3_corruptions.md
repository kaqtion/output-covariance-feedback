# E3 corruption robustness (scoring half; selected E2b checkpoints)

Brightness is an additive shift, not CIFAR-10-C's HSV shift.

## bp_s1

| Method | Clean | Mean corrupted | Drop (pts) | gaussian_noise | gaussian_blur | contrast | brightness_additive | jpeg |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Linear probe | 44.12 | 41.33 | 2.79 | 43.67 | 42.25 | 36.54 | 39.99 | 44.18 |
| BP (reference) | 54.16 | 50.30 | 3.86 | 53.22 | 51.82 | 44.84 | 48.11 | 53.52 |
| OCF | 53.72 | 50.07 | 3.65 | 52.32 | 50.47 | 45.45 | 48.71 | 53.38 |
| DFA | 43.88 | 41.64 | 2.24 | 43.36 | 42.74 | 37.26 | 40.66 | 44.16 |
| Local losses | 58.34 | 53.84 | 4.50 | 56.78 | 53.54 | 47.82 | 53.51 | 57.56 |

BP drop − OCF drop: +0.21 (no difference)

## bp_tiny_s1

| Method | Clean | Mean corrupted | Drop (pts) | gaussian_noise | gaussian_blur | contrast | brightness_additive | jpeg |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Linear probe | 44.28 | 40.66 | 3.62 | 42.72 | 43.61 | 35.54 | 37.36 | 44.08 |
| BP (reference) | 51.00 | 46.24 | 4.76 | 48.94 | 48.28 | 40.38 | 43.41 | 50.18 |
| OCF | 51.64 | 46.90 | 4.74 | 46.04 | 48.78 | 41.78 | 46.46 | 51.43 |
| DFA | 43.88 | 40.55 | 3.33 | 42.30 | 43.22 | 35.56 | 37.83 | 43.86 |
| Local losses | 55.64 | 50.30 | 5.34 | 52.72 | 50.58 | 44.64 | 49.11 | 54.47 |

BP drop − OCF drop: +0.02 (no difference)

## ebd_s1

| Method | Clean | Mean corrupted | Drop (pts) | gaussian_noise | gaussian_blur | contrast | brightness_additive | jpeg |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Linear probe | 45.12 | 41.35 | 3.77 | 44.71 | 43.98 | 34.72 | 38.42 | 44.90 |
| BP (reference) | 51.76 | 47.51 | 4.25 | 50.39 | 49.55 | 40.66 | 45.50 | 51.46 |
| OCF | 52.82 | 48.75 | 4.07 | 49.53 | 49.75 | 43.10 | 48.49 | 52.88 |
| DFA | 43.68 | 40.51 | 3.17 | 43.42 | 43.12 | 34.52 | 37.72 | 43.79 |
| Local losses | 56.10 | 51.33 | 4.77 | 53.19 | 51.26 | 45.72 | 50.76 | 55.73 |

BP drop − OCF drop: +0.18 (no difference)

## bp_leaky01_s1

| Method | Clean | Mean corrupted | Drop (pts) | gaussian_noise | gaussian_blur | contrast | brightness_additive | jpeg |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Linear probe | 52.92 | 49.30 | 3.62 | 51.26 | 49.92 | 44.30 | 48.25 | 52.75 |
| BP (reference) | 57.32 | 53.31 | 4.01 | 55.80 | 53.22 | 47.76 | 52.76 | 57.04 |
| OCF | 57.70 | 52.72 | 4.98 | 54.69 | 51.31 | 46.85 | 54.25 | 56.50 |
| DFA | 52.24 | 48.56 | 3.68 | 50.41 | 48.95 | 43.71 | 47.68 | 52.05 |
| Local losses | 59.28 | 54.29 | 4.99 | 56.47 | 53.68 | 49.13 | 54.00 | 58.16 |

BP drop − OCF drop: -0.97 (OCF less robust)

## bp_strong_s1

| Method | Clean | Mean corrupted | Drop (pts) | gaussian_noise | gaussian_blur | contrast | brightness_additive | jpeg |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Linear probe | 67.46 | 51.93 | 15.53 | 41.20 | 50.80 | 42.25 | 62.70 | 62.70 |
| BP (reference) | 70.92 | 54.22 | 16.70 | 46.58 | 50.58 | 41.85 | 66.74 | 65.33 |
| OCF | 70.58 | 54.25 | 16.33 | 44.31 | 52.51 | 43.12 | 66.16 | 65.17 |
| DFA | 65.18 | 49.23 | 15.95 | 39.90 | 46.86 | 39.94 | 59.38 | 60.07 |
| Local losses | 70.68 | 54.08 | 16.60 | 45.83 | 51.81 | 41.93 | 65.46 | 65.38 |

BP drop − OCF drop: +0.38 (no difference)

## bp_strong_s2

| Method | Clean | Mean corrupted | Drop (pts) | gaussian_noise | gaussian_blur | contrast | brightness_additive | jpeg |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Linear probe | 68.94 | 52.89 | 16.05 | 42.67 | 50.60 | 42.48 | 64.93 | 63.76 |
| BP (reference) | 70.70 | 55.40 | 15.30 | 47.73 | 52.80 | 44.65 | 66.93 | 64.89 |
| OCF | 71.48 | 55.05 | 16.43 | 44.49 | 52.70 | 44.50 | 67.65 | 65.92 |
| DFA | 66.74 | 51.05 | 15.69 | 41.81 | 48.05 | 41.41 | 62.20 | 61.78 |
| Local losses | 70.20 | 54.84 | 15.36 | 44.77 | 53.78 | 43.77 | 66.44 | 65.44 |

BP drop − OCF drop: -1.13 (OCF less robust)

## bp_strong_s3

| Method | Clean | Mean corrupted | Drop (pts) | gaussian_noise | gaussian_blur | contrast | brightness_additive | jpeg |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Linear probe | 68.38 | 52.83 | 15.55 | 43.83 | 51.32 | 42.39 | 64.08 | 62.54 |
| BP (reference) | 70.72 | 54.94 | 15.78 | 46.66 | 51.86 | 43.87 | 67.31 | 65.00 |
| OCF | 70.46 | 54.56 | 15.90 | 45.99 | 52.11 | 43.88 | 65.95 | 64.89 |
| DFA | 65.40 | 49.48 | 15.92 | 39.42 | 48.20 | 39.77 | 60.47 | 59.56 |
| Local losses | 70.62 | 55.26 | 15.36 | 45.94 | 55.39 | 42.84 | 66.66 | 65.45 |

BP drop − OCF drop: -0.12 (no difference)

## bp_strong_leaky01_s1

| Method | Clean | Mean corrupted | Drop (pts) | gaussian_noise | gaussian_blur | contrast | brightness_additive | jpeg |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Linear probe | 69.12 | 54.04 | 15.08 | 46.63 | 50.66 | 43.28 | 65.18 | 64.42 |
| BP (reference) | 70.72 | 54.87 | 15.85 | 46.98 | 52.20 | 42.48 | 66.96 | 65.72 |
| OCF | 70.54 | 55.67 | 14.87 | 49.75 | 52.64 | 43.60 | 66.66 | 65.71 |
| DFA | 66.28 | 50.78 | 15.50 | 43.16 | 48.54 | 40.55 | 60.64 | 61.02 |
| Local losses | 70.40 | 55.38 | 15.02 | 49.64 | 51.90 | 43.37 | 66.54 | 65.43 |

BP drop − OCF drop: +0.99 (OCF more robust)

## C7 reading: NOT SUPPORTED (OCF more robust on 1/8 backbones)
