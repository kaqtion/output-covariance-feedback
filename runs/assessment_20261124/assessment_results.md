# Held-out assessment results (evaluated once, after locking)

| Target | Backbone | Method | Scoring acc. | Assessment acc. | Macro P | Macro R | Macro F1 | Macro AUC |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| cifar10 | bp_s1 | Linear probe | 44.12 | 46.48 | 45.76 | 46.48 | 45.93 | 82.28 |
| cifar10 | bp_s1 | BP (reference) | 54.16 | 56.28 | 55.93 | 56.28 | 55.91 | 86.66 |
| cifar10 | bp_s1 | OCF | 53.72 | 55.70 | 56.00 | 55.70 | 55.47 | 88.42 |
| cifar10 | bp_s1 | OCF all layers | 53.72 | 55.70 | 56.00 | 55.70 | 55.47 | 88.42 |
| cifar10 | bp_s1 | OCF fc3 only | 52.30 | 54.54 | 54.09 | 54.54 | 53.98 | 85.58 |
| cifar10 | bp_s1 | DFA | 43.88 | 46.22 | 45.55 | 46.22 | 45.41 | 82.35 |
| cifar10 | bp_s1 | Local losses | 58.34 | 58.64 | 58.69 | 58.64 | 58.63 | 88.12 |
| cifar10 | bp_tiny_s1 | Linear probe | 44.28 | 45.72 | 45.25 | 45.72 | 44.94 | 84.74 |
| cifar10 | bp_tiny_s1 | BP (reference) | 51.00 | 53.02 | 53.01 | 53.02 | 52.94 | 85.54 |
| cifar10 | bp_tiny_s1 | OCF | 51.64 | 54.82 | 54.06 | 54.82 | 54.13 | 88.48 |
| cifar10 | bp_tiny_s1 | OCF all layers | 51.64 | 54.82 | 54.06 | 54.82 | 54.13 | 88.48 |
| cifar10 | bp_tiny_s1 | OCF fc3 only | 47.74 | 49.94 | 49.75 | 49.94 | 49.44 | 84.59 |
| cifar10 | bp_tiny_s1 | DFA | 43.88 | 45.30 | 45.63 | 45.30 | 44.42 | 84.38 |
| cifar10 | bp_tiny_s1 | Local losses | 55.64 | 56.30 | 56.29 | 56.30 | 56.25 | 86.58 |
| cifar10 | ebd_s1 | Linear probe | 45.12 | 46.50 | 46.94 | 46.50 | 46.33 | 83.14 |
| cifar10 | ebd_s1 | BP (reference) | 51.76 | 52.70 | 52.13 | 52.70 | 51.97 | 85.63 |
| cifar10 | ebd_s1 | OCF | 52.82 | 54.70 | 53.69 | 54.70 | 53.64 | 88.12 |
| cifar10 | ebd_s1 | OCF all layers | 52.82 | 54.70 | 53.69 | 54.70 | 53.64 | 88.12 |
| cifar10 | ebd_s1 | OCF fc3 only | 46.94 | 49.16 | 49.20 | 49.16 | 49.11 | 83.35 |
| cifar10 | ebd_s1 | DFA | 43.68 | 45.08 | 44.61 | 45.08 | 44.38 | 82.33 |
| cifar10 | ebd_s1 | Local losses | 56.10 | 57.26 | 57.38 | 57.26 | 57.19 | 86.97 |
| cifar10 | bp_leaky01_s1 | Linear probe | 52.92 | 54.50 | 53.90 | 54.50 | 53.96 | 86.88 |
| cifar10 | bp_leaky01_s1 | BP (reference) | 57.32 | 59.44 | 59.53 | 59.44 | 59.36 | 88.53 |
| cifar10 | bp_leaky01_s1 | OCF | 57.70 | 60.06 | 60.74 | 60.06 | 59.90 | 90.46 |
| cifar10 | bp_leaky01_s1 | OCF all layers | 57.70 | 60.06 | 60.74 | 60.06 | 59.90 | 90.46 |
| cifar10 | bp_leaky01_s1 | OCF fc3 only | 53.98 | 55.70 | 55.11 | 55.70 | 55.14 | 86.26 |
| cifar10 | bp_leaky01_s1 | DFA | 52.24 | 53.90 | 53.40 | 53.90 | 52.97 | 86.69 |
| cifar10 | bp_leaky01_s1 | Local losses | 59.28 | 59.74 | 60.07 | 59.74 | 59.61 | 88.34 |
| cifar10 | bp_strong_s1 | Linear probe | 67.46 | 69.98 | 69.66 | 69.98 | 69.66 | 92.50 |
| cifar10 | bp_strong_s1 | BP (reference) | 70.92 | 72.20 | 72.21 | 72.20 | 72.12 | 93.28 |
| cifar10 | bp_strong_s1 | OCF | 70.58 | 71.66 | 71.80 | 71.66 | 71.61 | 93.41 |
| cifar10 | bp_strong_s1 | OCF all layers | 69.06 | 71.40 | 71.35 | 71.40 | 71.29 | 93.80 |
| cifar10 | bp_strong_s1 | OCF fc3 only | 70.58 | 71.66 | 71.80 | 71.66 | 71.61 | 93.41 |
| cifar10 | bp_strong_s1 | DFA | 65.18 | 66.70 | 66.40 | 66.70 | 66.48 | 91.39 |
| cifar10 | bp_strong_s1 | Local losses | 70.68 | 72.12 | 71.91 | 72.12 | 71.96 | 93.13 |
| cifar10 | bp_strong_s2 | Linear probe | 68.94 | 69.68 | 69.42 | 69.68 | 69.46 | 92.76 |
| cifar10 | bp_strong_s2 | BP (reference) | 70.70 | 71.92 | 71.71 | 71.92 | 71.78 | 93.29 |
| cifar10 | bp_strong_s2 | OCF | 71.48 | 72.54 | 72.76 | 72.54 | 72.52 | 93.75 |
| cifar10 | bp_strong_s2 | OCF all layers | 69.78 | 70.08 | 69.78 | 70.08 | 69.85 | 93.49 |
| cifar10 | bp_strong_s2 | OCF fc3 only | 71.48 | 72.54 | 72.76 | 72.54 | 72.52 | 93.75 |
| cifar10 | bp_strong_s2 | DFA | 66.74 | 67.82 | 67.75 | 67.82 | 67.74 | 92.16 |
| cifar10 | bp_strong_s2 | Local losses | 70.20 | 71.40 | 71.47 | 71.40 | 71.27 | 93.00 |
| cifar10 | bp_strong_s3 | Linear probe | 68.38 | 70.42 | 70.02 | 70.42 | 70.15 | 92.65 |
| cifar10 | bp_strong_s3 | BP (reference) | 70.72 | 72.18 | 72.67 | 72.18 | 72.00 | 93.58 |
| cifar10 | bp_strong_s3 | OCF | 70.46 | 71.38 | 71.37 | 71.38 | 71.30 | 93.58 |
| cifar10 | bp_strong_s3 | OCF all layers | 68.34 | 70.00 | 69.67 | 70.00 | 69.72 | 92.91 |
| cifar10 | bp_strong_s3 | OCF fc3 only | 70.46 | 71.38 | 71.37 | 71.38 | 71.30 | 93.58 |
| cifar10 | bp_strong_s3 | DFA | 65.40 | 67.28 | 67.08 | 67.28 | 67.01 | 91.60 |
| cifar10 | bp_strong_s3 | Local losses | 70.62 | 71.68 | 71.54 | 71.68 | 71.35 | 92.87 |
| cifar10 | bp_strong_leaky01_s1 | Linear probe | 69.12 | 69.38 | 68.99 | 69.38 | 69.08 | 92.78 |
| cifar10 | bp_strong_leaky01_s1 | BP (reference) | 70.72 | 72.00 | 72.14 | 72.00 | 71.82 | 93.53 |
| cifar10 | bp_strong_leaky01_s1 | OCF | 70.54 | 71.10 | 70.78 | 71.10 | 70.86 | 93.34 |
| cifar10 | bp_strong_leaky01_s1 | OCF all layers | 67.20 | 68.68 | 68.55 | 68.68 | 68.31 | 93.09 |
| cifar10 | bp_strong_leaky01_s1 | OCF fc3 only | 70.54 | 71.10 | 70.78 | 71.10 | 70.86 | 93.34 |
| cifar10 | bp_strong_leaky01_s1 | DFA | 66.28 | 66.72 | 66.28 | 66.72 | 66.41 | 91.68 |
| cifar10 | bp_strong_leaky01_s1 | Local losses | 70.40 | 70.88 | 70.73 | 70.88 | 70.66 | 93.37 |
| cifar10 | bp_strong_s1 | BP fc3 only | 70.16 | 71.98 | 71.81 | 71.98 | 71.80 | 93.19 |
| cifar10 | bp_strong_s2 | BP fc3 only | 71.58 | 72.22 | 72.34 | 72.22 | 72.25 | 93.37 |
| cifar10 | bp_strong_s3 | BP fc3 only | 72.34 | 72.62 | 72.44 | 72.62 | 72.49 | 93.69 |
| cifar10 | bp_strong_leaky01_s1 | BP fc3 only | 70.80 | 71.20 | 71.19 | 71.20 | 71.15 | 93.38 |
| svhn | bp_s1 | Linear probe | 45.80 | 48.43 | 45.03 | 46.55 | 45.05 | 81.24 |
| svhn | bp_s1 | BP (reference) | 81.74 | 82.61 | 80.81 | 82.35 | 81.43 | 95.80 |
| svhn | bp_s1 | OCF | 78.76 | 79.06 | 77.36 | 77.59 | 77.08 | 95.27 |
| svhn | bp_s1 | OCF all layers | 78.76 | 79.06 | 77.36 | 77.59 | 77.08 | 95.27 |
| svhn | bp_s1 | OCF fc3 only | 71.74 | 71.69 | 69.69 | 70.72 | 69.95 | 92.60 |
| svhn | bp_s1 | DFA | 46.22 | 47.91 | 44.78 | 46.06 | 44.45 | 81.60 |
| svhn | bp_s1 | Local losses | 81.92 | 82.54 | 80.84 | 82.34 | 81.42 | 96.33 |
| svhn | bp_strong_s1 | Linear probe | 69.04 | 68.82 | 67.01 | 67.67 | 66.64 | 91.42 |
| svhn | bp_strong_s1 | BP (reference) | 85.50 | 85.12 | 83.61 | 84.50 | 83.99 | 97.00 |
| svhn | bp_strong_s1 | OCF | 75.22 | 75.58 | 74.75 | 75.10 | 74.32 | 94.73 |
| svhn | bp_strong_s1 | OCF all layers | 75.22 | 75.58 | 74.75 | 75.10 | 74.32 | 94.73 |
| svhn | bp_strong_s1 | OCF fc3 only | 75.50 | 75.33 | 73.28 | 74.41 | 73.67 | 93.94 |
| svhn | bp_strong_s1 | DFA | 67.32 | 67.81 | 65.15 | 66.69 | 65.52 | 90.81 |
| svhn | bp_strong_s1 | Local losses | 84.40 | 84.38 | 82.90 | 83.75 | 83.20 | 96.89 |
| svhn | bp_tiny_s1 | Linear probe | 38.98 | 39.28 | 36.67 | 37.76 | 36.38 | 75.03 |
| svhn | bp_tiny_s1 | BP (reference) | 83.06 | 83.44 | 81.81 | 83.05 | 82.35 | 96.19 |
| svhn | bp_tiny_s1 | OCF | 80.76 | 80.99 | 79.63 | 79.90 | 79.71 | 96.04 |
| svhn | bp_tiny_s1 | OCF all layers | 80.76 | 80.99 | 79.63 | 79.90 | 79.71 | 96.04 |
| svhn | bp_tiny_s1 | OCF fc3 only | 61.42 | 61.89 | 59.31 | 60.50 | 59.71 | 87.96 |
| svhn | bp_tiny_s1 | DFA | 31.04 | 31.85 | 36.84 | 31.95 | 28.18 | 72.86 |
| svhn | bp_tiny_s1 | Local losses | 83.26 | 82.88 | 81.36 | 82.46 | 81.71 | 96.20 |
| svhn | bp_leaky01_s1 | Linear probe | 66.26 | 67.66 | 65.01 | 66.00 | 65.04 | 89.82 |
| svhn | bp_leaky01_s1 | BP (reference) | 85.00 | 85.08 | 83.95 | 84.49 | 84.17 | 96.76 |
| svhn | bp_leaky01_s1 | OCF | 80.50 | 80.67 | 78.91 | 79.81 | 79.26 | 95.93 |
| svhn | bp_leaky01_s1 | OCF all layers | 80.50 | 80.67 | 78.91 | 79.81 | 79.26 | 95.93 |
| svhn | bp_leaky01_s1 | OCF fc3 only | 74.16 | 74.65 | 72.39 | 74.16 | 73.01 | 92.95 |
| svhn | bp_leaky01_s1 | DFA | 31.62 | 28.88 | 55.12 | 31.59 | 29.27 | 81.73 |
| svhn | bp_leaky01_s1 | Local losses | 82.80 | 83.48 | 82.24 | 83.24 | 82.67 | 96.11 |
| svhn | bp_strong_leaky01_s1 | Linear probe | 70.18 | 71.64 | 69.26 | 70.69 | 69.45 | 92.53 |
| svhn | bp_strong_leaky01_s1 | BP (reference) | 85.12 | 85.39 | 83.83 | 84.86 | 84.29 | 97.05 |
| svhn | bp_strong_leaky01_s1 | OCF | 77.54 | 78.30 | 76.23 | 77.23 | 76.62 | 94.50 |
| svhn | bp_strong_leaky01_s1 | OCF all layers | 75.84 | 77.00 | 76.25 | 75.87 | 75.54 | 94.52 |
| svhn | bp_strong_leaky01_s1 | OCF fc3 only | 77.54 | 78.30 | 76.23 | 77.23 | 76.62 | 94.50 |
| svhn | bp_strong_leaky01_s1 | DFA | 68.74 | 70.69 | 68.03 | 69.30 | 68.35 | 91.96 |
| svhn | bp_strong_leaky01_s1 | Local losses | 84.86 | 85.08 | 83.47 | 84.86 | 84.03 | 97.02 |
