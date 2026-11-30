# Held-out assessment results (evaluated once, after locking)

| Target | Backbone | Method | Scoring acc. | Assessment acc. | Macro P | Macro R | Macro F1 | Macro AUC |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| cifar10 | bp_s1 | Linear probe | 44.12 | 46.48 | 45.76 | 46.48 | 45.93 | 82.28 |
| cifar10 | bp_s1 | BP (reference) | 54.16 | 56.28 | 55.93 | 56.28 | 55.91 | 86.66 |
| cifar10 | bp_s1 | OCF | 53.72 | 55.70 | 56.00 | 55.70 | 55.47 | 88.42 |
| cifar10 | bp_s1 | OCF all layers | 53.72 | 55.70 | 56.00 | 55.70 | 55.47 | 88.42 |
| cifar10 | bp_s1 | OCF fc3 only | 52.30 | 54.54 | 54.09 | 54.54 | 53.98 | 85.58 |
| cifar10 | bp_s1 | DFA | 43.94 | 46.54 | 45.79 | 46.54 | 45.84 | 82.30 |
| cifar10 | bp_s1 | Local losses | 58.34 | 58.64 | 58.69 | 58.64 | 58.63 | 88.12 |
| cifar10 | bp_tiny_s1 | Linear probe | 44.28 | 45.72 | 45.25 | 45.72 | 44.94 | 84.74 |
| cifar10 | bp_tiny_s1 | BP (reference) | 51.00 | 53.02 | 53.01 | 53.02 | 52.94 | 85.54 |
| cifar10 | bp_tiny_s1 | OCF | 51.64 | 54.82 | 54.06 | 54.82 | 54.13 | 88.48 |
| cifar10 | bp_tiny_s1 | OCF all layers | 51.64 | 54.82 | 54.06 | 54.82 | 54.13 | 88.48 |
| cifar10 | bp_tiny_s1 | OCF fc3 only | 47.74 | 49.94 | 49.75 | 49.94 | 49.44 | 84.59 |
| cifar10 | bp_tiny_s1 | DFA | 43.88 | 45.86 | 45.75 | 45.86 | 44.98 | 84.61 |
| cifar10 | bp_tiny_s1 | Local losses | 55.64 | 56.30 | 56.29 | 56.30 | 56.25 | 86.58 |
| cifar10 | ebd_s1 | Linear probe | 45.12 | 46.50 | 46.94 | 46.50 | 46.33 | 83.14 |
| cifar10 | ebd_s1 | BP (reference) | 51.76 | 52.70 | 52.13 | 52.70 | 51.97 | 85.63 |
| cifar10 | ebd_s1 | OCF | 52.82 | 54.70 | 53.69 | 54.70 | 53.64 | 88.12 |
| cifar10 | ebd_s1 | OCF all layers | 52.82 | 54.70 | 53.69 | 54.70 | 53.64 | 88.12 |
| cifar10 | ebd_s1 | OCF fc3 only | 46.94 | 49.16 | 49.20 | 49.16 | 49.11 | 83.35 |
| cifar10 | ebd_s1 | DFA | 43.86 | 45.44 | 44.79 | 45.44 | 44.65 | 82.31 |
| cifar10 | ebd_s1 | Local losses | 56.10 | 57.26 | 57.38 | 57.26 | 57.19 | 86.97 |
| cifar10 | bp_leaky01_s1 | Linear probe | 52.92 | 54.50 | 53.90 | 54.50 | 53.96 | 86.88 |
| cifar10 | bp_leaky01_s1 | BP (reference) | 57.32 | 59.44 | 59.53 | 59.44 | 59.36 | 88.53 |
| cifar10 | bp_leaky01_s1 | OCF | 57.70 | 60.06 | 60.74 | 60.06 | 59.90 | 90.46 |
| cifar10 | bp_leaky01_s1 | OCF all layers | 57.70 | 60.06 | 60.74 | 60.06 | 59.90 | 90.46 |
| cifar10 | bp_leaky01_s1 | OCF fc3 only | 55.10 | 56.74 | 56.38 | 56.74 | 56.31 | 87.44 |
| cifar10 | bp_leaky01_s1 | DFA | 52.44 | 54.20 | 53.51 | 54.20 | 53.25 | 86.76 |
| cifar10 | bp_leaky01_s1 | Local losses | 59.28 | 59.74 | 60.07 | 59.74 | 59.61 | 88.34 |
| cifar10 | bp_strong_s1 | Linear probe | 67.46 | 69.98 | 69.66 | 69.98 | 69.66 | 92.50 |
| cifar10 | bp_strong_s1 | BP (reference) | 70.92 | 72.20 | 72.21 | 72.20 | 72.12 | 93.28 |
| cifar10 | bp_strong_s1 | OCF | 70.94 | 72.88 | 73.13 | 72.88 | 72.94 | 94.49 |
| cifar10 | bp_strong_s1 | OCF all layers | 69.06 | 71.40 | 71.35 | 71.40 | 71.29 | 93.80 |
| cifar10 | bp_strong_s1 | OCF fc3 only | 70.94 | 72.88 | 73.13 | 72.88 | 72.94 | 94.49 |
| cifar10 | bp_strong_s1 | BP fc3 only | 71.24 | 72.98 | 73.04 | 72.98 | 72.95 | 94.00 |
| cifar10 | bp_strong_s1 | DFA | 65.14 | 66.68 | 66.38 | 66.68 | 66.45 | 91.39 |
| cifar10 | bp_strong_s1 | Local losses | 70.68 | 72.12 | 71.91 | 72.12 | 71.96 | 93.13 |
| cifar10 | bp_strong_s2 | Linear probe | 68.94 | 69.68 | 69.42 | 69.68 | 69.46 | 92.76 |
| cifar10 | bp_strong_s2 | BP (reference) | 70.70 | 71.92 | 71.71 | 71.92 | 71.78 | 93.29 |
| cifar10 | bp_strong_s2 | OCF | 71.12 | 72.10 | 72.71 | 72.10 | 72.30 | 94.37 |
| cifar10 | bp_strong_s2 | OCF all layers | 69.78 | 70.08 | 69.78 | 70.08 | 69.85 | 93.49 |
| cifar10 | bp_strong_s2 | OCF fc3 only | 71.12 | 72.10 | 72.71 | 72.10 | 72.30 | 94.37 |
| cifar10 | bp_strong_s2 | BP fc3 only | 72.06 | 72.30 | 72.48 | 72.30 | 72.14 | 93.86 |
| cifar10 | bp_strong_s2 | DFA | 66.72 | 67.90 | 67.82 | 67.90 | 67.82 | 92.17 |
| cifar10 | bp_strong_s2 | Local losses | 70.20 | 71.40 | 71.47 | 71.40 | 71.27 | 93.00 |
| cifar10 | bp_strong_s3 | Linear probe | 68.38 | 70.42 | 70.02 | 70.42 | 70.15 | 92.65 |
| cifar10 | bp_strong_s3 | BP (reference) | 70.72 | 72.18 | 72.67 | 72.18 | 72.00 | 93.58 |
| cifar10 | bp_strong_s3 | OCF | 71.28 | 71.96 | 72.18 | 71.96 | 71.92 | 94.41 |
| cifar10 | bp_strong_s3 | OCF all layers | 68.34 | 70.00 | 69.67 | 70.00 | 69.72 | 92.91 |
| cifar10 | bp_strong_s3 | OCF fc3 only | 71.28 | 71.96 | 72.18 | 71.96 | 71.92 | 94.41 |
| cifar10 | bp_strong_s3 | BP fc3 only | 72.28 | 72.72 | 72.48 | 72.72 | 72.56 | 93.76 |
| cifar10 | bp_strong_s3 | DFA | 65.38 | 67.24 | 67.03 | 67.24 | 66.95 | 91.61 |
| cifar10 | bp_strong_s3 | Local losses | 70.62 | 71.68 | 71.54 | 71.68 | 71.35 | 92.87 |
| cifar10 | bp_strong_leaky01_s1 | Linear probe | 69.12 | 69.38 | 68.99 | 69.38 | 69.08 | 92.78 |
| cifar10 | bp_strong_leaky01_s1 | BP (reference) | 70.72 | 72.00 | 72.14 | 72.00 | 71.82 | 93.53 |
| cifar10 | bp_strong_leaky01_s1 | OCF | 70.54 | 71.10 | 70.78 | 71.10 | 70.86 | 93.34 |
| cifar10 | bp_strong_leaky01_s1 | OCF all layers | 67.20 | 68.68 | 68.55 | 68.68 | 68.31 | 93.09 |
| cifar10 | bp_strong_leaky01_s1 | OCF fc3 only | 70.54 | 71.10 | 70.78 | 71.10 | 70.86 | 93.34 |
| cifar10 | bp_strong_leaky01_s1 | BP fc3 only | 71.50 | 71.52 | 71.69 | 71.52 | 71.46 | 93.94 |
| cifar10 | bp_strong_leaky01_s1 | DFA | 66.24 | 66.78 | 66.33 | 66.78 | 66.47 | 91.68 |
| cifar10 | bp_strong_leaky01_s1 | Local losses | 70.40 | 70.88 | 70.73 | 70.88 | 70.66 | 93.37 |
| cifar10 | bp_tiny_s1 | Linear probe | 46.82 | 49.56 | 49.21 | 49.56 | 48.79 | 86.19 |
| cifar10 | bp_tiny_s1 | BP (reference) | 64.14 | 64.78 | 64.82 | 64.78 | 64.37 | 91.20 |
| cifar10 | bp_tiny_s1 | OCF | 62.32 | 64.66 | 64.16 | 64.66 | 63.92 | 93.00 |
| cifar10 | bp_tiny_s1 | OCF all layers | 62.32 | 64.66 | 64.16 | 64.66 | 63.92 | 93.00 |
| cifar10 | bp_tiny_s1 | OCF fc3 only | 56.10 | 55.88 | 55.60 | 55.88 | 55.37 | 87.93 |
| cifar10 | bp_tiny_s1 | DFA | 42.00 | 44.14 | 48.49 | 44.14 | 42.59 | 83.86 |
| cifar10 | bp_tiny_s1 | Local losses | 66.74 | 66.46 | 67.09 | 66.46 | 66.67 | 91.28 |
| cifar10 | bp_strong_s1 | Linear probe | 73.38 | 74.28 | 74.23 | 74.28 | 74.08 | 95.00 |
| cifar10 | bp_strong_s1 | BP (reference) | 79.96 | 79.98 | 80.23 | 79.98 | 80.05 | 96.29 |
| cifar10 | bp_strong_s1 | OCF | 77.94 | 78.12 | 77.95 | 78.12 | 77.96 | 95.94 |
| cifar10 | bp_strong_s1 | OCF all layers | 73.62 | 75.46 | 75.41 | 75.46 | 75.40 | 95.43 |
| cifar10 | bp_strong_s1 | OCF fc3 only | 77.94 | 78.12 | 77.95 | 78.12 | 77.96 | 95.94 |
| cifar10 | bp_strong_s1 | DFA | 70.12 | 71.82 | 71.50 | 71.82 | 71.53 | 93.68 |
| cifar10 | bp_strong_s1 | Local losses | 78.22 | 79.84 | 79.86 | 79.84 | 79.78 | 96.20 |
| cifar10 | bp_s1 | Linear probe | 44.50 | 45.74 | 45.08 | 45.74 | 45.24 | 82.50 |
| cifar10 | bp_s1 | BP (reference) | 54.46 | 55.50 | 55.33 | 55.50 | 55.34 | 86.66 |
| cifar10 | bp_s1 | OCF | 51.02 | 54.32 | 53.91 | 54.32 | 53.61 | 86.07 |
| cifar10 | bp_s1 | OCF all layers | 50.90 | 52.88 | 52.14 | 52.88 | 52.24 | 85.23 |
| cifar10 | bp_s1 | OCF fc3 only | 51.02 | 54.32 | 53.91 | 54.32 | 53.61 | 86.07 |
| cifar10 | bp_s1 | DFA | 43.96 | 45.34 | 44.81 | 45.34 | 44.32 | 82.62 |
| cifar10 | bp_s1 | Local losses | 57.62 | 58.64 | 58.71 | 58.64 | 58.51 | 87.81 |
| cifar10 | bp_tiny_s1 | Linear probe | 43.84 | 46.16 | 45.69 | 46.16 | 45.38 | 84.39 |
| cifar10 | bp_tiny_s1 | BP (reference) | 50.48 | 52.22 | 52.05 | 52.22 | 52.02 | 84.58 |
| cifar10 | bp_tiny_s1 | OCF | 52.80 | 53.54 | 53.28 | 53.54 | 53.24 | 88.03 |
| cifar10 | bp_tiny_s1 | OCF all layers | 52.80 | 53.54 | 53.28 | 53.54 | 53.24 | 88.03 |
| cifar10 | bp_tiny_s1 | OCF fc3 only | 48.78 | 49.54 | 48.87 | 49.54 | 48.93 | 84.43 |
| cifar10 | bp_tiny_s1 | DFA | 43.80 | 45.86 | 45.33 | 45.86 | 45.05 | 84.21 |
| cifar10 | bp_tiny_s1 | Local losses | 54.22 | 54.00 | 53.68 | 54.00 | 53.60 | 85.45 |
| cifar10 | ebd_s1 | Linear probe | 45.40 | 46.64 | 46.09 | 46.64 | 46.10 | 82.63 |
| cifar10 | ebd_s1 | BP (reference) | 51.66 | 53.14 | 52.66 | 53.14 | 52.86 | 85.03 |
| cifar10 | ebd_s1 | OCF | 52.44 | 53.46 | 54.01 | 53.46 | 52.54 | 87.80 |
| cifar10 | ebd_s1 | OCF all layers | 52.44 | 53.46 | 54.01 | 53.46 | 52.54 | 87.80 |
| cifar10 | ebd_s1 | OCF fc3 only | 46.86 | 47.26 | 47.67 | 47.26 | 47.23 | 83.02 |
| cifar10 | ebd_s1 | DFA | 43.26 | 43.82 | 43.03 | 43.82 | 43.11 | 81.01 |
| cifar10 | ebd_s1 | Local losses | 54.58 | 57.82 | 57.66 | 57.82 | 57.49 | 86.93 |
| cifar10 | bp_leaky01_s1 | Linear probe | 53.42 | 54.74 | 54.14 | 54.74 | 54.27 | 86.91 |
| cifar10 | bp_leaky01_s1 | BP (reference) | 58.58 | 60.16 | 60.44 | 60.16 | 60.23 | 88.82 |
| cifar10 | bp_leaky01_s1 | OCF | 56.52 | 58.66 | 58.61 | 58.66 | 58.08 | 89.85 |
| cifar10 | bp_leaky01_s1 | OCF all layers | 56.52 | 58.66 | 58.61 | 58.66 | 58.08 | 89.85 |
| cifar10 | bp_leaky01_s1 | OCF fc3 only | 54.52 | 56.60 | 56.51 | 56.60 | 56.25 | 87.43 |
| cifar10 | bp_leaky01_s1 | DFA | 53.24 | 54.36 | 53.54 | 54.36 | 53.55 | 86.68 |
| cifar10 | bp_leaky01_s1 | Local losses | 57.78 | 58.80 | 58.96 | 58.80 | 58.71 | 88.34 |
| cifar10 | bp_strong_s1 | Linear probe | 68.12 | 68.94 | 68.84 | 68.94 | 68.84 | 92.66 |
| cifar10 | bp_strong_s1 | BP (reference) | 70.52 | 71.58 | 71.76 | 71.58 | 71.58 | 93.38 |
| cifar10 | bp_strong_s1 | OCF | 71.62 | 71.88 | 72.23 | 71.88 | 71.86 | 94.14 |
| cifar10 | bp_strong_s1 | OCF all layers | 69.84 | 70.82 | 71.11 | 70.82 | 70.84 | 93.86 |
| cifar10 | bp_strong_s1 | OCF fc3 only | 71.62 | 71.88 | 72.23 | 71.88 | 71.86 | 94.14 |
| cifar10 | bp_strong_s1 | BP fc3 only | 72.30 | 71.30 | 71.69 | 71.30 | 71.39 | 93.81 |
| cifar10 | bp_strong_s1 | DFA | 65.58 | 66.68 | 66.65 | 66.68 | 66.59 | 91.77 |
| cifar10 | bp_strong_s1 | Local losses | 70.42 | 71.30 | 71.47 | 71.30 | 71.34 | 93.16 |
| cifar10 | bp_strong_s2 | Linear probe | 68.68 | 68.84 | 68.73 | 68.84 | 68.69 | 92.71 |
| cifar10 | bp_strong_s2 | BP (reference) | 72.02 | 71.94 | 71.66 | 71.94 | 71.77 | 93.25 |
| cifar10 | bp_strong_s2 | OCF | 72.36 | 72.24 | 72.96 | 72.24 | 72.42 | 94.11 |
| cifar10 | bp_strong_s2 | OCF all layers | 70.76 | 70.42 | 70.13 | 70.42 | 70.13 | 93.75 |
| cifar10 | bp_strong_s2 | OCF fc3 only | 72.36 | 72.24 | 72.96 | 72.24 | 72.42 | 94.11 |
| cifar10 | bp_strong_s2 | BP fc3 only | 73.08 | 71.88 | 72.19 | 71.88 | 71.95 | 93.69 |
| cifar10 | bp_strong_s2 | DFA | 65.92 | 66.74 | 66.62 | 66.74 | 66.63 | 91.76 |
| cifar10 | bp_strong_s2 | Local losses | 71.30 | 70.44 | 70.84 | 70.44 | 70.54 | 93.07 |
| cifar10 | bp_strong_s3 | Linear probe | 69.06 | 69.76 | 69.75 | 69.76 | 69.70 | 92.60 |
| cifar10 | bp_strong_s3 | BP (reference) | 71.26 | 71.66 | 71.97 | 71.66 | 71.74 | 93.19 |
| cifar10 | bp_strong_s3 | OCF | 71.56 | 72.16 | 72.87 | 72.16 | 72.27 | 94.01 |
| cifar10 | bp_strong_s3 | OCF all layers | 69.58 | 70.12 | 70.11 | 70.12 | 69.68 | 93.74 |
| cifar10 | bp_strong_s3 | OCF fc3 only | 71.56 | 72.16 | 72.87 | 72.16 | 72.27 | 94.01 |
| cifar10 | bp_strong_s3 | BP fc3 only | 73.10 | 72.82 | 72.90 | 72.82 | 72.77 | 93.59 |
| cifar10 | bp_strong_s3 | DFA | 66.28 | 66.18 | 65.93 | 66.18 | 65.96 | 91.22 |
| cifar10 | bp_strong_s3 | Local losses | 71.08 | 71.88 | 72.24 | 71.88 | 71.55 | 93.62 |
| cifar10 | bp_strong_leaky01_s1 | Linear probe | 68.82 | 69.44 | 69.12 | 69.44 | 69.18 | 92.80 |
| cifar10 | bp_strong_leaky01_s1 | BP (reference) | 71.00 | 71.64 | 71.73 | 71.64 | 71.49 | 93.33 |
| cifar10 | bp_strong_leaky01_s1 | OCF | 70.44 | 70.16 | 69.93 | 70.16 | 69.92 | 93.23 |
| cifar10 | bp_strong_leaky01_s1 | OCF all layers | 68.80 | 69.78 | 69.89 | 69.78 | 69.76 | 93.49 |
| cifar10 | bp_strong_leaky01_s1 | OCF fc3 only | 70.44 | 70.16 | 69.93 | 70.16 | 69.92 | 93.23 |
| cifar10 | bp_strong_leaky01_s1 | BP fc3 only | 72.44 | 72.00 | 72.16 | 72.00 | 71.93 | 94.45 |
| cifar10 | bp_strong_leaky01_s1 | DFA | 65.66 | 66.42 | 66.07 | 66.42 | 66.15 | 91.55 |
| cifar10 | bp_strong_leaky01_s1 | Local losses | 70.76 | 71.18 | 71.04 | 71.18 | 71.03 | 93.15 |
| svhn | bp_s1 | Linear probe | 45.80 | 48.43 | 45.03 | 46.55 | 45.05 | 81.24 |
| svhn | bp_s1 | BP (reference) | 81.74 | 82.61 | 80.81 | 82.35 | 81.43 | 95.80 |
| svhn | bp_s1 | OCF | 78.76 | 79.06 | 77.36 | 77.59 | 77.08 | 95.27 |
| svhn | bp_s1 | OCF all layers | 78.76 | 79.06 | 77.36 | 77.59 | 77.08 | 95.27 |
| svhn | bp_s1 | OCF fc3 only | 71.74 | 71.69 | 69.69 | 70.72 | 69.95 | 92.60 |
| svhn | bp_s1 | DFA | 46.26 | 47.91 | 45.04 | 46.24 | 44.50 | 81.61 |
| svhn | bp_s1 | Local losses | 82.68 | 81.98 | 80.31 | 81.93 | 80.89 | 96.26 |
| svhn | bp_strong_s1 | Linear probe | 69.04 | 68.82 | 67.01 | 67.67 | 66.64 | 91.42 |
| svhn | bp_strong_s1 | BP (reference) | 85.50 | 85.12 | 83.61 | 84.50 | 83.99 | 97.00 |
| svhn | bp_strong_s1 | OCF | 75.22 | 75.58 | 74.75 | 75.10 | 74.32 | 94.73 |
| svhn | bp_strong_s1 | OCF all layers | 75.22 | 75.58 | 74.75 | 75.10 | 74.32 | 94.73 |
| svhn | bp_strong_s1 | OCF fc3 only | 76.50 | 75.91 | 73.91 | 75.53 | 74.38 | 94.71 |
| svhn | bp_strong_s1 | DFA | 67.08 | 67.83 | 65.21 | 66.75 | 65.54 | 90.78 |
| svhn | bp_strong_s1 | Local losses | 84.58 | 85.68 | 84.40 | 85.46 | 84.85 | 97.42 |
| svhn | bp_tiny_s1 | Linear probe | 38.98 | 39.28 | 36.67 | 37.76 | 36.38 | 75.03 |
| svhn | bp_tiny_s1 | BP (reference) | 83.06 | 83.44 | 81.81 | 83.05 | 82.35 | 96.19 |
| svhn | bp_tiny_s1 | OCF | 80.76 | 80.99 | 79.63 | 79.90 | 79.71 | 96.04 |
| svhn | bp_tiny_s1 | OCF all layers | 80.76 | 80.99 | 79.63 | 79.90 | 79.71 | 96.04 |
| svhn | bp_tiny_s1 | OCF fc3 only | 61.42 | 61.89 | 59.31 | 60.50 | 59.71 | 87.96 |
| svhn | bp_tiny_s1 | DFA | 36.62 | 37.02 | 36.53 | 36.37 | 34.10 | 74.47 |
| svhn | bp_tiny_s1 | Local losses | 83.26 | 82.88 | 81.36 | 82.46 | 81.71 | 96.20 |
| svhn | bp_leaky01_s1 | Linear probe | 66.26 | 67.66 | 65.01 | 66.00 | 65.04 | 89.82 |
| svhn | bp_leaky01_s1 | BP (reference) | 85.00 | 85.08 | 83.95 | 84.49 | 84.17 | 96.76 |
| svhn | bp_leaky01_s1 | OCF | 80.50 | 80.67 | 78.91 | 79.81 | 79.26 | 95.93 |
| svhn | bp_leaky01_s1 | OCF all layers | 80.50 | 80.67 | 78.91 | 79.81 | 79.26 | 95.93 |
| svhn | bp_leaky01_s1 | OCF fc3 only | 74.16 | 74.65 | 72.39 | 74.16 | 73.01 | 92.95 |
| svhn | bp_leaky01_s1 | DFA | 60.98 | 59.94 | 63.25 | 60.47 | 58.78 | 89.05 |
| svhn | bp_leaky01_s1 | Local losses | 82.80 | 83.48 | 82.24 | 83.24 | 82.67 | 96.11 |
| svhn | bp_strong_leaky01_s1 | Linear probe | 70.18 | 71.64 | 69.26 | 70.69 | 69.45 | 92.53 |
| svhn | bp_strong_leaky01_s1 | BP (reference) | 85.12 | 85.39 | 83.83 | 84.86 | 84.29 | 97.05 |
| svhn | bp_strong_leaky01_s1 | OCF | 78.44 | 78.75 | 77.00 | 77.79 | 77.06 | 95.15 |
| svhn | bp_strong_leaky01_s1 | OCF all layers | 75.84 | 77.00 | 76.25 | 75.87 | 75.54 | 94.52 |
| svhn | bp_strong_leaky01_s1 | OCF fc3 only | 78.44 | 78.75 | 77.00 | 77.79 | 77.06 | 95.15 |
| svhn | bp_strong_leaky01_s1 | DFA | 69.14 | 70.82 | 68.19 | 69.55 | 68.53 | 91.97 |
| svhn | bp_strong_leaky01_s1 | Local losses | 84.74 | 84.19 | 82.50 | 83.82 | 83.01 | 96.82 |
| svhn | bp_s1 | Linear probe | 45.30 | 48.31 | 44.47 | 46.11 | 44.53 | 80.73 |
| svhn | bp_s1 | BP (reference) | 82.00 | 82.64 | 81.16 | 82.29 | 81.64 | 95.99 |
| svhn | bp_s1 | OCF | 80.60 | 80.75 | 79.29 | 79.77 | 79.36 | 96.14 |
| svhn | bp_s1 | OCF all layers | 80.60 | 80.75 | 79.29 | 79.77 | 79.36 | 96.14 |
| svhn | bp_s1 | OCF fc3 only | 71.70 | 72.36 | 70.04 | 71.14 | 70.39 | 92.86 |
| svhn | bp_s1 | DFA | 45.16 | 47.80 | 44.17 | 45.94 | 44.20 | 80.69 |
| svhn | bp_s1 | Local losses | 82.42 | 82.23 | 81.06 | 81.71 | 81.24 | 96.16 |
| svhn | bp_strong_s1 | Linear probe | 68.24 | 69.40 | 66.66 | 67.74 | 67.01 | 91.27 |
| svhn | bp_strong_s1 | BP (reference) | 85.58 | 85.91 | 84.63 | 85.37 | 84.95 | 97.12 |
| svhn | bp_strong_s1 | OCF | 75.32 | 76.02 | 74.39 | 75.14 | 74.48 | 94.63 |
| svhn | bp_strong_s1 | OCF all layers | 75.34 | 76.82 | 75.83 | 75.66 | 75.10 | 94.91 |
| svhn | bp_strong_s1 | OCF fc3 only | 75.32 | 76.02 | 74.39 | 75.14 | 74.48 | 94.63 |
| svhn | bp_strong_s1 | DFA | 67.10 | 67.25 | 64.54 | 65.68 | 64.85 | 90.26 |
| svhn | bp_strong_s1 | Local losses | 84.76 | 84.94 | 83.64 | 84.43 | 83.88 | 97.70 |
| svhn | bp_tiny_s1 | Linear probe | 38.00 | 39.34 | 37.03 | 38.01 | 36.41 | 74.96 |
| svhn | bp_tiny_s1 | BP (reference) | 83.00 | 83.42 | 81.93 | 82.77 | 82.29 | 96.12 |
| svhn | bp_tiny_s1 | OCF | 79.56 | 79.98 | 78.83 | 79.09 | 78.24 | 95.79 |
| svhn | bp_tiny_s1 | OCF all layers | 79.56 | 79.98 | 78.83 | 79.09 | 78.24 | 95.79 |
| svhn | bp_tiny_s1 | OCF fc3 only | 61.86 | 61.71 | 59.45 | 60.48 | 59.54 | 88.06 |
| svhn | bp_tiny_s1 | DFA | 36.00 | 36.76 | 34.94 | 35.57 | 33.62 | 73.79 |
| svhn | bp_tiny_s1 | Local losses | 83.28 | 82.75 | 80.98 | 82.45 | 81.50 | 96.17 |
| svhn | bp_leaky01_s1 | Linear probe | 66.44 | 66.34 | 63.62 | 64.97 | 63.51 | 89.78 |
| svhn | bp_leaky01_s1 | BP (reference) | 84.42 | 84.89 | 83.54 | 84.51 | 83.94 | 96.85 |
| svhn | bp_leaky01_s1 | OCF | 80.30 | 80.33 | 78.53 | 79.80 | 78.96 | 95.76 |
| svhn | bp_leaky01_s1 | OCF all layers | 80.30 | 80.33 | 78.53 | 79.80 | 78.96 | 95.76 |
| svhn | bp_leaky01_s1 | OCF fc3 only | 74.82 | 74.30 | 72.01 | 73.54 | 72.52 | 93.02 |
| svhn | bp_leaky01_s1 | DFA | 64.72 | 64.91 | 63.22 | 63.83 | 61.84 | 89.55 |
| svhn | bp_leaky01_s1 | Local losses | 83.54 | 84.22 | 82.98 | 83.58 | 83.14 | 96.42 |
| svhn | bp_strong_leaky01_s1 | Linear probe | 71.24 | 72.06 | 69.53 | 70.75 | 69.89 | 92.29 |
| svhn | bp_strong_leaky01_s1 | BP (reference) | 85.42 | 86.05 | 84.79 | 85.61 | 85.14 | 97.14 |
| svhn | bp_strong_leaky01_s1 | OCF | 77.78 | 78.27 | 76.49 | 77.51 | 76.58 | 95.41 |
| svhn | bp_strong_leaky01_s1 | OCF all layers | 76.52 | 76.78 | 74.96 | 76.62 | 75.36 | 94.72 |
| svhn | bp_strong_leaky01_s1 | OCF fc3 only | 77.78 | 78.27 | 76.49 | 77.51 | 76.58 | 95.41 |
| svhn | bp_strong_leaky01_s1 | DFA | 68.96 | 69.18 | 66.66 | 68.25 | 67.15 | 91.14 |
| svhn | bp_strong_leaky01_s1 | Local losses | 85.14 | 84.93 | 83.55 | 84.48 | 83.90 | 97.12 |
