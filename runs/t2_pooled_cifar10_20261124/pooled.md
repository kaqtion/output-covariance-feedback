# Two-target-seed readings (OCF − X, scoring-half points; seeds 54 and 43)

| Backbone | Comparison | Seed 54 | Seed 43 | Mean | Reading | Signs agree |
| --- | --- | ---: | ---: | ---: | --- | :-: |
| bp_s1 | DFA | +9.78 | +7.06 | +8.42 | win | yes |
| bp_s1 | Local losses | -4.62 | -6.60 | -5.61 | loss | yes |
| bp_s1 | BP (reference) | -0.44 | -3.44 | -1.94 | loss | yes |
| bp_s1 | Linear probe | +9.60 | +6.52 | +8.06 | win | yes |
| bp_tiny_s1 | DFA | +7.76 | +9.00 | +8.38 | win | yes |
| bp_tiny_s1 | Local losses | -4.00 | -1.42 | -2.71 | loss | yes |
| bp_tiny_s1 | BP (reference) | +0.64 | +2.32 | +1.48 | win | yes |
| bp_tiny_s1 | Linear probe | +7.36 | +8.96 | +8.16 | win | yes |
| ebd_s1 | DFA | +8.96 | +9.18 | +9.07 | win | yes |
| ebd_s1 | Local losses | -3.28 | -2.14 | -2.71 | loss | yes |
| ebd_s1 | BP (reference) | +1.06 | +0.78 | +0.92 | win | yes |
| ebd_s1 | Linear probe | +7.70 | +7.04 | +7.37 | win | yes |
| bp_leaky01_s1 | DFA | +5.26 | +3.28 | +4.27 | win | yes |
| bp_leaky01_s1 | Local losses | -1.58 | -1.26 | -1.42 | loss | yes |
| bp_leaky01_s1 | BP (reference) | +0.38 | -2.06 | -0.84 | loss | no |
| bp_leaky01_s1 | Linear probe | +4.78 | +3.10 | +3.94 | win | yes |
| bp_strong_s1 | DFA | +5.80 | +6.04 | +5.92 | win | yes |
| bp_strong_s1 | Local losses | +0.26 | +1.20 | +0.73 | win | yes |
| bp_strong_s1 | BP (reference) | +0.02 | +1.10 | +0.56 | win | yes |
| bp_strong_s1 | Linear probe | +3.48 | +3.50 | +3.49 | win | yes |
| bp_strong_s1 | Control: OCF fc3 − BP fc3 | -0.30 | -0.68 | -0.49 | tie | yes |
| bp_strong_s2 | DFA | +4.40 | +6.44 | +5.42 | win | yes |
| bp_strong_s2 | Local losses | +0.92 | +1.06 | +0.99 | win | yes |
| bp_strong_s2 | BP (reference) | +0.42 | +0.34 | +0.38 | tie | yes |
| bp_strong_s2 | Linear probe | +2.18 | +3.68 | +2.93 | win | yes |
| bp_strong_s2 | Control: OCF fc3 − BP fc3 | -0.94 | -0.72 | -0.83 | loss | yes |
| bp_strong_s3 | DFA | +5.90 | +5.28 | +5.59 | win | yes |
| bp_strong_s3 | Local losses | +0.66 | +0.48 | +0.57 | win | yes |
| bp_strong_s3 | BP (reference) | +0.56 | +0.30 | +0.43 | tie | yes |
| bp_strong_s3 | Linear probe | +2.90 | +2.50 | +2.70 | win | yes |
| bp_strong_s3 | Control: OCF fc3 − BP fc3 | -1.00 | -1.54 | -1.27 | loss | yes |
| bp_strong_leaky01_s1 | DFA | +4.30 | +4.78 | +4.54 | win | yes |
| bp_strong_leaky01_s1 | Local losses | +0.14 | -0.32 | -0.09 | tie | no |
| bp_strong_leaky01_s1 | BP (reference) | -0.18 | -0.56 | -0.37 | tie | yes |
| bp_strong_leaky01_s1 | Linear probe | +1.42 | +1.62 | +1.52 | win | yes |
| bp_strong_leaky01_s1 | Control: OCF fc3 − BP fc3 | -0.96 | -2.00 | -1.48 | loss | yes |

## Strong ReLU pooled (mean of two-seed means, t95 across source seeds)

- OCF − DFA: +5.64 [+5.01, +6.27]
- OCF − Local losses: +0.76 [+0.24, +1.29]
- OCF − BP (reference): +0.46 [+0.23, +0.69]
- OCF − Linear probe: +3.04 [+2.03, +4.05]
- OCF − BP fc3 (OCF fc3): -0.86 [-1.83, +0.11]

## C3 (vs DFA): SUPPORTED (won 8/8, no loss: True)
## Local losses beat OCF on strong backbones: no (0/4 losses)
## C8 (OCF vs BP): bp_s1 loss, bp_tiny_s1 win, ebd_s1 win, bp_leaky01_s1 loss, bp_strong_s1 win, bp_strong_s2 tie, bp_strong_s3 tie, bp_strong_leaky01_s1 tie
