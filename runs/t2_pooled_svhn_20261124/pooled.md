# Two-target-seed readings (OCF − X, scoring-half points; seeds 54 and 43)

| Backbone | Comparison | Seed 54 | Seed 43 | Mean | Reading | Signs agree |
| --- | --- | ---: | ---: | ---: | --- | :-: |
| bp_s1 | DFA | +32.50 | +35.44 | +33.97 | win | yes |
| bp_s1 | Local losses | -3.92 | -1.82 | -2.87 | loss | yes |
| bp_s1 | BP (reference) | -2.98 | -1.40 | -2.19 | loss | yes |
| bp_s1 | Linear probe | +32.96 | +35.30 | +34.13 | win | yes |
| bp_strong_s1 | DFA | +8.14 | +8.22 | +8.18 | win | yes |
| bp_strong_s1 | Local losses | -9.36 | -9.44 | -9.40 | loss | yes |
| bp_strong_s1 | BP (reference) | -10.28 | -10.26 | -10.27 | loss | yes |
| bp_strong_s1 | Linear probe | +6.18 | +7.08 | +6.63 | win | yes |
| bp_tiny_s1 | DFA | +44.14 | +43.56 | +43.85 | win | yes |
| bp_tiny_s1 | Local losses | -2.50 | -3.72 | -3.11 | loss | yes |
| bp_tiny_s1 | BP (reference) | -2.30 | -3.44 | -2.87 | loss | yes |
| bp_tiny_s1 | Linear probe | +41.78 | +41.56 | +41.67 | win | yes |
| bp_leaky01_s1 | DFA | +19.52 | +15.58 | +17.55 | win | yes |
| bp_leaky01_s1 | Local losses | -2.30 | -3.24 | -2.77 | loss | yes |
| bp_leaky01_s1 | BP (reference) | -4.50 | -4.12 | -4.31 | loss | yes |
| bp_leaky01_s1 | Linear probe | +14.24 | +13.86 | +14.05 | win | yes |
| bp_strong_leaky01_s1 | DFA | +9.30 | +8.82 | +9.06 | win | yes |
| bp_strong_leaky01_s1 | Local losses | -6.30 | -7.36 | -6.83 | loss | yes |
| bp_strong_leaky01_s1 | BP (reference) | -6.68 | -7.64 | -7.16 | loss | yes |
| bp_strong_leaky01_s1 | Linear probe | +8.26 | +6.54 | +7.40 | win | yes |

## Strong ReLU pooled (mean of two-seed means, t95 across source seeds)

- OCF − DFA: +8.18
- OCF − Local losses: -9.40
- OCF − BP (reference): -10.27
- OCF − Linear probe: +6.63

## C3 (vs DFA): SUPPORTED (won 5/5, no loss: True)
## Local losses beat OCF on strong backbones: yes (2/2 losses)
## C8 (OCF vs BP): bp_s1 loss, bp_strong_s1 loss, bp_tiny_s1 loss, bp_leaky01_s1 loss, bp_strong_leaky01_s1 loss
