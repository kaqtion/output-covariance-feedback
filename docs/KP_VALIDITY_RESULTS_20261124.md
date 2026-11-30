# K — Kolen–Pollack validity check: results (24 November 2026)

Protocol: [KP_VALIDITY_CHECK_20261123.md](KP_VALIDITY_CHECK_20261123.md) (hash in `KP_VALIDITY_CHECK_20261123.sha256`).
Run: `runs/kp_validity_check_20261123`. Reading: `runs/kp_validity_check_20261123/kp_reading.json`, written by `scripts/read_kp_check.py`.

**Reading: FAIL.**
- Best KP arm (`dkp_1e-5`, selected on the stopping half): **13.94%** on the scoring half.
- Pass threshold: linear probe on the random trunk (39.40%) + 3 = 42.40%.

As declared, KP was removed from E2b and S before they launched (`make_e2b_configs.py --without-dkp`), and **local losses take KP's slot** as the fourth state-of-the-art comparator.

All arms start from a random initialization, CIFAR-10, 500 images per class, target seed 55. Each value is at the stopping-selected epoch (≥ 2).

| Arm | Epoch | Stopping | Scoring |
| --- | ---: | ---: | ---: |
| Linear probe (random trunk), 1e-4 | 24 | 40.36 | 39.40 |
| BP 3e-4 | 30 | 52.20 | 49.98 |
| **OCF 1e-4** | 30 | 50.84 | **48.50** |
| DFA 1e-5 | 6 | 11.42 | 11.62 |
| DFA 1e-4 | 2 | 12.16 | 12.50 |
| KP 1e-5 | 14 | 14.52 | 13.94 |
| KP 1e-4 | 6 | 11.50 | 10.88 |
| KP 3e-4 | 10 | 14.26 | 13.34 |

## Observations beyond the declared reading (context only)

- **DFA also failed to learn from scratch**, ending near chance at both rates. DFA's documented property is that it learns from scratch, so this is a validity concern for our DFA comparator in E2b, not only for KP. An exploratory follow-up at lower rates (3e-7, 1e-6, 3e-6) is running in `runs/dfa_scratch_rate_check_20261124`, declared exploratory before its results. Any DFA result in E2b will be reported with this caveat until it is resolved.
- **OCF learned from scratch:** 48.5%, about 1.5 points below BP and 9 points above the random-trunk probe. This was not a declared question and is reported as an observation.

## Follow-up (exploratory, declared before results), 24 November 2026

**1. DFA at lower rates, with the readout warmed** (`runs/dfa_scratch_rate_check_20261124`, rates 3e-7, 1e-6, 3e-6):
- every rate collapses to chance;
- outputs blow up (mean squared output 2.4 to 2,477) while weight norms barely change.

So the failure is not a learning-rate problem.

**2. Diagnosis: the KP check warmed the readout before training.** The check fitted the readout to the random trunk for 30 epochs, as every fine-tuning arm does. That made it a fine-tuning test rather than a from-scratch test. A fixed random feedback rule can only learn once the readout aligns with its feedback, and a pre-fitted readout prevents that.

**3. Repeat with an unwarmed, randomly initialized readout** (`runs/scratch_no_warmup_check_20261124`; chance is 10.4% at epoch 0). Scoring-half accuracy at the final epoch:

| Arm | Epoch 30 | Mean squared output |
| --- | ---: | ---: |
| DFA 1e-5 | 36.8 | 0.02 |
| DFA 1e-4 | **40.7** | 0.05 |
| KP 1e-5 | 9.2 | 17,113 |
| KP 1e-4 | 12.6 | 16.2 |

**Conclusions:**
- **Our DFA implementation is sound.** It learns from scratch when the readout can align with its feedback. DFA's collapse in the warmed setting, which is also E2b's setting, is the fine-tuning failure the FWM paper describes, not a bug. E2b's DFA results stand as "standard DFA fine-tuning".
- **Our KP port fails even without the warmup.** Its outputs blow up. The declared FAIL reading is therefore supported on firmer ground: the port does not have KP's documented from-scratch property. KP stays out of E2b and S, and local losses fill its slot.
- **A design flaw to state openly in Report 2:** the K check as declared conflated "from scratch" with "pretrained readout". The follow-up resolves it for both rules.
