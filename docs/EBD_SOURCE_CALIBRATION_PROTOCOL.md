**Readout-balance calibration — fixed before execution, 12 September 2026**

The first M2 EBD source pilot increased development MSE and ended at chance accuracy. Its readout task term was changed to mean MSE while its covariance coefficient remained native. This calibration tests that one implementation-policy choice before longer source training. It does not test cross-rule transfer or hidden-gradient restoration.

Reuse the same CIFAR-100 split, seed-301 model/history initialization, seed-302 order, batch 16, float64, fixed probes, Adam configuration and 100-live-update horizon as the [original M2 protocol](EBD_M2_PILOT_PROTOCOL.md). All hidden-layer terms, histories, covariance ridges, preprocessing, bias policy and learning rates remain fixed. Each arm starts from an independent reconstruction of the identical initial complete EBD state. Changing the coefficient does not change initialization randomness.

| Arm | Output covariance coefficient | Role |
| --- | ---: | --- |
| Existing M2 EBD | `1e-6` | Retained baseline, already executed |
| Readout ratio preserved | `2e-9` | Scale covariance by `(2/100)/10`, matching the task convention change |
| Output covariance off | `0` | Test whether this regularizer is necessary for the observed failure |

The first intervention preserves the relative coefficients of the two manual readout contributions under a 100-class extension of the native convention. It does not claim native Adam equivalence: optimizer epsilon, coupled weight decay and moment state have their own scaling. The second intervention changes the learning objective and must remain a labeled variant. Neither arm changes hidden covariance/sparsity terms.

Save and evaluate anchors at 0 and 100, with complete next-update replay and parent checks. Each new arm has 100 live updates and four diagnostic branch updates. Its development and training probes are exactly the existing 500-example probes. The extra step-50 evaluation in the baseline did not change parent state; checkpoint/logging schedules do not supply learning inputs. Save raw predictions and all full-step component norms, then use the existing artifact auditor.

Primary outcomes are final development MSE relative to the unchanged baseline and relative to the shared initialization, plus accuracy and prediction-class diversity. Report train-probe outcomes and macro metrics. A lower MSE without classification improvement can be output calibration rather than useful representation learning. Outcomes remain descriptive within one source seed; these are controlled source-trajectory interventions, not independent replications or an algorithm-selection confirmation.

If one intervention restores meaningful early task learning, advance that configuration only to a separately declared longer source-quality screen. If neither does, retain both results and inspect hidden regularizer and history effects before further training. Do not launch the target transfer matrix from these undertrained checkpoints or tune against assessment/test data.
