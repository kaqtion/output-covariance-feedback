**Readout covariance calibration — 12 September 2026**

Reducing or removing the output covariance term substantially reduced the excess MSE in the first EBD source pilot and prevented its single-class prediction collapse. **Neither intervention restored early classification performance or lowered MSE below initialization.** Readout balance therefore contributed to the observed trajectory, but it is not a sufficient explanation or repair of source learning under this budget.

The [protocol](EBD_SOURCE_CALIBRATION_PROTOCOL.md) was written before the two new runs. They reused the baseline's complete initialization, all 100 training batches, fixed probes, float64 arithmetic and optimizer settings. Only the output covariance coefficient changed. Each new trajectory ran for 100 live updates, with saved anchors and exact next-update replay at steps 0 and 100. The baseline's additional step-50 observation had no effect on learning state.

**Results on the fixed 500-example development probe**

| Arm | Output covariance coefficient | Final MSE | Final accuracy | Predicted classes represented | Macro OvR AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| Shared initialization | — | 0.01013379 | 1.0% | — | 0.49638 |
| Original M2 EBD | 1e-6 | 0.01548542 | 1.0% | 1 | 0.49856 |
| Native readout ratio preserved | 2e-9 | 0.01076140 | 1.0% | 35 | 0.55183 |
| Output covariance off | 0 | 0.01078148 | 0.8% | 39 | 0.55415 |

The ratio-preserving arm's MSE remained approximately 6.19% above initialization; removing the term left it approximately 6.39% above initialization. Both also exceed the MSE of the trivial zero-output predictor, 0.01 for 100 classes. Their AUC and prediction diversity improved relative to the baseline, but accuracy did not. The one-example difference between 1.0% and 0.8% is descriptive, not an inferential comparison.

Final training-probe MSE/accuracy were 0.01076749/1.0% for the ratio-preserving arm and 0.01079318/1.4% with covariance off. Neither arm is a useful pretrained checkpoint for the main transfer study. All results are from one source seed and these particular probes. They do not establish long-run EBD failure, or anything about adaptation of BP-pretrained features.

**What the interventions establish**

The interventions changed a single learning coefficient from identical initial model, optimizer, history and RNG state. A paired audit verified those identities and every update batch. They show that the retained output covariance coefficient caused part of the excess MSE and the final one-class prediction behavior in this controlled comparison. The change also alters subsequent errors and hidden updates, so this is a whole-trajectory effect, not a claim about an isolated readout step.

For one-hot targets and C outputs, mean MSE is `mean(output²) - 2*mean(correct_class_output)/C + 1/C`. In the baseline versus ratio-preserving arm, mean squared output decreased from 0.00586377 to 0.00111179, while mean correct-class output decreased slightly from 0.01891724 to 0.01751946. Thus most of the MSE recovery comes from reducing overall output magnitude. Improved relative MSE alone would overstate the classification recovery.

The readout change did not alter initial hidden updates. In the baseline's first update, weighted covariance/decorrelation norm ratios were approximately 3.72e-5, 3.32e-5 and 0.00137 in the three convolutions, and 0.243 in fc3. Hidden covariance is therefore not uniformly dominant by norm. Direction, actual Adam displacement and the largely initialization-dominated broadcast histories remain unresolved. Neither a small covariance norm nor a large random-history norm identifies the task effect by itself.

**Verification and artifacts**

Both new run audits passed: 26 source/test files and 13 artifact hashes each, complete checkpoints, training/development separation and all four stored evaluations recomputed from raw scores. Four additional saved-state next-update checks passed across the two runs, with parent states preserved. Assessment and official-test evaluation flags remain false. The implementation is unchanged from the verified 46-test GPU/40-test CPU M2 build; these runs changed configuration only.

- [Paired results, initialization audit, prediction counts and MSE decomposition](../runs/ebd_readout_calibration_summary/summary.json)
- Ratio preserved: [configuration](../configs/source/cifar100_readout_ratio.json), [manifest](../runs/ebd_source_cifar100_readout_ratio_s301/manifest.json), [audit](../runs/ebd_source_cifar100_readout_ratio_s301/audit.json)
- Covariance off: [configuration](../configs/source/cifar100_readout_off.json), [manifest](../runs/ebd_source_cifar100_readout_off_s301/manifest.json), [audit](../runs/ebd_source_cifar100_readout_off_s301/audit.json)
- [Original BP/EBD pilot and limits](EBD_M2_RESULTS.md)

**Next bounded diagnostic**

First separate the effects of hidden movement from readout learning: compare continued head-only training on the same initial features with all-hidden local EBD under the ratio-preserving readout convention. Treat head-only as an explicit control, including a check that its hidden parameters do not move through optimizer weight decay or retained moments. Then test native versus shorter-memory histories or empirical calibration as distinct interventions, recording complete updates and task effects. A history intervention must not silently modify head, covariance initialization and learning rate simultaneously.

**Follow-ups completed:** the [hidden/history screen](EBD_HIDDEN_HISTORY_RESULTS.md) implemented freezing controls and the native/shorter-memory comparison. The subsequent [empirical correlation screen](EBD_CORRELATION_INITIALIZATION_RESULTS.md) also ran: zero/empirical all-hidden initialization reached 1.4%/0.2% development accuracy, versus 1.8% for each head-only control. Calibration was numerically verified, but the calibrated network showed severe conv2 activation suppression. These findings still do not attribute failure to omitted downstream gradients; the source-learning gate remains open. The current [implementation plan](TRANSFER_IMPLEMENTATION_PLAN.md) records the next controls.
