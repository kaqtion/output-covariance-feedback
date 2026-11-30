**Feedforward EBD source audit — 11 September 2026**

The two new projects use Error Broadcast and Decorrelation from the [EBD paper](https://arxiv.org/html/2504.11558v3) and its [public implementation](https://github.com/meterdogan07/error-broadcast-decorrelation). This is distinct from the unavailable SBD source and from the recurrent CorInfoMax-EBD class. No authors' private code is needed for this feedforward source audit.

The archive in `references/ebd_feedforward/` pins commit `2545efea61b635f0dc873d77213beb302afd6057`. Its [manifest](../references/ebd_feedforward/manifest.json) records raw URLs, byte counts and SHA-256 hashes for the unedited CIFAR CNN script, gradient helpers, data/evaluation helper, launch script and MIT license. The repository tree response is also retained. This is a selected-file archive, not a claim that the entire repository was mirrored.

`ebd_credit.reference` verifies the archive and a hardcoded hash for `gradients.py`, then extracts the four unmodified gradient class definitions through Python's AST. Its separate CNN loader extracts the original model class with explicit source-default globals. These loaders supply standard dependencies without executing top-level training or data loading. The upstream script evaluates official test data during training; new experiments will use the protected training/development/assessment policy instead.

**Source observations and consequences**

| Observation in archived code | Consequence for the projects |
| --- | --- |
| Three convolutions (128,64,64 channels), average pooling after the first two, hidden fc3 of width 1024, linear 10-output fc4 | Four hidden restoration decisions; output is not another decorrelation restoration choice |
| `er = y_pred - one_hot`, per-layer cross-correlation EMA, dense and spatial convolutional correlation layouts | Use output error rather than the expanded SBD score; validate each layout independently |
| Hidden decorrelation gradient uses `R_new * er / B`, without an explicit `(1-lambda)` factor | It matches the local derivative of `||R_new||² / (2*(1-lambda))` at fixed history/decay; preserve that normalization for native parity |
| Conv and fc3 decorrelation coefficients default 0.1; output task coefficient defaults 10 | Raw objective gradients and implemented optimizer inputs differ in scale; restoration must scale both retained and omitted terms consistently |
| Source output decorrelation routine returns `er.T @ h_previous / B`; the EBD caller also adds a covariance regularizer | Readout task component is the gradient of half squared error averaged over examples, plus explicitly separate source regularization |
| BP uses `nn.MSELoss()` averaged over examples and output units | BP and native EBD task terms do not have identical normalization; establish a harmonized comparison rather than assuming they match |
| Dense activation covariance inverse, sparsity terms, convolutional weight logdet and normalized sparsity terms are included | Source parity for the decorrelation term does not establish parity for the full update; audit regularizers separately |
| Biases initialize to zero; manual EBD/DFAs assign gradients only to weights, while BP differentiates biases | Preserve native behavior in reproduction; use a declared common bias policy in the harmonized study |
| Native parameters, inputs and histories are float64; gradients are assigned to an Adam optimizer with weight decay | Record precision and complete optimizer/history state; float32 training is a separate validated configuration |
| Forward execution is not enclosed in `no_grad`, and activation lists remain live while manual gradients are computed | Manual differentiation alone does not establish memory savings; cache lifetime and peak memory must be measured in the implemented path |
| Native methods are `bp`, `ebd`, `dfa1`, `dfa2` | `dfa2` adds regularization to DFA. It is not Feedback Alignment; FA remains a distinct implementation task |
| Epoch range defaults to 201; the loop skips its last loader batch; schedules change after epoch index 1 | Specify native counters and any harmonized schedule explicitly before reproducing training |
| Evaluation accumulates batch-mean MSE then divides by sample count | Report conventional sample/output MSE separately from this logger's extra batch-size scaling |

The native derivative and normalization observations above come from [the pinned gradient helper](https://github.com/meterdogan07/error-broadcast-decorrelation/blob/2545efea61b635f0dc873d77213beb302afd6057/cnn/gradients.py) and [the pinned CIFAR training script](https://github.com/meterdogan07/error-broadcast-decorrelation/blob/2545efea61b635f0dc873d77213beb302afd6057/cnn/cnn_cifar.py). The adjusted scalar objective is our derivative calculation at fixed history and decay, not an assertion that the script explicitly differentiates that scalar.

**Executed verification**

GPU tests invoke the original dense and convolutional classes on small float64 tensors. The dense retained decorrelation update agrees with independent autograd for the declared rescaled objective. Two convolution checks cover a 3-by-3 stride-one kernel and a 2-by-2 stride-two kernel. The tests also compare the updated correlation tensors. Tolerances are 1e-12 for dense and 1e-11 for convolutional gradients; these are numerical comparisons, not bitwise parity claims.

Fifteen tests passed in the initial targeted GPU run. Other tests verify the smooth core's independent decomposition, true outer Jacobians, conservative control, matrix-free products, mask semantics and whole-configuration selection.

The subsequent [M1 validation](EBD_M1_RESULTS.md) checks the full original CNN on two synthetic updates. Initialization, forward values, every local contribution, actual Adam moments/displacements, histories and the first source schedule boundary matched exactly in the recorded run. The GPU suite passed 31 tests at that milestone. The hundred-class extension is shape/algebra tested; it is not an original hundred-class reproduction. Published baseline accuracy, long-run behavior and a memory advantage remain unverified. The adapter omits unused source buffers and graph retention; oracle-run memory is not a training-resource comparison.

M2 subsequently added a source runner and raised the active suite to 46 GPU tests. Its [CIFAR-100 engineering pilot](EBD_M2_RESULTS.md) completed for BP and EBD, with saved-state replay and protected-data audits. BP improved; the selected EBD comparison configuration failed early task optimization. This is an experimental hundred-class extension with matched mean-MSE readout scaling, not verification of the authors' final-accuracy result. Its readout task/regularizer balance requires calibration before long source training.

**Boundary for the geometry prototype**

The initial tanh model includes trainable biases, no regularizers, fixed histories with decay 0.8, equal raw field conventions and no optimizer. Its default unscaled objective is `0.5 * ||R||²`; `--source-scaling` instead uses `0.5 * ||R||² / (1-lambda)`. These cases validate mathematical tools. Neither is mislabeled as native CNN training. Native decay .99999, unequal block coefficients, regularization and Adam are now covered by the separate M1 update checks; their effect on training geometry remains a later experiment.
