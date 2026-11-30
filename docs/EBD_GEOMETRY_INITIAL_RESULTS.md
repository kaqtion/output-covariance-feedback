**First feedforward EBD geometry implementation checks — 11 September 2026**

The shared mathematical core for the [original two-project scope](../archive/legacy_projects/docs/PROJECT_PORTFOLIO.md) is implemented and exercised. Two CPU float64 validation runs completed, each with three synthetic initializations and five restoration fractions. The exact own-layer field had nonzero antisymmetric Jacobian in each example, while the genuine common-objective gradient control had antisymmetry at numerical roundoff. These are controlled examples and implementation checks, not trained-network or CIFAR-10 findings.

**Executed design**

The model has widths [2,3,2,2], tanh hidden layers, a linear readout and 23 parameters including biases. Each seed (7, 11, 19) fixes five synthetic inputs, one-hot targets, parameters and two nonzero correlation histories. Histories remain fixed with decay 0.8. The readout block uses the gradient of half squared error averaged over examples. No optimizer, regularization, training, dataset download or protected-data evaluation occurs.

Each example evaluates alpha in {0, 0.25, 0.5, 0.75, 1}. The [unscaled run](../runs/ebd_geometry_initial/manifest.json) uses hidden Jk = 0.5 ||Rk||². The [source-normalized core run](../runs/ebd_geometry_source_scaled/manifest.json) uses Jk/(1-lambda), matching the archived CNN decorrelation normalization before layer coefficients. Both reuse the same synthetic seeds, so the second run is a scaling check rather than an independent replication. Neither includes the source CNN's complete regularized update.

| Seed | Unscaled local ||A0|| | Unscaled exact-own ||A1|| | Source-normalized local ||A0|| | Source-normalized exact-own ||A1|| |
| --- | ---: | ---: | ---: | ---: |
| 7 | 0.837053 | 0.820409 | 0.844500 | 0.769834 |
| 11 | 1.180125 | 1.172967 | 1.175330 | 1.140869 |
| 19 | 1.442498 | 1.434988 | 1.403557 | 1.364520 |

Full restoration reduced this norm in these particular examples and did not make the field conservative. This does not establish monotonicity or a general benefit from reducing antisymmetry. The units, relative hidden/readout scales and coordinates affect the norms. The saved block tables separate within-layer and cross-layer effects, including hidden/readout interaction. A large aggregate task cosine can also be dominated by the readout's task-trained block; it is not a hidden-layer fidelity result.

![Conditional geometry validation](../runs/ebd_geometry_initial/geometry.svg)

**Numerical checks**

| Check | Unscaled core | Source-normalized core |
| --- | ---: | ---: |
| Independent local+omitted decomposition, max relative error | 5.18e-18 | 2.39e-17 |
| Outer Jacobian versus recomputed central differences, max relative error | 5.76e-11 | 1.24e-10 |
| Common-objective control antisymmetric norm, maximum | 2.89e-16 | 3.77e-16 |
| Exact-own within-layer antisymmetric block norm, maximum | 2.78e-17 | 3.52e-17 |
| Records | 15 | 15 |
| Runtime | 6.51 seconds | 6.65 seconds |

The independent local oracle differentiates the hidden feature with fixed output error; the omitted oracle differentiates the output error with fixed hidden features. The outer-Jacobian implementation retains all dependencies of the resulting numerical field and is checked by central differences with step 1e-5. The scalar control differentiates the sum of hidden objectives plus task loss with respect to all parameters. It is deliberately distinct from stacking each block's own objective gradient.

Dense and matrix-free antisymmetric products agree in tests. Each run also records 128 Rademacher probes per seed at alpha 0 and 1, their squared-Frobenius estimates, Monte Carlo standard errors and exact dense comparators. These finite-probe estimates need not equal the dense norms exactly and do not estimate spectral norm. The decomposition retains the interference inner product, avoiding additive “percent due to truncation” claims.

**Validation and artifacts**

The GPU environment passed **136 tests** across the workspace, including 15 new feedforward EBD tests. Those new tests include original-source dense and two convolutional decorrelation-term comparisons. They do not validate full native CNN training. The existing SBD and CorInfoMax test coverage remains separate.

- Unscaled core: [CSV](../runs/ebd_geometry_initial/geometry.csv), [checks and block tables](../runs/ebd_geometry_initial/checks.json), [integrity audit](../runs/ebd_geometry_initial/audit.json).
- Source-normalized core: [CSV](../runs/ebd_geometry_source_scaled/geometry.csv), [checks and block tables](../runs/ebd_geometry_source_scaled/checks.json), [integrity audit](../runs/ebd_geometry_source_scaled/audit.json).
- Each run includes source snapshots and hashes, tensor-only inputs/parameters/histories and dense matrices. Audits check archived hashes and stored-matrix/CSV consistency; they do not certify scientific generalization.

The next implementation gate is the feedforward CNN adapter: native decorrelation and regularizer parity, a harmonized bias/readout convention, complete optimizer/history replay, and explicit activation-cache lifetimes. That enables the university's actual accuracy–memory experiments and the research project's geometry measurements on learned states. The novelty review, linear/smooth theory beyond these identities, long trajectories and prospective prediction remain unfinished.
