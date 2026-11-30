**Designing Networks for Broadcast Credit: Project Overview and Experimental Roadmap**

**Version 1.1 — updated 19 September 2026; original plan 18 September.** This document brings together the existing EBD/OCF research, the architecture direction, and assessment of the supplied experimental-design review. **M1 is complete, the isolated M2–M3 runner is implemented and tested, and its first real-data screen has launched.** See the [implementation and launch record](OCF_CONTRIBUTION_IMPLEMENTATION_20260919.md) for measured status. Later experiments remain planned. Numerical settings below remain proposed unless recorded in a versioned config before the relevant experiment; pending hypotheses are not successful results.

**1. The project asks when pretrained representations can be adapted with broadcast feedback.**

Backpropagation (BP) assigns credit using the derivatives of all downstream computation. A direct broadcast rule instead sends the output error to each trainable layer through a feedback matrix, then uses that layer's own derivative to update its weights. This can avoid a backward pass through intervening layers, but the matrix must provide useful credit.

The project began by implementing and auditing Error Broadcast and Decorrelation (EBD), then investigating its source-learning and transfer failures. Output-Covariance Feedback (OCF) emerged as a related rule: estimate the covariance between model outputs and hidden activity, and use that matrix to broadcast the task error. The work now includes controlled transfer studies, linear probes, feedback oracles, optimization controls, and a negative pilot on a conventionally BP-pretrained ResNet.

The proposed next direction is architecture–learning-rule co-design:

> Preserve useful pretrained feature computation while giving trainable modules direct prediction routes whose credit can be recovered from their own forward contributions; then measure what happens when those modules also influence later computation.

This is a narrower objective than replacing BP generally. Competitive accuracy, a causal mechanism, and resource advantages are separate claims requiring separate evidence.

The working title above deliberately does not claim that the architecture succeeds. A later paper title could emphasize identifiable direct credit and omitted indirect credit if the experiments establish that distinction. The earlier “gate sparsity and dead units” framing is incomplete given the later diagnostics.

**2. The existing evidence motivates the direction but does not establish its mechanism.**

The original network is a small CNN with three convolutions, fc3, and a linear readout, transferred from CIFAR-100 to CIFAR-10. Its original recipe includes frozen zero biases, squared-error target training and float64 arithmetic. BP and EBD source representations differ substantially in quality. The ResNet pilot changes the architecture and source recipe together, so it is not an architecture-only intervention.

| Study | What was measured | Current interpretation |
| --- | --- | --- |
| [EBD source/readout calibration](EBD_READOUT_CALIBRATION_RESULTS.md), followed by [history controls](EBD_HIDDEN_HISTORY_RESULTS.md) and [correlation initialization](EBD_CORRELATION_INITIALIZATION_RESULTS.md) | Reducing the readout covariance term prevented a one-class collapse and reduced excess MSE in the short source pilot, without restoring useful classification | A controlled explanation of part of that trajectory; not proof of long-run EBD failure |
| [OCF stage 1](OCF_REPLICATION_STAGE1_RESULTS.md) and [stage 2B](OCF_STAGE2B_RESULTS.md) | Native EBD failed to fine-tune the tested features; OCF was substantially better | Supports the motivation for changing feedback, within these architectures and recipes |
| [Stage 3A](OCF_STAGE3A_RESULTS.md) and [fc3 follow-up](OCF_FC3_BP_FOLLOWUP_RESULTS.md) | OCF gained 8.37 percentage points over head-only across 27 BP-source cells; BP remained 0.84 ahead, with useful additional convolutional adaptation | Most OCF gain was available by adapting fc3; the development data had already been used |
| [Fairer fc3 comparisons](OCF_QUICK_CHECKS_20260915.md) | Tuned fc3-only BP and OCF were level in an exploratory screen | Earlier apparent fc3 superiority depended on the comparison recipe |
| [Readout and compatibility diagnostics](OCF_COMPATIBILITY_DIAGNOSTICS_20260917.md) | ReLU at fc3 reduced linear probe accuracy by about five points on three BP sources; the SGD head was about two points below ridge | Representation accessibility and readout optimization affect head-only comparisons; the declared 6.9-point bottleneck threshold was not met |
| [Leaky-source check](OCF_REGIME_CHECK_20260917.md) | Dense gating and strong aggregate mean-Jacobian alignment did not make OCF useful on the leaky source | Gating density and initial alignment are insufficient predictors |
| [Feedback replacement experiment](OCF_COMPATIBILITY_DIAGNOSTICS_20260917.md) | On EBD sources, refreshed mean-Jacobian convolutional feedback improved training fit but scored 3.13 points below the OCF hybrid | More accurate credit did not improve generalization under those recipes; its interaction with regularization remains open |
| [BP controls](OCF_BP_CONTROLS_20260918.md) | Convolutional rate tuning reduced OCF's stopping-half advantage from 3.03 to 0.49 points. Fresh target seeds retained a 1.14-point scoring advantage, positive in 9/9 cells | A smaller effect survives conditional on three fixed EBD sources. The corrected target-seed-blocked interval is [0.23, 2.05], with reused evaluation examples |
| [ResNet-20 pilot](RESNET_GENERALITY_RESULTS_20260918.md) | Selected BP 80.64%, head-only 67.30%, OCF 65.44%; source development accuracy 67.82% | The tested OCF port failed on this stronger BP source. One source/target cell, and OCF selected the lowest tested rate, so tuning is not bracketed |

All percentages above refer to the particular splits and selections in their linked reports. They are not a single comparable leaderboard. No existing result is an untouched-assessment confirmation.

Several corrections must persist in all future writing:

- “96% inactive per image” is not “96% permanently dead.” About 11% of fc3 units were never active on the measured stage-3A anchor examples. OCF improved accuracy while increasing the never-active fraction. Revival of dead units is not an established mechanism.
- The fitted shared-feedback oracles minimized hidden-credit error, not the alignment of the final summed weight update. Their poor alignment does not prove that no useful shared matrix exists.
- Near-perfect aggregate alignment on EBD/leaky features does not mean per-example credit was recovered. The fitted oracles still left substantial per-example error.
- The BP screen tested shared convolutional rates and specific anchor penalties. It did not rule out all layer-specific schedules, regularization, or displacement effects. Mild anchoring improved scoring accuracy without winning the stopping criterion.
- Endpoint displacement was not matched and is not path length. Larger BP displacement is an observation, not a causal explanation.
- The ResNet pilot is not a replication on EBD-pretrained ResNets; native EBD residual pretraining remains unspecified.
- Cross-path covariance is a new hypothesis about credit assignment. It has not been demonstrated as the cause of the existing ResNet failure.

The [15 September claims/theory document](OCF_CLAIMS_AND_THEORY.md) remains useful for its definitions and original hypotheses. Its empirical status statements should be read alongside the later reports and this overview.

**3. The supplied review is useful after several qualifications.**

| Proposed change | Decision | Qualification incorporated here |
| --- | --- | --- |
| Treat corrected contribution feedback as an exact local-credit oracle | Adopt with precise naming | Exact only for an unregularized, full-rank covariance solve using the same forward weights/statistics. Ridge and pseudoinverse versions are approximate/projected references. BP is not an upper bound on validation accuracy |
| Freeze contribution readouts after warm-up | Adopt for the first mechanism experiment | Also freeze the base head. This removes co-adaptation as an explanation. Fixed readouts across training are not mathematically necessary for the same-batch identity |
| Sweep correlation and covariance spectrum in the synthetic study | Adopt | Generate correlated sibling inputs with a shared latent cause; do not accidentally create a differentiated causal edge between them. Total raw-feedback error need not increase monotonically because error terms can cancel |
| Test locality by zeroing one direct readout while retaining coupling | Adopt for contribution-specific/direct-credit rules | Rebuild statistics and inspect raw gradients with no momentum/decay. Global covariance can remain nonzero without any autograd leakage |
| Normalize coupling and measure downstream distribution shift | Adopt | Use scales calibrated on training data at the common anchor and then fixed. Compare BP on the identical coupled forward network and record the initial damage before training |
| Use the two-by-two feedback comparison | Adopt | It separates algorithmic interventions; it does not guarantee independent effects on accuracy. Training trajectories and ridge effects can interact |
| Add base/head-only, multistage linear and frozen-nonlinear controls | Adopt | These answer different capacity/readout questions; their starting predictors need not equal the module-training anchor |
| Track indirect/direct gradient magnitude | Adopt with angle and optimizer-step diagnostics | A large ratio alone does not imply failure. Direct and indirect gradients can reinforce each other |
| Keep memory claims secondary until coupling | Adopt | Measure against BP on the same architecture, including covariance/calibration overhead |
| Treat coupling as destroying direct-credit identifiability | Revise | The direct linear contribution remains identifiable. Coupling adds indirect credit that the direct-only update omits |
| Numerical novelty scores and venue ratings | Do not adopt | They are not evidence. Novelty and publication strength depend on prior art, results, replication and the final contribution |

The revised scientific sequence is: **measure cross-path mixing and covariance conditioning; isolate their effects; establish useful module learning; add controlled interactions; distinguish omitted credit from forward-distribution shift; test a predictive explanation on new settings.**

**4. The mathematical target is identifiable direct credit, not arbitrary deep credit.**

Let each module have parameters \(\theta_l\), code \(u_l\in\mathbb R^d\), and contribution \(q_l=A_lu_l\) to \(K\) logits. Let

\[
z=z_0+\sum_l q_l,\qquad \delta=\frac{\partial L}{\partial z}.
\]

Use one global task loss and its actual derivative, including the batch and class normalization. In the isolated architecture, module parameters do not affect \(z_0\) or another module. Therefore

\[
g_l^{\mathrm{BP}}
=\left(\frac{\partial u_l}{\partial\theta_l}\right)^\top A_l^\top\delta.
\]

A local broadcast update replaces \(A_l\) with a matrix \(F_l\). Its reverse differentiation stops at the module's input. “Local” here permits differentiation through that module's convolution, activation and pooling; it does not mean that derivatives disappear everywhere.

With centered statistics computed from the same forward batch,

\[
C_l^{\mathrm{own}}=\widehat{\operatorname{Cov}}(q_l,u_l)=A_l\widehat\Sigma_l,
\qquad
\widehat\Sigma_l=\widehat{\operatorname{Cov}}(u_l,u_l).
\]

This is an empirical algebraic identity. It needs neither Gaussian codes nor an infinite sample. Constant readout biases disappear under centering. It remains valid at each step if the readout changes between steps, provided the statistics use that step's weights.

If \(\widehat\Sigma_l\) is invertible, then \(C_l^{\mathrm{own}}\widehat\Sigma_l^{-1}=A_l\), and the local module gradient equals BP in the isolated architecture. Reproducing that result is a correctness check. It is not a discovery that one method learned better than another.

For ridge correction,

\[
F_l^{\mathrm{own},\epsilon}
=C_l^{\mathrm{own}}(\widehat\Sigma_l+\epsilon I)^{-1}
=A_l\widehat\Sigma_l(\widehat\Sigma_l+\epsilon I)^{-1}.
\]

An eigenvalue \(\sigma_i\) is multiplied by \(\sigma_i/(\sigma_i+\epsilon)\). This quantifies the deviation from exact credit. With a pseudoinverse, \(F=A_lP\), where \(P\) projects onto the empirical activity subspace; this is not generally the full gradient. A rank-deficient code does not automatically make the missing parameter-gradient directions irrelevant.

Global-output covariance instead gives

\[
C_l^{\mathrm{global}}
=A_l\widehat\Sigma_l
+\widehat{\operatorname{Cov}}(z_0,u_l)
+\sum_{j\ne l}A_j\widehat{\operatorname{Cov}}(u_j,u_l).
\]

The base-head term matters even when that head is frozen: its output still varies across examples. In the isolated architecture, the additional terms are statistical associations without a parameter-mediated path from \(\theta_l\) to those other outputs. Inverse covariance correction cannot generally remove them.

Covariance correction is applied to the feedback matrix; it does not insert a jointly whitening feature transform into the forward network. Such a transform could itself couple modules. No derivative is taken through covariance estimation or the linear solve.

Two limits matter. First, positive semidefinite covariance weighting of a hidden signal does not guarantee descent after the local Jacobian pullback, batch aggregation and Adam transformation. Second, in a coupled network some associations with other outputs can accompany real indirect effects. Contribution isolation is not guaranteed to give a better approximation of total credit there.

**5. A synthetic factorial study will distinguish mixing from conditioning.**

Use a shared latent vector \(v\sim\mathcal N(0,I)\), independent noise \(\eta\sim\mathcal N(0,I)\), a fixed orthogonal \(R\), and fixed matrices \(A,B\):

\[
u=\Sigma^{1/2}v,\qquad
s=\rho Rv+\sqrt{1-\rho^2}\eta,\qquad
z=Au+Bs.
\]

For the derivative target, \(u\) and \(s\) are sibling inputs. Materialize their sampled values as independent autograd leaves, or let only a module producing \(u\) be trainable while the separate \(s(v,\eta)\) path is held fixed. The desired intervention derivative is \(\partial z/\partial u=A\).

**Do not implement \(s=\rho Ru+\cdots\) as a live differentiable child of \(u\) and still call \(A\) the full derivative.** That would introduce a true indirect path and change the question.

The population identities are

\[
C^{\mathrm{global}}=A\Sigma+\rho BR\Sigma^{1/2},
\qquad C^{\mathrm{own}}=A\Sigma,
\]

\[
C^{\mathrm{global}}\Sigma^{-1}-A=\rho BR\Sigma^{-1/2}.
\]

Proposed design: code dimension 32, ten outputs, \(\rho\in\{0,0.2,0.4,0.6,0.8,0.95\}\), and covariance condition numbers \(\kappa\in\{1,10,100\}\). Hold \(\operatorname{tr}(\Sigma)=32\); vary its eigenvalue spectrum and keep all draws paired across conditions. Use multiple fixed matrix/data seeds and a large independent Monte Carlo sample for population checks; compare batch-size-64 estimates to distinguish sampling noise from the identity.

Deliver curves for the known cross-path term, raw feedback error, corrected feedback error, ridge shrinkage, and error after a local parameter pullback. The empirical identities themselves should hold to numerical tolerance. Population predictions have sampling error.

At fixed \(B,R,\Sigma\), the population cross-path error norm scales with \(|\rho|\). The total uncorrected error
\[
A(\Sigma-I)+\rho BR\Sigma^{1/2}
\]
can show cancellation. Neither this norm nor final accuracy has an unconditional monotonicity guarantee. Separate plots of the components prevent a misleading demonstration.

Include a small supervised optimization example with fixed teacher targets as a secondary demonstration. Do not use synthetic accuracy in place of checking the known operator. Targets and matrix seeds must not be selected to favor a desired outcome.

**6. Version 1 uses isolated nonlinear modules on the current frozen ResNet.**

Reuse the [existing selected ResNet-20 source checkpoint](../runs/resnet20_cifar100_bp_s1/checkpoints/selected.pt). The three stage outputs have 16, 32 and 64 channels. Freeze all backbone weights, affine BN parameters and running buffers. This is stricter than the old all-layer ResNet transfer policy, which trained BN affine parameters.

For each stage output \(h_l\), define

\[
v_l=\operatorname{GELU}(\operatorname{Conv}_{3\times3,l}(h_l)),\quad
u_l=\operatorname{GAP}(v_l)\in\mathbb R^{32},\quad
q_l=A_lu_l.
\]

Use stride one, padding one and 32 output channels in each new convolution. Start with no module BN, dropout or extra normalization. GELU is a fixed implementation choice, not a proposed explanation of success. Use a shared base-head bias; contribution heads can be bias-free to avoid redundant output intercepts.

The prediction is the sum of the warmed target base head and the three contributions. Module outputs do not change any backbone stage or other module in version 1.

```mermaid
flowchart LR
    X[Image] --> H1[Frozen stage 1]
    H1 --> H2[Frozen stage 2]
    H2 --> H3[Frozen stage 3]
    H1 --> M1[Module 1]
    H2 --> M2[Module 2]
    H3 --> M3[Module 3]
    M1 -->|Linear contribution| Z[Sum: one prediction]
    M2 -->|Linear contribution| Z
    M3 -->|Linear contribution| Z
    H3 -->|Base head| Z
```

Warm-up freezes nonlinear modules and trains the base head and all contribution heads with the common global loss. A proposed default is 30 epochs of Adam at \(10^{-3}\), selecting the fixed last warm-up state rather than searching warm-up epochs. Initialize heads/modules reproducibly; do not start hidden learning with all contribution heads zero.

For the first mechanism experiment, freeze **both the base head and all contribution heads** after warm-up. Clone this exact anchor for every module-training arm, with identical batches and fresh, identically initialized optimizer states. Only the three nonlinear modules adapt. Base-head freezing removes another source of compensation, although its covariance with the modules remains present in global feedback.

A later joint-readout experiment restarts all arms from the same original warm anchor and permits readouts and modules to co-adapt. It must not initialize each arm from its own best fixed-readout endpoint.

Feature caching is valid for isolated, frozen-backbone runs. Cache maps with checkpoint, sample-identity, preprocessing and split hashes. Fit no transform on pooled training/stopping/scoring data. Disable backbone-feature caching once coupling makes those features depend on trainable modules.

**7. The first screen contains a two-by-two feedback comparison and a matched BP reference.**

| Arm | Feedback used at code \(u_l\) | Interpretation |
| --- | --- | --- |
| BP | Full task gradient on the same isolated architecture | Reference for module learning with the fixed heads |
| Global, raw | \(C_l^{\mathrm{global}}\) | Both activity covariance weighting and cross-path associations remain |
| Global, corrected | \(C_l^{\mathrm{global}}(\widehat\Sigma_l+\epsilon I)^{-1}\) | Conditions the code directions; retains cross-path terms and ridge bias |
| Contribution, raw | \(C_l^{\mathrm{own}}\) | Removes other contributions from the estimator; retains activity covariance weighting |
| Contribution, corrected | \(C_l^{\mathrm{own}}(\widehat\Sigma_l+\epsilon I)^{-1}\) | Regularized direct-credit reference; exact only under the special unregularized full-rank conditions |

The literal \(A_l^\top\delta\) direct signal is also available as a diagnostic reference. In version 1 it equals BP and does not need another tuned accuracy arm. Use it to test the covariance implementation, not secretly as a fallback for a failed solve.

Use synchronous, current-batch moments for the initial factorial screen. Every arm uses the same batch statistic convention, float64 moment/solve arithmetic and float32 model parameters. This is an intentional change from historical EMA OCF. After identifying a mechanism, compare synchronous and EMA estimates in a separate declared experiment.

Proposed correction: \(\epsilon=10^{-3}\operatorname{tr}(\widehat\Sigma_l)/32\), with a documented numerical floor. Keep the same correction setting for global and contribution arms. Record eigenvalues, effective/numerical rank, the floor and solve residual. Use a stable solve, not an explicit matrix inverse. A correction-strength sensitivity check is separate from the initial rate screen.

Batch size 64 is larger than code width 32, but this does not guarantee full rank. Merge a final undersized batch into the preceding batch so all arms see exactly the same examples without an avoidable rank-eight tail batch. Keep a full-rank synthetic, zero-ridge test for exact equality and explicit rank-deficient tests for the projected case.

Use the exact loss derivative, with its sign and normalization, for all signals. Do not silently carry over historical OCF's extra hidden coefficient or introduce method-specific gradient normalization. Any later norm-matching control is separately labelled.

The three capacity controls are:

| Control | Question answered |
| --- | --- |
| Base/head-only | How much can the original final-stage features support? |
| Multistage linear | Does exposing pooled features from the same three stages already explain the gain? |
| Frozen nonlinear modules, readouts trainable | Do random nonlinear module features plus readout optimization explain the gain? |

Also report the unchanged common module-training anchor. In the fixed-readout mechanism phase it is the exact no-module-adaptation control. The readout-only capacity controls can continue optimizing their heads with a declared budget; they are stronger practical comparisons, not additional identical-anchor module-learning arms.

For the multistage linear and frozen-module features, a solved ridge readout with train-only centering and stopping-selected regularization is a useful diagnostic of readout optimization. Distinguish its regularization grid from the feedback-correction parameter. Historical full-BP ResNet accuracy provides context, but is not the primary matched-architecture comparator.

**8. Discovery, selection and confirmation remain separate.**

Proposed initial settings reuse the protected CIFAR-10 training partition: 500 examples per class for adaptation, 5,000 stopping examples and 5,000 scoring examples, with disjoint identities. Use source seed 1 and target seed 43 for the first exploratory screen; both are already inspected settings. No claim of independent confirmation follows.

Use MSE initially for continuity, Adam with no weight decay, 40 module-training epochs, and evaluation at epoch zero and every two epochs. Epoch zero is eligible for stopping in every new arm, unlike the historical ResNet pilot. Report when no adaptation is selected.

The proposed common module-rate grid is \(10^{-5},10^{-4},10^{-3}\). A training-only smoke may expose a numerical or movement-scale defect; any grid change must be recorded before validation inspection. Give all five learning arms the same initial three-rate budget. Choose each arm's recipe using stopping accuracy only, ties to the smaller rate; choose the earliest best stopping epoch.

Run BP's three rates and the capacity controls first. Complete the remaining twelve feedback runs only if the BP gate below passes. The full module screen therefore has 15 trajectories per cell, plus shared warm-up and separately identified readout controls. Diagnostic zero-ridge checks are not extra tuned competitors.

Store scoring predictions but keep scoring comparisons out of recipe selection. Inspect the full scoring report after selection. A later decision influenced by those scores is exploratory and requires a new configuration and new confirmation cells. Numerical failures remain visible; do not discard failed seeds when choosing a recipe.

The decision rules are:

| Observation | Decision |
| --- | --- |
| Exact-gradient identity/locality checks fail | Repair the implementation before scientific runs |
| Fixed-readout BP cannot reduce training loss and improve stopping accuracy over the common anchor | Stop the fixed-readout feedback grid. A predeclared BP-only joint-readout diagnostic can determine whether frozen heads imposed the limitation |
| BP improves the anchor but cannot beat a well-trained frozen-module/readout control | Useful nonlinear adaptation has not been demonstrated; do not advance a practical architecture claim |
| Contribution isolation reduces operator error but not learning/accuracy | Report the distinction; do not claim it explains training performance |
| Isolation does not give the predicted operator change at fixed weights | Revisit the estimator, structural assumptions or implementation |
| Only unregularized corrected contribution feedback matches BP | Expected algebraic positive control; insufficient evidence for a new method |
| A useful covariance rule improves over capacity controls and approaches matched BP | Lock recipes for fresh-target confirmation; then evaluate joint readouts and coupling |
| Best learning rate lies at a grid edge | Mark tuning unresolved; any bounded extension is explicitly adaptive and precedes recipe lock |

“Within one percentage point of BP” is a proposed practical screening target, not a declaration of statistical equivalence from one cell. Pair it with improvement over the relevant frozen control. Fix any later equivalence/noninferiority margin and inferential test before confirmation.

First confirm on new target seeds with the same source to test conditional repeatability. Then add independently trained source seeds and independent module initialization seeds; declare which factors are crossed. Source seeds, target draws, module initializations and shared evaluation images are different dependence levels.

Do not treat all crossed source/target cells as independent observations. Report per-source and per-target summaries; use an analysis matched to the intended population. With a small fixed source set, target-blocked intervals are conditional on those sources and the evaluation examples. More seeds do not turn reused evaluation images into an untouched assessment.

**9. Joint readout learning tests whether the clean result survives co-adaptation.**

After the fixed-readout mechanism screen, restore the shared warmed anchor and train readouts together with modules. Use the same global objective and exact local head gradients for every rule. Each batch's feedback is computed before any parameter is updated, using the same forward state.

A moving readout does not break the same-batch identity \(C^{\mathrm{own}}=A\widehat\Sigma\). EMA statistics, however, mix past \(A\)'s and past features, so exact recovery is no longer implied. Diagnose this explicitly rather than calling every discrepancy a covariance-conditioning effect.

First repeat the relevant synchronous comparisons, then introduce an EMA arm with its decay and calibration fixed before scoring. Record current-batch identities, EMA error relative to the current \(A\), code drift and readout drift. Positive results in the fixed-head phase do not substitute for this practical check.

**10. Version 2 introduces controlled interaction while preserving direct prediction routes.**

Let \(B_1,B_2,B_3\) be the frozen backbone stages, including the stem in \(B_1\). Retain the spatial module map \(v_l\), not just its pooled code. At the first two stage boundaries define

\[
h_1=B_1(x),\quad
\widetilde h_l=h_l+\gamma b_lP_lv_l,\quad
h_{l+1}=B_{l+1}(\widetilde h_l),\quad l=1,2.
\]

Here \(P_l\) is a **fixed** channel projection from the 32 module channels to the corresponding backbone channels. Its weights, seed and normalization are shared across learning rules. There is no new trainable projection whose only credit route would be an indirect path. Module 3 remains terminal. Each module still contributes \(A_l\operatorname{GAP}(v_l)\) directly to the final sum; the base head reads \(h_3\).

Fix scale constants on a designated training-only calibration subset at the isolated warm anchor:

\[
b_l=
\frac{\operatorname{RMS}(h_l^0)}
{\max(\operatorname{RMS}(P_lv_l^0),\tau)}.
\]

Record the floor \(\tau\), forbid a degenerate calibration, and then freeze \(b_l\). The requested \(\gamma\) expresses an anchor-relative feature scale, not an exactly maintained per-batch ratio. Report the realized ratios throughout training. Avoid dynamic batch normalization of the injection in this first test because it would introduce additional derivatives and batch dependence.

Proposed sweep: \(\gamma\in\{0,0.05,0.1,0.2,0.4,0.8\}\). These are exploratory design values, not theoretical transition points. Validate numerical behavior on training inputs before locking the sweep.

Start each coupling level from the same underlying isolated warm weights and frozen scales; the forward prediction will differ with \(\gamma\). Within each level, BP and all local arms share exactly the same anchor and computation. Record initial accuracy/loss and the frozen predictor at every level before attributing any deterioration to learning.

The first coupling mechanism study uses frozen readouts, followed by a separately declared joint-readout replication. Do not quietly re-warm the heads separately at each coupling level and call the result a coupling-only intervention. A per-level re-warm could be a later practical control.

Full BP must differentiate through later frozen backbone stages to obtain earlier modules' indirect effects. Freezing backbone parameters does not authorize detaching those operations in the BP arm. Local execution has the same numerical forward pass but detaches dependencies between modules and through intervening backbone computation when assigning local gradients.

Repeat the useful factorial comparisons, and add a **literal exact-direct-credit arm** using \(A_l^\top\delta\). This arm now differs from full BP. It separates error in estimating the direct signal from the deliberate omission of indirect credit.

For a common checkpoint and minibatch, define parameter gradients

\[
g_l^{\mathrm{full}}
=g_l^{\mathrm{direct}}+g_l^{\mathrm{indirect}},
\quad
g_l^{\mathrm{indirect}}
=g_l^{\mathrm{full}}-g_l^{\mathrm{direct}}.
\]

Compute the direct term through pooling and the local module, using the detached global output derivative. With spatial-map injection, the indirect derivative is with respect to that map and its parameters; do not pretend all indirect dependence passes through the pooled code \(u_l\).

The identity \(C_l^{\mathrm{own}}=A_l\widehat\Sigma_l\) still holds. Coupling does not destroy the identifiable direct path. It makes direct credit potentially incomplete for optimizing the full task.

**11. Locality tests and BatchNorm controls are essential to interpreting coupling.**

Required locality checks:

1. BP and detached local execution produce identical forward logits for the same state and input, at zero and nonzero coupling.
2. In the isolated full-rank, zero-ridge case, contribution-derived local parameter gradients match independently computed BP gradients, including bias, pooling and loss normalization.
3. With nonzero coupling, set \(A_1=0\), use fresh current statistics, and construct a case with nonzero BP indirect gradient. Contribution-specific raw/corrected feedback and literal direct credit must give zero module-1 task gradient.
4. Inspect raw gradients for that test with no optimizer history or decay. An Adam update can persist from old moments even when a new gradient is zero. Old EMA feedback can also persist after zeroing a readout.
5. The global-covariance arm is allowed to give a nonzero signal in this example. That alone is not an autograd leak. Verify its gradient against an independently formed local surrogate and verify that derivatives cannot reach other modules' parameters.
6. Backbone parameters and BN buffers remain unchanged for every version-1/version-2 learning arm; diagnostics do not alter RNG, model state or optimizer state.

For BN and forward shift, keep all pretrained statistics and affine parameters frozen in the primary experiment. Measure injection RMS ratios, downstream activation means/variances, deviations relative to stored BN statistics, feature change on fixed training probes, and initial versus trained losses at each coupling level.

If both BP and local rules fail as coupling increases, the result is consistent with a harmful forward perturbation or unsuitable architecture. If full BP remains useful while exact-direct credit fails on the identical forward network, omitted indirect credit becomes a stronger explanation. Tuning, optimizer effects and generalization still need examination.

If distribution shift appears decisive, a later training-only BN-recalibration control can be applied identically to all methods. Treat it as a separate intervention with its own anchor and configuration, not a silent repair to the original sweep.

**12. Gradient magnitude alone will not provide a universal failure threshold.**

At common checkpoints, record

\[
r_l=\frac{\|g_l^{\mathrm{indirect}}\|}
{\|g_l^{\mathrm{direct}}\|},
\qquad
c_l=\cos(g_l^{\mathrm{direct}},g_l^{\mathrm{indirect}}).
\]

Report zero-norm cases explicitly rather than hiding them behind an arbitrary ratio. For an ordinary small gradient step along \(-g_l^{\mathrm{direct}}\), at a differentiable point,

\[
\langle g_l^{\mathrm{full}},g_l^{\mathrm{direct}}\rangle
=\|g_l^{\mathrm{direct}}\|^2(1+r_lc_l).
\]

Consequently, \(r_l<1\) is sufficient for a positive descent inner product when the direct gradient is nonzero, but it is not necessary. Large indirect credit can reinforce the direct direction. No general accuracy threshold at \(r=1\) follows.

If an estimated local gradient is \(\widehat g_l=g_l^{\mathrm{direct}}+e_l\), let \(a_l=\|e_l\|/\|g_l^{\mathrm{direct}}\|\). Cauchy–Schwarz gives the conservative sufficient condition

\[
r_l+(1+r_l)a_l<1
\quad\Longrightarrow\quad
\langle g_l^{\mathrm{full}},\widehat g_l\rangle>0.
\]

These are elementary local bounds, included to guide diagnostics. They are not convergence, generalization or Adam guarantees, and they are not claimed as novel theory. Measure the actual optimizer displacement \(\Delta\theta_l\) and its descent inner product \(-\langle g_l^{\mathrm{full}},\Delta\theta_l\rangle\) as well.

A useful later predictive result would show that measured estimator error and omitted-credit geometry explain behavior across coupling levels and predict held-out architectures or tasks. A threshold fitted after seeing one sweep is a hypothesis until independently tested.

**13. Reporting must separate operator fidelity, learning, generalization and resources.**

| Level | Required measurements |
| --- | --- |
| Feedback operator | Same-batch \(C^{\mathrm{own}}-A\widehat\Sigma\) residual, global/own difference, corrected error relative to \(A\), covariance spectrum/rank, ridge scale and solve residual |
| Module gradients | Full/direct/indirect norms, direct–indirect angle, local–full cosine and relative error, zero-gradient counts |
| Optimizer | Actual step norm, step descent inner product, cumulative parameter path length if measured, endpoint displacement separately |
| Learning | Global training MSE and accuracy, stopping/scoring curves, selected epoch, selected no-adaptation counts and all failures |
| Representation | Module-code distributions, contribution magnitudes, realized coupling RMS, backbone feature drift and downstream BN-related shift |
| Resources | Trainable parameters, peak GPU allocated and reserved memory, steady-state step time, wall time and calibration/cache overhead |

Compute scientific BP diagnostics on fixed training probes at declared intervals; they must never supply training updates to a local arm. Store common-anchor comparisons as well as comparisons at each arm's own state. These answer different questions.

Measure resource use in a separate mode without oracle gradients or retained diagnostic graphs. Synchronize GPU timing, warm up kernels and reset peak counters. Use the same batch size, precision, caching/recomputation policy and evaluation schedule for matched comparisons. Include feedback statistics and solves in the local method's costs.

In the isolated architecture, matched BP also avoids a backward pass through the frozen backbone. Any memory reduction relative to full fine-tuning is initially an architecture effect. Coupling can create an additional advantage for refusing indirect reverse differentiation, but accuracy and resource use must be compared together.

**14. Implementation will extend the existing infrastructure through a separate study module.**

The current code already provides [ResNet construction and local sites](../src/ebd_credit/resnet.py), [protected-data training/reporting](../src/ebd_credit/resnet_study.py), [analysis checkpoints](../src/ebd_credit/analysis_checkpoints.py), and [representation probes](../src/ebd_credit/representation_probes.py). Its validator currently knows only the old head/BP/OCF protocol. Do not overload old arm names or silently alter historical execution.

The network, feedback, isolated study, geometry script, report script and tests below are now implemented. The initial configs are `configs/contribution/geometry.json` and `configs/contribution/isolated_screen.json`. Joint-readout covariance confirmation, scientific coupling and independent-confirmation configurations remain pending; coupling currently supports locality tests.

| Path | Responsibility |
| --- | --- |
| `src/ebd_credit/contribution_network.py` | Stage taps, three module maps/codes, additive predictions, frozen readouts and later fixed-projection coupling |
| `src/ebd_credit/contribution_feedback.py` | Global/own covariance, ridge solves, exact-direct diagnostics and local gradient assignment |
| `src/ebd_credit/contribution_study.py` | Versioned validation, common anchors, warm-up/mechanism/joint phases, selection and resource modes |
| `scripts/check_contribution_geometry.py` | Synthetic correlation/conditioning study and analytic-error plots |
| `scripts/run_contribution_study.py` | Synthetic smoke and explicitly selected study protocols |
| `scripts/report_contribution_study.py` | Paired contrasts, all failures, dependency-aware summaries and confirmation locks |
| `configs/contribution/` | Separate synthetic, fixed-readout, joint-readout, coupling and confirmation configurations |
| `tests/test_contribution_network.py` and `tests/test_contribution_feedback.py` | Forward identity, gradient equality, rank/ridge behavior and locality checks |
| `tests/test_contribution_study.py` | Split restrictions, stopping-only selection, frozen state, provenance and synthetic end-to-end execution |

Reuse utilities where their assumptions fit. Add a small public stage-feature interface only if necessary, with unchanged old forward behavior. Keep the current ResNet/CNN protocols and numerical defaults intact.

Implementation order is geometry/feedback tests, version-1 forward model, readout warm-up, fixed-readout runner and controls, saved reports, joint-readout mode, and only then coupling. Each step has an independently inspectable artifact.

Save protocol/code hashes, data IDs, module/readout initialization hashes, calibration indices, precision, correction settings and all coupling constants. Save initial, stopping-selected and final model states, selected/final prediction arrays and diagnostic records. Existing analysis checkpoints are not optimizer-resume states; either retain fresh-directory-only execution or explicitly implement complete optimizer/statistics/RNG resume before advertising it.

Any dependent launch queue must stop when a prerequisite fails. Numerical failures are reportable outcomes; unexpected errors stop the affected stage. Do not auto-expand grids, alter module width or open assessment evaluation to obtain a positive result.

**15. Milestones make the amount of work depend on evidence.**

| Milestone | Deliverable | Requirement to proceed |
| --- | --- | --- |
| M0: specification and prior art | This overview, reviewed equations, draft config schema and comparator inventory | Distinguish proposed claims from existing results |
| M1: geometry | Synthetic curves and exact/ridge/rank/locality checks | Identities and derivative targets agree |
| M2: useful module capacity | Common warm anchor, BP rate screen and the three readout controls | BP demonstrates useful nonlinear adaptation under the stated scope |
| M3: fixed-readout mechanism | Five-arm factorial screen and component-error decomposition | Identify what changes learning; a BP-equivalent identity alone does not pass the novelty gate |
| M4: repeatability and co-adaptation | Fresh-target confirmation, additional module seeds, joint-readout and subsequent tracking checks | Useful behavior survives beyond the inspected discovery cell |
| M5: controlled coupling | Forward-shift controls, full/direct credit decomposition and matched BP resource measurements | Separate omitted-credit effects from architectural damage |
| M6: generality | Independent source seeds, another architecture/task, faithful relevant comparators and held-out predictions | Demonstrate a mechanism beyond the original CIFAR cell |
| M7: final claim test | Frozen recipes, selected claims and assessment protocol | Assessment access remains separate and occurs only after the final design is fixed |

A first screen is 15 module trajectories plus controls; a six-level coupling sweep can be much larger. Limit the initial coupling set to the diagnostic references and variants needed to test the surviving mechanism, with that choice documented before its scores are inspected. Estimate wall time from a real smoke-run throughput measurement; the old ResNet runtime is not a reliable estimate for new caching, solves and diagnostic costs.

The old [stage-3B draft](OCF_STAGE3B_PROTOCOL.md) tests the original CNN claims. It is not automatically the final assessment protocol for the new architecture. Keep both questions distinct and preserve the assessment partition while the new direction is being developed.

The fc3 activation/bias/reinitialization interventions, additional EBD-source replications and the old ResNet lower-rate extension remain valid separate questions. They are not prerequisites for the new prototype and are not silently scheduled by this plan.

**16. Prior art defines what a credible contribution must add.**

The following primary sources were checked while preparing this document. This is a focused positioning review, not a completed systematic novelty review.

| Work | Relevance and implication |
| --- | --- |
| [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385) | Motivates architecture/optimization co-design. Its contribution addresses optimization of depth more broadly than the shorthand “fixing vanishing gradients” |
| [Direct Feedback Alignment](https://papers.neurips.cc/paper_files/paper/2016/hash/d490d7b4576290fa60eb31b5fc917ad1-Abstract.html) | Direct output-error broadcasts are established; they are not the proposed novelty |
| [Side-Tuning](https://arxiv.org/abs/1912.13503) | Additive trainable side networks with an unchanged pretrained network are established |
| [Ladder Side-Tuning](https://arxiv.org/abs/2206.06522) | Uses a separate network receiving intermediate backbone features and avoids backbone backpropagation; a crucial architecture and resource comparator |
| [Training Neural Networks with Local Error Signals](https://proceedings.mlr.press/v97/nokland19a.html) | Layerwise supervised learning is established. Our proposed modules instead receive the derivative of one global loss |
| [Decoupled Neural Interfaces using Synthetic Gradients](https://proceedings.mlr.press/v70/jaderberg17a.html) | Learned gradient predictors already decouple training. The proposed covariance estimator has a different information source and does not train such a predictor |
| [Feedback-Weight Matching, ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/e64d114a4f858be58edfdd5cb94c0f0b-Abstract-Conference.html) | Directly relevant work on DFA fine-tuning of BP-pretrained fully connected networks; must be considered before claiming a new solution to broadcast fine-tuning |
| [GrAPE, ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/2b1c608556ce011d3a3381fe0c527136-Abstract-Conference.html) | Combines forward-mode Jacobian information, local alignment and occasional BP anchors. Compare accuracy and allowed information explicitly rather than calling every feedback method equally local |
| [Conditioned DFA, July 2026 preprint](https://arxiv.org/abs/2607.18574) | Separates activity/error conditioning effects. Covariance conditioning alone is not an unoccupied contribution |

Faithful comparator work requires reading full methods, checking official code and reproducing the appropriate published setting before naming a port as that method. Some methods target different architectures or permit information that this prototype excludes; record those differences instead of forcing a misleading leaderboard.

The potentially useful contribution is a combination of structural analysis, controlled architectural intervention and generalizable evidence. The isolated construction and covariance identity alone are not enough. A stronger result would show when recoverable direct credit remains sufficient despite indirect interactions, and predict when it ceases to be sufficient on a new architecture or task.

A practical method claim additionally needs competitive performance against matched BP and relevant side/adaptation methods, with resource measurements that include all feedback costs. Matching BP by algebraically recovering its local gradient is not evidence of a unique optimization or memory advantage.

If the mechanism does not survive, report that outcome. The existing transfer analysis remains useful, and a well-controlled negative architecture result can delimit the proposal. Do not preserve an attractive narrative by relabelling failed primary questions as successes.

**17. Current delivery status includes M1 completion and the first scientific launch.**

The [implementation record](OCF_CONTRIBUTION_IMPLEMENTATION_20260919.md) documents 136 passing tests, a completed CUDA smoke and 108 passing synthetic geometry settings. The isolated contribution-network screen launched on 19 September with a stopping-only BP gate and a declared joint-readout BP fallback. Its manifest and final report determine which scientific stages completed.

The next research decision follows the BP capacity check and, if it passes, the four covariance arms. Scientific coupling, independent confirmation and assessment remain separate pending stages.
