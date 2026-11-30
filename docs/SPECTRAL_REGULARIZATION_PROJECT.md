# Beyond Gradient Alignment: Broadcast Feedback as Implicit Spectral Regularization

**Project description, 21 September 2026.** This replaces the feedback-compatibility direction, which [closed](P3_RESULTS_20260921.md) when its predictor failed prospectively. It is the sixth framing of this project and is intended to be the last: unlike the previous five it does not require the local rule to win.

---

## 1. The claim

> Improving the *accuracy* of the credit a local rule assigns can make generalization **worse**. What separates a local rule that helps from one that hurts is the **implicit spectral regularization** its update imposes — specifically, how the activity covariance reweights the update across eigendirections.

The five previous directions all needed output-covariance feedback (OCF) to beat backpropagation somewhere defensible. It does, but only on weak pretrained representations, which is the least interesting regime. **This framing survives OCF losing.** Where OCF loses becomes evidence for the mechanism rather than a failure of the project.

## 2. Why not simply "gradient alignment is misleading"

That headline is not available. A June 2026 paper (*What Accuracy and Gradient Cosine Miss*) already argues that cosine similarity to backpropagation is an inadequate diagnostic for feedback-alignment methods, identifying reference-gradient collapse and layer aggregation as failure modes. Competing on "cosine is bad" invites the reviewer response that this is known.

The defensible distinction is narrower and stronger:

> Even when alignment is well defined and correctly measured, **increasing credit accuracy can degrade generalization**, and the variable that explains the direction of the effect is spectral, not angular.

The target is not that the literature is wrong. Alignment-based reasoning runs through feedback alignment, the "align then memorise" account of DFA (ICML 2021), convergence/implicit-regularization results (ICML 2024), and algorithms that optimize a cosine objective directly (GrAPE, ICLR 2026). The claim is that **alignment is neither a sufficient performance predictor nor a complete mechanistic explanation** — a much harder position to attack.

## 3. Theory

For a hidden layer feeding a linear readout, the covariance OCF tracks satisfies exactly

```
Cov(Wh, h) = W Σ ,    Σ = Cov(h)
```

so OCF is the gradient **right-multiplied by the activity covariance**. Verified numerically to ≤ 6.4 × 10⁻¹⁵ on all seven CNN backbones.

Two statements of care, because earlier drafts overstated both:

- **Not "the inverse of natural gradient."** K-FAC-style methods use inverse curvature factors on *both* the activation and the error side; Σ is one factor only. The accurate statement is that OCF weights activation eigendirections in the **opposite spectral sense** to whitening or the activation-covariance factor of K-FAC: multiplying by Σ emphasizes high-variance directions, where Σ⁻¹ equalizes or suppresses them.
- **Not "principal-component gradient descent."** Multiplying by Σ is a **soft eigenvalue weighting**, not a hard rank-*k* truncation. Early-stopped gradient methods admit a well-established spectral-filter interpretation, with eigenmodes progressing at different rates; the correct term here is **covariance-weighted spectral filtering**.

## 4. What the mechanism would explain

| Observation | Under covariance-weighted spectral filtering |
| --- | --- |
| conv2 moves 6× less than BP; higher training error; better validation | update energy confined to high-variance eigendirections |
| Replacing OCF with the more accurate `E[J]` optimized better, generalized worse (−3.13, 0/3) | removing Σ removes the filter |
| Σ⁻¹-corrected contribution rule reproduced BP's gradient (cos ≥ 0.97) **and** BP's accuracy | correction cancels the filter, so BP behaviour returns |
| Wins on weak features, loses on strong ones, ResNet, leaky | filtering helps when target-relevant signal lies in dominant directions and the tail is noise |

## 5. Experiments

Three, in this order. The first needs no new code and acts as a kill-switch.

### E1 — Crossing (no implementation, ~3 h)

The runner's `jacfb` rule already takes `precondition`, producing `E[J]` and `E[J]Σ` from **identical oracle credit with identical refresh**. Four rules × a weak backbone (`bp_tiny`, OCF +4.58) and a strong one (`bp_s1`, OCF −3.28):

| Credit | Spectral filter | Role |
| --- | --- | --- |
| OCF (approximate) | Σ | the original rule |
| oracle `E[J]` | Σ | filter isolated, credit improved |
| oracle `E[J]` | none | credit isolated, filter removed |
| BP (exact, per-example) | none | conventional reference |

**The result that matters is the sign reversal**, not a win anywhere: `E[J]Σ > E[J]` on the weak backbone and `E[J]Σ < E[J]` on the strong one. Credit information is then literally held constant and only the spectral transformation changes, which an alignment-only account cannot explain.

Each rule gets **its own rate grid**, calibrated first at 10 epochs. `E[J]` and `E[J]Σ` differ in norm by orders of magnitude, so a shared grid would be unfair — the same defect caught earlier with DFA. Per-arm rate selection is the rigorous answer to "Σ only won because the effective step size changed"; step-norm diagnostics (`step_relative_norm`, `step_descent_cosine`) are reported as evidence rather than imposed as a constraint.

### E2 — Spectral intervention on backpropagation (~1 day implementation)

Four norm-comparable filters applied to BP's own gradient `G`:

| Arm | Update | Tests |
| --- | --- | --- |
| BP | `G` | baseline |
| Σ-filtered | `G Σ` | the full proposed mechanism |
| rank-*k* | `G P_k` | top-subspace confinement alone |
| inverse-filtered | `G (Σ + εI)⁻¹` | the opposite spectral weighting |

Readings: if `GΣ` reproduces OCF's behaviour and raw BP does not, the phenomenon has been moved **entirely outside the biologically motivated rule**. If `GP_k` also reproduces it, confinement is the mechanism; if `GΣ` works and `GP_k` does not, the eigenvalue weighting matters specifically. If the inverse filter reverses the effect, the spectral account becomes hard to dismiss.

Implementation note: Σ at conv1 is 131,072², so `GΣ` must be applied implicitly through centred activity products (as `jacobian_feedback(precondition=True)` already does), `P_k` through the example-Gram eigenvectors (already implemented in `measure_anchor_predictors.py`), and the inverse through Woodbury on the low-rank structure.

### E3 — Blind spectral predictor (~2 days)

Preregister, before any new backbone runs, the fraction of target-gradient energy lying in the dominant activation subspace:

```
S_k = ||G U_k||²_F / ||G||²_F
```

with `U_k` the minimal set of covariance eigenvectors explaining 90% of activation variance — **threshold and definition fixed in advance**. High `S_k`: filtering preserves target-relevant update energy while suppressing tail motion, so filtering should help. Low `S_k`: useful signal sits in low-variance directions, filtering deletes it, so unfiltered credit should win.

Two predictors have already failed prospectively in this project. A third post-hoc statistic is worth nothing; a blind one is worth a great deal.

## 6. Contribution stack

1. Exact theory in the tractable readout setting: broadcast covariance induces `WΣ`.
2. Negative result: credit accuracy fails to predict generalization across controlled regimes.
3. Causal intervention: add/remove Σ with oracle credit held fixed (E1).
4. Spectral intervention: impose the same filtering on backpropagation and reproduce the phenomenon (E2).
5. Boundary condition: the benefit reverses as target-relevant information leaves the dominant covariance subspace.
6. Prospective evidence: a preregistered spectral statistic predicts the sign on unseen backbones (E3).

## 7. What already exists

Proposition 1 and its numerical verification; six backbones measured under a uniform outcome protocol; the `E[J]` vs OCF comparison on EBD features; the contribution-network result on a strong ResNet; the anchor-spectrum machinery; per-arm step diagnostics; and a full preregistration and audit apparatus. E1 requires no new code.

## 8. Falsification

- **E1 shows no sign reversal** → the spectral account is not carrying the effect; stop and write the mechanism up as a property of OCF alone.
- **E2's `GΣ` fails to reproduce the advantage** → the effect is not transferable outside the broadcast rule; the claim narrows from a principle to an observation about OCF.
- **E3 fails blind** → a third failed predictor; report and make no predictive claim.

## 9. Known limits, stated up front

Scale: CIFAR-10 at 500 images per class on a custom CNN whose source models reach 16–35% CIFAR-100, with absolute accuracies of 38–58%. This caps the venue regardless of the quality of the mechanism work, and it cannot be fixed without moving to strong backbones, where the effect is expected to vanish — which is itself the boundary condition the paper claims. The spectral-bias and implicit-regularization literature is large; the novelty is specifically about **local and broadcast rules**, not about preconditioning changing implicit bias in general.

## 10. Standing decision

No further search for an architecture where OCF happens to win. The entire experimental budget goes to E1, E2 and E3, which together decide whether this reframing is real.
