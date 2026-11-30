**ResNet-20 generality screen — 18 September 2026**

**Result:** the tested per-convolution OCF port does not improve this BP-pretrained ResNet. Every OCF rate in the screen finishes below head-only at its stopping-selected checkpoint. Selected OCF scores **65.44%**, head-only **67.30%**, and selected BP **80.64%** on the scoring half. OCF is **1.86 points below head-only** and **15.20 below BP**. This is one source seed and one target seed; OCF's selected rate is the smallest tried, so the lower-rate boundary remains unresolved.

**Runs and selection**

- [Source run](../runs/resnet20_cifar100_bp_s1): BP-pretrained CIFAR ResNet-20, source seed 1, 160 epochs. Its earliest best evaluated source checkpoint is epoch 155, at **67.82% CIFAR-100 development accuracy**; the final epoch scores 67.56%.
- [Transfer screen](../runs/resnet20_transfer_screen): target seed 43, 500 CIFAR-10 training examples per class, and disjoint stopping/scoring halves of 5,000 examples each, all from the protected training partition. The assessment partition is untouched.
- The common warmed-head anchor scores 68.10% stopping / 66.20% scoring before any adaptation arm. All 13 arms use the same anchor, target examples and batch order. Transfer loss is MSE; BN running statistics are frozen, and BN affine parameters train with the backbone in BP and OCF.
- Per-arm stopping selects the earliest highest-stopping-accuracy epoch after epoch zero. Recipe selection uses stopping accuracy only. BP selects `3e-4`, an interior rate; OCF selects `1e-5`, the grid's lower endpoint. BP at `1e-4` has a slightly higher scoring accuracy, but it was not selected by the prescribed rule.
- Source and all 13 transfer arms completed, with no non-finite failures. This does not imply good performance: several high-rate OCF arms collapse in accuracy while remaining finite.
- The queue completed at approximately 17:48 Dubai time, about 29 minutes after launch: 13 minutes for source training and 16 for transfer/reporting. Fresh-seed confirmation has not run.

**Full screen**

Accuracies are percentages. Training MSE is evaluated at the stopping-selected checkpoint; final scoring accuracy is at epoch 40.

| Rule / body rate | Selected epoch | Stopping | Scoring | Training MSE at selection | Final scoring |
| --- | ---: | ---: | ---: | ---: | ---: |
| Head-only | 30 | 69.40 | 67.30 | 0.05587 | 67.16 |
| BP `1e-5` | 36 | 77.98 | 76.58 | 0.03369 | 77.16 |
| BP `3e-5` | 40 | 80.22 | 79.66 | 0.01853 | 79.66 |
| BP `1e-4` | 20 | 80.92 | 80.78 | 0.01268 | 78.96 |
| **BP `3e-4`, selected** | **10** | **81.26** | **80.64** | **0.01273** | **79.48** |
| BP `1e-3` | 20 | 81.18 | 79.58 | 0.00167 | 78.40 |
| BP `3e-3` | 28 | 63.14 | 62.48 | 0.01820 | 61.34 |
| **OCF `1e-5`, selected** | **4** | **67.82** | **65.44** | **0.05779** | **54.80** |
| OCF `3e-5` | 2 | 65.12 | 63.08 | 0.06039 | 52.86 |
| OCF `1e-4` | 8 | 63.14 | 62.80 | 0.07527 | 31.96 |
| OCF `3e-4` | 2 | 64.42 | 63.30 | 0.06630 | 23.48 |
| OCF `1e-3` | 2 | 34.94 | 35.02 | 0.12241 | 22.14 |
| OCF `3e-3` | 24 | 26.32 | 24.98 | 0.09168 | 9.36 |

**Training behavior and interpretation**

Selected BP improves scoring accuracy over head-only by **13.34 points**. The backbone supports useful target adaptation under BP.

Even the lowest tested OCF rate progressively worsens training fit: training MSE rises from **0.05654 at the common anchor** to **0.05779 at epoch 4** and **0.07997 at epoch 40**. Scoring accuracy falls from 66.20% initially to 65.44% at its selected epoch and 54.80% at epoch 40. This is not the earlier EBD-source pattern of worse training fit paired with better validation accuracy. In this pilot BP is better on both criteria.

Epoch zero was excluded from stopping for every arm by the declared protocol. Its stopping and scoring accuracies are both higher than those of the selected OCF checkpoint; allowing an explicit no-adaptation choice would therefore soften OCF's reported degradation, without creating evidence of useful OCF adaptation.

The result weakens a broad practical claim for the current OCF rule. It does not contradict the +1.14-point finding conditional on the original three EBD sources. This ResNet is BP-pretrained, and the architecture, source recipe and BN behavior differ from the original CNN. EBD-pretrained ResNets remain unimplemented, so this is not a second-architecture replication of the EBD-source interaction.

The OCF rate optimum is not bracketed. The bounded next design check would extend downward to `1e-6` and `3e-6` on this same discovery cell, with all other settings fixed, before locking a fresh-seed confirmation. Such an extension would be explicitly adaptive and exploratory. Smaller rates might reduce damage toward the head-only result; that would establish stability at smaller steps, not an accuracy advantage. No such extension was launched as part of this results review.

**Artifact checks performed**

- Verified archived implementation hashes and recorded protocol hashes.
- Loaded and checksum-verified all 39 transfer checkpoints: initial, selected and final for each arm.
- Verified identical initial model hashes across all arms, selected epoch consistency with stopping-only selection, and selected checkpoint model hashes.
- Recomputed stopping/scoring accuracies from the saved selected prediction arrays; labels and selection epochs agree across artifacts.
- Checked that BN running buffers remain fixed through selected and final states, and that head-only leaves the complete backbone unchanged.
- Checked source checkpoint provenance against the source run and transfer anchor, and pairwise-disjoint target/stopping/scoring sample identities.

These checks support consistency of the implemented experiment, not universal correctness of the residual OCF formulation. Local-gradient and checkpoint behavior also have the tests documented in the [pilot specification](RESNET_GENERALITY_PILOT.md). There is no independent confidence interval from this single target cell, and no assessment-set result.
