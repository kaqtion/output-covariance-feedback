**Output-covariance feedback replication, stage 1 — fixed before execution, 12 September 2026**

The [exploratory probes](EBD_EXPLORATORY_TRANSFER_PROBES.md) suggested that native EBD cannot adapt BP-pretrained CNN features, while output-covariance feedback (OCF), a local rule derived from EBD's broadcast statistic, can. This stage tests that under a declared protocol with independent backbone seeds, target seeds and the complete CIFAR-10 development partition. It is a screen, not a locked confirmation.

**Method under test**

For hidden block k, OCF tracks F_k = EMA(ŷ h_kᵀ) − EMA(ŷ) EMA(h_k)ᵀ with decay 0.99, initialized from the target training subset at the post-warmup anchor. F_k replaces native EBD's error/activity correlation in EBD's local weight gradient: ReLU mask, broadcast signal `e @ F_k`, incoming activity ([`feedback.py`](../src/ebd_credit/feedback.py)). Hidden gradients are scaled by 0.1; the readout receives the mean-MSE gradient. Each layer uses its own activity and the broadcast output and error; no downstream weights, derivatives, weight transport or injected noise are used.

**Backbones**

Three BP runs on the protected CIFAR-100 training partition via `scripts/run_ebd_source.py` and [`configs/source/cifar100_bp_backbone_s{1,2,3}.json`](../configs/source/): seeds 311/321/331, 25,000 updates (10 epochs of 40,000 examples), batch 16, constant learning rate `1e-4`, Adam with coupled weight decay `1e-5`, float64, frozen zero biases, mean MSE, no augmentation, native convolutions. The final checkpoint is used without selection. Seed 311's step-0 checkpoint is the paired random-backbone control. Full CIFAR-100 development accuracy is recorded for each backbone and is not used for any choice.

**Target cells**

- CIFAR-10, 100 training examples per class drawn by the protected stratified sampler; target seeds 1, 2, 3.
- A new readout drawn from a seed-specific generator, identical across arms within a cell; 30-epoch head warmup on frozen features (Adam `1e-3`, weight decay `1e-5`).
- Every arm starts from that post-warmup anchor with fresh Adam state and runs 10 epochs of complete batches of 16 in a shared, seed-derived order; betas .9/.999, epsilon `1e-8`, coupled weight decay `1e-5`; float64.
- Nine BP-backbone cells and three random-backbone cells. Resumed cells must reproduce the stored anchor hash exactly.

**Arms**

| Arm | Hidden-layer rule | Learning rates |
| --- | --- | --- |
| `head_only` | frozen; readout continues training | `1e-4` |
| `bp` | backpropagation | `1e-5`, `3e-5`, `1e-4` |
| `ocf` | tracked centered Cov(ŷ, h) | `1e-5`, `3e-5`, `1e-4` |
| `dfa` | fixed Gaussian feedback, rows of unit expected norm | `1e-5`, `3e-5`, `1e-4` |
| `ebd_native` | native EBD: random histories, memory .99999, native hidden regularizers, readout covariance `2e-9` | `1e-5`, `3e-5`, `1e-4` |
| `restore` (hybrid) | exact own-surrogate EBD gradient, calibrated histories, memory .99, hidden regularizers off | `1e-5` |

Random-backbone cells run `head_only`, `bp` and `ocf` at all three rates.

**Measurements**

Accuracy, MSE, macro F1 and macro AUC on the complete 5,000-example CIFAR-10 development partition at epochs 0, 1, 2, 5 and 10; final scores; hidden activity on the first 500 development examples; relative weight displacement per layer; training time and peak allocation. At each BP-backbone anchor, cosines with the task gradient over four training batches of 64 for OCF, EBD centered/uncentered/native-random matrices, the EBD label term −Cov(y, h), DFA and the exact EBD surrogate gradient, with a check that the centered EBD signal equals OCF plus the label term. Assessment and official test data are never loaded.

**Declared analysis**

1. **Primary:** `ocf_lr1e-5` minus `head_only` on final development accuracy, paired over the nine BP cells. Supported if the mean is at least +1.0 point and positive in at least 7 of 9 cells.
2. **EBD failure replicates** if every `ebd_native` arm's mean final accuracy is below `head_only`.
3. **Mechanism is consistent** if, averaged over BP cells, OCF's cosine is positive in all four hidden blocks and the EBD label term's cosine is negative in at least three.

Secondary: every learning rate for every rule, marking the best-on-development rate as optimistic selection; OCF against BP at matched rates; DFA; restoration; random-backbone cells as the value of pretraining and a test of OCF without pretrained features.

**Limits and next stage**

Three backbone seeds with three nested target seeds; the CIFAR-10 development partition has been used before; 10-epoch backbones are modest representations; effects near one point are small. Stage 2 is declared only after stage 1: 500 examples per class at selected rates, EBD-pretrained backbones, a direct Kolen–Pollack comparator and displacement stabilizers.

**Execution**

```powershell
.\.venv-gpu\Scripts\python.exe scripts/run_ebd_source.py --protocol configs/source/cifar100_bp_backbone_s1.json --method bp --output runs/bp_backbone_cifar100_s1 --device cuda
.\.venv-gpu\Scripts\python.exe scripts/run_transfer_screen.py --protocol configs/transfer/ocf_replication_stage1.json --output runs/ocf_replication_stage1 --device cuda
.\.venv\Scripts\python.exe scripts/report_transfer_screen.py runs/ocf_replication_stage1
```

Repeat the first command for seeds 2 and 3. The screen resumes an interrupted output directory only with identical protocol and code, skipping completed arm records.
