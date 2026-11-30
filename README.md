# Output-Covariance Feedback

**Fine-tuning pretrained convolutional networks without backpropagation**

Rishit Kapur and Yazish Wankadia · BITS Pilani, Dubai Campus · CS F425 Deep Learning, 2026

This repository has the code, protocols, run records and report for output-covariance feedback (OCF). OCF is a learning rule that fine-tunes a pretrained CNN without a backward pass. Each hidden layer gets the broadcast output error through a matrix it estimates itself: the covariance between the network output and that layer's activity.

The full write-up is [`report2/main.tex`](report2/main.tex), and the Report 1 proposal is [`report1/main.tex`](report1/main.tex).

## The rule

For hidden layer *k* with activity **h**<sub>k</sub>, pre-activation **u**<sub>k</sub>, network output **ŷ** and error **e** = **ŷ** − **y**:

```
F_k      = Cov(ŷ, h_k)                     tracked with an EMA (ρ = 0.99), initialized from 5,000 images
δ_k      = λ · (F_kᵀ e) ⊙ φ'(u_k)           λ = 0.1
ΔW_k     ∝ δ_k h_{k-1}ᵀ                    passed to Adam
```

DFA uses a fixed random matrix B<sub>k</sub> where OCF uses F<sub>k</sub>. Backpropagation uses the exact Jacobian, which needs a backward pass through the transposed weights. At the last hidden layer, F<sub>L</sub> = W<sub>out</sub> Σ<sub>L</sub> exactly (Proposition 1 in the report). There, the OCF signal is the BP signal preconditioned by the activity covariance. The test suite checks this identity to a relative tolerance of 1e-10.

The implementation is `OutputCovarianceFeedback` in [`src/ebd_credit/feedback.py`](src/ebd_credit/feedback.py).

## Main results

The setup is eight CNN backbones pretrained on CIFAR-100, fine-tuned on CIFAR-10 and SVHN with 500 images per class and two target seeds. Every protocol was SHA-256 hashed before its runs. Selection used a stopping half only, and a locked held-out partition was read once per lock.

CIFAR-10, held-out partition, mean over 8 backbones × 2 seeds (%):

| Method | Accuracy | Macro F1 | Macro AUC |
|---|---:|---:|---:|
| Linear probe | 58.93 | 58.56 | 88.43 |
| DFA | 57.25 | 56.74 | 87.73 |
| Backpropagation | 63.60 | 63.43 | 89.89 |
| Layer-local losses | **64.50** | **64.36** | 90.25 |
| **OCF** | 63.73 | 63.44 | **91.21** |

- OCF was the only error-broadcast rule we tested that improved on the linear probe. It beat DFA on all 13 backbone–target pairs.
- On CIFAR-10 with 500 images per class, OCF matched BP without a backward pass and had the highest macro AUC.
- BP pulled ahead with four times more data and on SVHN. On strongly pretrained backbones, OCF's parity came from tuning the fully connected layer alone. Layer-local losses, which add a classifier per block, were stronger in most settings.

The report's Limitations section covers the scope: one small CNN family, MSE loss, two seeds, and GPU emulation only.

## Repository layout

```
src/ebd_credit/     library: CNN, learning rules (BP, DFA, OCF, local losses), data partitions,
                    selection, held-out lock, corruption benchmark, FWM MLP benchmark
scripts/            run, summarize, audit and figure scripts (entry points below)
configs/            every protocol: source/ (backbones), transfer/ (fine-tuning studies),
                    mlp/ (FWM benchmark), lock/ (held-out locks with their hashes)
tests/              191 pytest tests, including the Proposition 1 check
docs/               dated protocols, SHA-256 files and results documents for every study
runs/               JSON records of the November 2026 studies behind Report 2, and the
                    append-only held-out access log (checkpoints are not included)
report2/            final report (LaTeX), figures and numbers.json
report1/            Report 1 (proposal)
demo/               live fine-tuning demo and a small browser classifier
references/         EBD reference code (Erdogan et al., MIT licence), used by the audit scripts
```

## Setup

Python 3.12 and PyTorch 2.14 were used. The GPU lock file pins the CUDA 13.0 build used for every run.

```bash
python -m venv .venv
.venv/Scripts/activate            # Windows; use `source .venv/bin/activate` on Linux/macOS
pip install -r requirements-gpu.lock.txt   # or requirements-cpu.lock.txt
pip install -e .
```

Data: the helpers download only the official training files and check their published MD5 sums. The official test sets are never downloaded or read.

```bash
python -c "import sys; sys.path.insert(0, 'src'); from ebd_credit.data import prepare_training_files as p, prepare_svhn_training_file as s; p('data', 'cifar10', download=True); p('data', 'cifar100', download=True); s('data', download=True)"
```

Tests:

```bash
python -m pytest                                   # 191 tests
python -m pytest tests/test_ebd_feedback.py -k readout_times_covariance   # Proposition 1 only
```

## Reproducing the report

1. **Backbones.** Train the CIFAR-100 backbones. The checkpoints themselves (11–280 MB each) are not in this repository.
   ```bash
   # pilot backbones (BP-tiny, BP, BP-leaky, EBD)
   python scripts/run_ebd_source.py --method bp --protocol configs/source/cifar100_bp_tiny_backbone_s1.json --output runs/bp_tiny_backbone_cifar100_s1
   # strong backbones (protocols in configs/source/strong/)
   python scripts/train_strong_backbone.py --protocol configs/source/strong/<protocol>.json --output runs/<name>
   ```
2. **Fine-tuning studies.** Each study is one protocol in `configs/transfer/`:
   ```bash
   python scripts/run_transfer_screen.py --protocol configs/transfer/e2b_weak_relu.json --output runs/e2b_weak_relu
   ```
   The studies are `e2b_*` and `s_svhn_*` (main grid), `g_*` (grid extension), `t43_*` (second target seed), `d2000_*` (data scale) and `ctl_bp_fc3_*` (FC3-only control). `scripts/run_mlp_benchmark.py` with `configs/mlp/e1_fwm_benchmark.json` runs the FWM benchmark.
3. **Selection and summaries.** `scripts/summarize_e2b.py` re-evaluates every selected checkpoint and stops if more than two predictions differ from the logged ones. `scripts/pool_target_seeds.py` pools the two seeds.
4. **Held-out read.** `scripts/evaluate_assessment.py --lock configs/lock/lock_20261125.json ...` reads the assessment partition once and appends to `runs/assessment_access_log.jsonl`. A second read under the same lock is refused.
5. **Figures and numbers.** `scripts/make_report2_figures.py` regenerates `report2/figures/*.pdf` and `report2/numbers.json` from the run records in `runs/`.

Training is deterministic (float32 networks, float64 feedback statistics, TF32 disabled, deterministic convolutions), so re-running a protocol on the same hardware reproduces the recorded curves.

## Live demo

```bash
python demo/live_finetune.py            # OCF and DFA on BP-tiny, 30 epochs, live plot (about 4 min on an RTX 5070)
python demo/live_finetune.py --with-bp  # also backpropagation
```

This runs the unchanged study runner on the settings selected in the paper and prints accuracy after every epoch. At the end it compares each curve with the recorded run. Expected result: the warmed readout starts at 43.8%, OCF ends at 50.4%, and DFA collapses to 10.0%. The demo needs the BP-tiny backbone checkpoint (see step 1 above).

## Related code

- Feedback-weight matching (Lee & Lee, ICLR 2026): <https://github.com/eai-lab/FeedbackWeightMatching>. Our port is in `src/ebd_credit/mlp_benchmark.py`.
- Error broadcast and decorrelation (Erdogan et al., NeurIPS 2025): reference code in `references/ebd_feedforward/` (MIT).

## Citation

```bibtex
@techreport{kapur2026ocf,
  title       = {Output-Covariance Feedback: Fine-Tuning Pretrained Convolutional Networks without Backpropagation},
  author      = {Kapur, Rishit and Wankadia, Yazish},
  institution = {BITS Pilani, Dubai Campus},
  year        = {2026},
  note        = {CS F425 Deep Learning course project}
}
```
