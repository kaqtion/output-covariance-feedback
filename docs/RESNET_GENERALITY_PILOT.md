**ResNet generality pilot — implementation, not experimental results**

**The source and transfer screen are now complete.** The [results and artifact checks](RESNET_GENERALITY_RESULTS_20260918.md) report a negative pilot for the tested OCF settings, with an unresolved lower-rate boundary. This document remains the implementation/protocol specification.

The first pilot asks whether OCF can adapt conventional BP-pretrained CIFAR ResNet features. It does **not** replicate the EBD-source advantage across architectures: an EBD-pretrained residual network requires a separately specified and checked extension of native EBD. The runner rejects an EBD source method. Synthetic source/transfer smoke runs establish that the pipeline executes; they are not research results.

**Launch record, 18 September 2026, 17:19 Dubai time:** the scientific pilot was started with `scripts/run_resnet_pilot_queue.py`. It runs the 160-epoch BP source, then the 13-arm transfer screen after successful source completion, then writes the screen report. See the [live queue status](../runs/resnet20_pilot_launch_20260918/status.json), [source log](../runs/resnet20_pilot_launch_20260918/source.log), and [source progress](../runs/resnet20_cifar100_bp_s1/progress.json). The launch folder contains copied protocols and implementation hashes; a changed protocol/code or failed stage stops dependent stages. Fresh-seed confirmation is not automatically launched by this queue and follows interpretation of the rate screen. The assessment partition remains untouched.

**Architecture and learning rules**

- CIFAR ResNet-20: 16/32/64 channels, three residual blocks per stage, post-addition ReLU, option-A strided/zero-padded identity shortcuts, global average pooling, and a trainable linear readout with bias. There are 19 convolutional feedback sites. This follows the CIFAR architecture in [He et al.](https://arxiv.org/abs/1512.03385); the training recipe below is a declared pilot, not a reproduction of that paper's reported result.
- Source training: CIFAR-100 protected training partition; cross entropy, momentum SGD, cosine learning rate, reflection-pad-4 random crops and horizontal flips. Source development accuracy selects the earliest best evaluated checkpoint. The source recipe differs from the old CNN as well as the architecture, so this tests practical generality rather than an isolated architecture intervention.
- Transfer: CIFAR-10, 500 training examples/class, the existing training-partition stopping/scoring split. MSE against one-hot targets, Adam, no weight decay, identical warmed heads and target minibatches across arms. No augmentation during transfer. The assessment and official test partitions have no evaluation path.
- Head-only freezes all backbone parameters **and BN running statistics**. BP and OCF train the backbone, including BN affine parameters, with BN running statistics frozen. This avoids hidden head-only adaptation through BN buffers. The [BatchNorm documentation](https://docs.pytorch.org/docs/stable/generated/torch.nn.BatchNorm2d.html) distinguishes affine parameters from running statistics.
- OCF tracks centered covariance of logits with each complete post-activation spatial tensor in float64, calibrated on the target training subset. The current batch advances the EMA before its update, matching the original runner's convention. Model parameters and local derivatives use float32.
- Each OCF site detaches its incoming activity and residual shortcut input. Its VJP includes only its own convolution, BN affine transform, residual addition where applicable, and activation. There are no derivatives through another site's parameters. The final linear head uses its exact task gradient. Option-A shortcuts have no trainable weights. This is an explicit per-convolution OCF port, not backpropagation inside entire residual blocks.
- BN affine adaptation is part of this new port. A benefit or failure cannot automatically be attributed solely to convolutional weight credit without additional controls.

**Selection and scope**

The supplied source config trains one BP seed; the supplied transfer screen uses that source and target seed 43. This is a feasibility pilot, not a multi-source claim. Add independently trained source seeds to the declared backbone list for broader replication. The code supports multiple sources and target seeds, but neither creates independence from reused validation examples.

The screen gives BP and OCF the same six body-rate candidates, `1e-5` through `3e-3`; head learning rate is fixed at `1e-3` in both. Choose each rule's rate by mean stopping-half accuracy over the declared cells, with ties going to the smaller rate. Each run selects its earliest highest-stopping-accuracy checkpoint, excluding epoch zero. Scoring accuracy never chooses rates or epochs. A selected grid edge is reported and warrants a documented design review; no automatic adaptive extension is hidden in the runner.

Non-finite arms are recorded as failures and remaining arms continue. A recipe with any non-finite cell is excluded from recipe selection across the entire screen; failures are explicitly reported, not dropped from its average. Other exceptions fail the run. Confirmation contains one previously selected recipe per rule; failed confirmation arms do not get replaced by another recipe.

The report shows per-cell differences, per-source means and per-target-seed means. Its interval averages across the fixed source set **within each target seed**, then uses a t interval across those target blocks. Exact small-sample critical values are provided for 2–10 target blocks; outside that range the interval is explicitly absent. Three target seeds remain weak uncertainty estimation. A screen contrast is post-selection and exploratory; a fresh-seed contrast remains conditional on the source checkpoints and evaluation examples.

**Checkpoints and representation diagnostics**

Every ResNet source and transfer arm saves hash-checked `initial.pt`, `selected.pt`, and `final.pt`, including model configuration, parameters, BN buffers, selected epoch, and provenance. Transfer also saves separate selected and final prediction arrays, with labels and epoch. These are inference/feature-analysis states, **not optimizer-resume snapshots**. ResNet runs require fresh output directories and have no mid-run resume interface. Interrupted arms must be rerun in a fresh directory.

The original CNN runner supports the same three analysis checkpoints by adding `"save_checkpoints": true` to a **new** protocol. Its default remains false; enabling it does not alter numerical training results. Existing runs cannot gain missing checkpoints retroactively.

`probe_resnet_study.py` compares initial, selected and final GAP features. Ridge probes use a fitted intercept and train-only centering/scalar RMS normalization, fit on the target subset, and select their regularization on the stopping half. Scoring labels never select a probe. Linear [CKA](https://proceedings.mlr.press/v97/kornblith19a.html) compares matched training examples against the common anchor. These are descriptive, post-hoc diagnostics of accessible target information and feature similarity, not causal proof. The trained head's scoring accuracy is reported alongside the independently solved readout.

Health logs record each site's activation sparsity, never-active channels on a fixed random training subset, weight norm ratio, weight cosine to the warmed anchor, and endpoint displacement. This separates norm growth from directional change; endpoint distance remains distinct from path length or functional drift.

**Commands**

From the workspace root in PowerShell, use a fresh output for every run. The source config defaults to a 160-epoch source run; the transfer screen is 13 arms × 40 epochs. The queue already completed the source and screen commands below. The remaining commands document reporting, later confirmation and feature analysis; the OCF rate-boundary issue should be resolved before locking confirmation.

```powershell
# Synthetic end-to-end validation; no official CIFAR data is read.
.\.venv-gpu\Scripts\python.exe scripts/run_resnet_study.py --smoke --device cuda --output runs/resnet_smoke_fresh

# BP source and the declared rate screen.
.\.venv-gpu\Scripts\python.exe scripts/run_resnet_study.py --protocol configs/resnet/source_bp_s1.json --device cuda --output runs/resnet20_cifar100_bp_s1
.\.venv-gpu\Scripts\python.exe scripts/run_resnet_study.py --protocol configs/resnet/transfer_screen.json --device cuda --output runs/resnet20_transfer_screen

# Inspect results and lock the stopping-selected recipes onto fresh target seeds.
.\.venv\Scripts\python.exe scripts/report_resnet_study.py runs/resnet20_transfer_screen --confirmation-output configs/resnet/confirmation_selected.json --target-seeds 50 51 52
.\.venv-gpu\Scripts\python.exe scripts/run_resnet_study.py --protocol configs/resnet/confirmation_selected.json --device cuda --output runs/resnet20_confirmation
.\.venv\Scripts\python.exe scripts/report_resnet_study.py runs/resnet20_confirmation

# Optional post-hoc feature analysis of one completed confirmation cell.
.\.venv-gpu\Scripts\python.exe scripts/probe_resnet_study.py runs/resnet20_confirmation --cell resnet20_bp_s1_pc500_t50 --device cuda --output runs/resnet20_confirmation/probes_s1_t50.json
```

To train a new source seed, copy the source protocol, change `seed`, use a fresh source output, and explicitly add its selected checkpoint to the transfer protocol **before** launching that screen/confirmation. A single BP source on the second architecture does not establish generality across pretrained representations. EBD pretraining on this architecture remains a separate research/design task.

**Verification**

Tests check forward identity between BP and detached local execution; absence of gradients through earlier convolutions and residual shortcuts; local gradients against independently differentiated site surrogates; the exact head gradient for MSE and cross entropy; covariance calibration; frozen BN and head-only backbone preservation; checkpoint selection/reconstruction; train/validation separation; ridge selection without scoring labels; block-aware intervals; and an end-to-end synthetic source, transfer, checkpoint, report and feature-probe run. The existing CNN checkpoint option is checked for unchanged training curves and health logs.

Implementation verification: **117 passed** in `.venv-gpu` on 18 September 2026. The standalone CUDA smoke is recorded at `runs/resnet_implementation_smoke_20260918`; it uses a tiny ResNet and synthetic images, so its accuracies have no scientific interpretation.
