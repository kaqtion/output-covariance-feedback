# B — Properly trained CNN backbones (protocol, 23 November 2026)

**Why.** The project's custom CNN backbones reach 16–37% on CIFAR-100. A small CNN trained with a standard recipe typically reaches roughly 50–60%. Every result so far therefore sits on weak features, and the ResNet-20 runner supports only head, BP and OCF. Work package B (PLAN.md) adds standard-strength backbones with the **same layer shapes**, so every rule in the project runs on them unchanged.

**Recipe** (`configs/source/strong/*.json`; code in `src/ebd_credit/strong_backbone.py` and `scripts/train_strong_backbone.py`; tests in `tests/test_strong_backbone.py`):
- **Shapes:** EBDCNN's layer shapes and pooling (conv 128/64/64, average pooling, fc3 1024), with batch norm before each hidden activation during pretraining only.
- **Training:**
  - cross-entropy;
  - SGD with Nesterov momentum 0.9, learning rate 0.05, batch 128;
  - 1 warmup epoch, then cosine decay over 60 epochs;
  - weight decay 5e-4;
  - random 32×32 crop of a 4-pixel reflect-padded image, plus horizontal flip;
  - float32 without TF32, deterministic cuDNN.
- **Data:** the protected CIFAR-100 split's training partition only (40,000 images). Development (5,000) is evaluated for reporting and **never used for selection**: the final epoch is exported. Assessment and official-test data are never loaded.
- **Export:** each batch-norm layer is folded into the preceding layer's weights and a bias, `W' = sW`, `b' = β − sμ`, with `s = γ/√(var+ε)`. The script refuses to export unless the folded float64 network matches the batch-norm network's logits to 1e-9 (relative) on 1,000 development images. Folded biases stay frozen during fine-tuning, as every backbone's biases do.

**Backbones:**

| Name | Seed | Activation |
| --- | --- | --- |
| `bp_strong_cifar100_s1` | 401 | ReLU |
| `bp_strong_cifar100_s2` | 411 | ReLU |
| `bp_strong_cifar100_s3` | 421 | ReLU |
| `bp_strong_leaky01_cifar100_s1` | 401 | leaky, slope 0.1 (the dense-gated variant) |

**Target, declared before any run:** at least 50% CIFAR-100 development accuracy for the folded network.
- `s1` is trained first.
- If it misses the target, the recipe may be amended **once**: 120 epochs instead of 60, with nothing else changed. The amendment is recorded here before any further run.
- If the amended run also misses, we report the accuracy reached and use the backbones anyway. No open-ended tuning.

**Not changed by this work package:** the fine-tuning protocol. That means mean-squared-error loss, no fine-tuning augmentation, 500 images per class, and stopping-half selection, the same as for every other backbone.
