**What is and is not in this folder**

This project was created on 20 September 2026 by copying from `C:\Users\rishi\Documents\Projects\dl proj2`, which remains intact as the historical record. Two kinds of thing were carried:

- **Complete, runnable:** the eight pretrained source backbones (`bp_backbone_cifar100_s1/s2/s3`, `bp_leaky03_backbone_cifar100_s1`, `ebd_backbone_cifar100_s1/s2/s3`, `resnet20_cifar100_bp_s1`), including their parameter checkpoints, protocols, split manifests and audits. These are the inputs the new phase adapts, so they are here in full.
- **Summary only:** every other run directory carries its JSON, JSONL, log, Markdown and plot files, but **no `.pt` checkpoints and no `.npz` prediction arrays**. Reports, audits, manifests, protocols, training curves and diagnostics are all present; per-arm model states and saved logits are not. Files above 5 MB were skipped.

So a directory here with `report.json` and `manifest.json` but no `checkpoints/` is a **carried summary, not a rerunnable run**. Its full artifacts are at the corresponding path under `dl proj2\runs\`. Reconstructing a selected checkpoint, re-verifying a saved prediction array, or re-auditing logit reconstruction requires the original folder.

Nothing here was regenerated or edited during the copy; hashes recorded inside the carried JSON still refer to the original artifacts and remain valid for checking them there.
