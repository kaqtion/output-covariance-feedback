"""Post-hoc GAP-feature ridge and CKA diagnostics from saved ResNet transfer checkpoints."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ebd_credit.data import ProtectedCIFAR, private_seed
from ebd_credit.representation_probes import linear_cka, pooled_features, ridge_probe
from ebd_credit.resnet import CIFARResNet, ResNetConfig
from ebd_credit.runtime import configure_device
from ebd_credit.state import load_checkpoint, tree_hash

ROOT = Path(__file__).resolve().parents[1]


def analyze(run, cell, data, device):
    run = Path(run)
    protocol = json.loads((run / "protocol.json").read_text(encoding="utf-8"))
    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    if manifest["status"] != "completed" or cell not in manifest["cells"] or manifest["data"] != data.identity:
        raise ValueError("Completed transfer run, recorded cell and matching protected data required")
    cell_dir = run / "cells" / cell
    anchor = json.loads((cell_dir / "anchor.json").read_text(encoding="utf-8"))
    validation = json.loads((run / "validation.json").read_text(encoding="utf-8"))
    ids = np.asarray(anchor["subset_ids"])
    held = np.asarray(validation["stopping"] + validation["scoring"])
    if set(ids) & set(held):
        raise ValueError("Probe training and validation overlap")
    train, labels = data.batch(ids, partition="train", dtype=torch.float32)
    valid, valid_labels = data.batch(held, partition="train", dtype=torch.float32)
    cut = len(validation["stopping"])
    order = torch.randperm(len(train), generator=torch.Generator().manual_seed(private_seed("resnet-probe-cka", anchor["target_seed"])))[:500]
    reference, results = None, {}
    for arm in protocol["arms"]:
        arm_dir = cell_dir / arm["name"]
        status = json.loads((arm_dir / "result.json").read_text(encoding="utf-8"))["status"]
        if status != "completed":
            results[arm["name"]] = dict(status=status)
            continue
        results[arm["name"]] = {}
        for role in ("initial", "selected", "final"):
            state = load_checkpoint(arm_dir / "checkpoints" / f"{role}.pt")
            if (state["family"] != "cifar_resnet" or state["context"]["data"] != data.identity
                    or state["context"]["cell"] != cell or state["role"] != role
                    or state["context"]["subset_ids"] != anchor["subset_ids"]):
                raise ValueError("Checkpoint does not belong to this cell, role and dataset")
            if role == "initial" and tree_hash(state["model"]) != anchor["anchor_sha256"]:
                raise ValueError("Initial checkpoint differs from the common anchor")
            model = CIFARResNet(ResNetConfig(**state["config"])).to(device)
            model.load_state_dict(state["model"])
            features = pooled_features(model, train)
            valid_features = pooled_features(model, valid)
            if reference is None:
                reference = features[order]
            probe = ridge_probe(features, labels, valid_features, valid_labels, stopping_count=cut, classes=data.classes)
            with torch.no_grad():
                head_scores = model.head(valid_features.to(device, dtype=torch.float32)).cpu()
            results[arm["name"]][role] = dict(epoch=state["epoch"], ridge=probe,
                trained_head_scoring_accuracy=float((head_scores[cut:].argmax(1) == valid_labels[cut:]).double().mean()),
                train_pooled_linear_cka_to_anchor=linear_cka(reference, features[order]))
            del model
    return dict(cell=cell, features="global_average_pool_before_linear_head", results=results, post_hoc=True,
                assessment_used=False, cka_examples=len(order),
                interpretation="Linearly accessible target information and descriptive feature similarity; neither is a causal mechanism test.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--cell", required=True)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.set_num_threads(2)
    device = configure_device(args.device, convolution_backend="cudnn")
    result = analyze(args.run, args.cell, ProtectedCIFAR.official_train(args.data_root, "cifar10"), device)
    with args.output.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
