"""Write the four E2b configs declared in docs/E2B_PROTOCOL_20261123.md (identical except backbones and activation)."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_transfer_screen import validate  # noqa: E402

STRONG_STEP = 60 * (40000 // 128)
GROUPS = {
    "e2b_weak_relu": (0., [("bp_tiny_s1", "bp", "runs/bp_tiny_backbone_cifar100_s1", 1500),
                           ("ebd_s1", "ebd", "runs/ebd_backbone_cifar100_s1", 25000),
                           ("bp_s1", "bp", "runs/bp_backbone_cifar100_s1", 25000)]),
    "e2b_weak_leaky01": (.1, [("bp_leaky01_s1", "bp", "runs/bp_leaky01_backbone_cifar100_s1", 25000)]),
    "e2b_strong_relu": (0., [(f"bp_strong_s{s}", "bp", f"runs/bp_strong_cifar100_s{s}", STRONG_STEP) for s in (1, 2, 3)]),
    "e2b_strong_leaky01": (.1, [("bp_strong_leaky01_s1", "bp", "runs/bp_strong_leaky01_cifar100_s1", STRONG_STEP)]),
}
# Work package S: the same arms on SVHN (a large domain gap), five backbones.
SVHN_GROUPS = {
    "s_svhn_relu": (0., [("bp_tiny_s1", "bp", "runs/bp_tiny_backbone_cifar100_s1", 1500),
                         ("bp_s1", "bp", "runs/bp_backbone_cifar100_s1", 25000),
                         ("bp_strong_s1", "bp", "runs/bp_strong_cifar100_s1", STRONG_STEP)]),
    "s_svhn_leaky01": (.1, [("bp_leaky01_s1", "bp", "runs/bp_leaky01_backbone_cifar100_s1", 25000),
                            ("bp_strong_leaky01_s1", "bp", "runs/bp_strong_leaky01_cifar100_s1", STRONG_STEP)]),
}


def arms(include_dkp):
    rows = [dict(name="head_1e-4", rule="head", learning_rate=1e-4)]
    rows += [dict(name=f"bp_conv_{r:g}", rule="bp", learning_rate=1e-4, layer_learning_rates=dict(conv1=r, conv2=r, conv3=r))
             for r in (1e-4, 3e-4, 1e-3)]
    rows += [dict(name=f"ocf_all_{r:g}", rule="ocf", learning_rate=r) for r in (1e-5, 3e-5, 1e-4, 3e-4)]
    rows += [dict(name=f"ocf_fc3_{r:g}", rule="ocf", learning_rate=r, frozen_layers=["conv1", "conv2", "conv3"]) for r in (1e-4, 3e-4)]
    rows += [dict(name=f"dfa_all_{r:g}", rule="dfa", learning_rate=r) for r in (3e-6, 1e-5, 3e-5, 1e-4)]
    if include_dkp:
        rows += [dict(name=f"dkp_all_{r:g}", rule="dkp", learning_rate=r) for r in (1e-5, 3e-5, 1e-4, 3e-4)]
    rows += [dict(name=f"local_all_{r:g}", rule="local", learning_rate=r) for r in (1e-5, 3e-5, 1e-4, 3e-4)]
    return [dict(row, epochs=40, weight_decay=0.0) for row in rows]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--without-dkp", action="store_true", help="KP failed its validity check")
    parser.add_argument("--precision", choices=("float64", "float32_stats64"), default="float64")
    args = parser.parse_args()
    base = json.loads((ROOT / "configs/transfer/competitive_replication.json").read_text(encoding="utf-8"))
    keep = ("schema", "target_dataset", "batch_size", "head_warmup", "weight_decay", "hidden_coefficient", "ocf_decay", "dkp_decay",
            "restore_correlation_decay", "readout_covariance_coefficient", "alignment_batches", "alignment_batch_size",
            "activity_examples", "threads", "validation", "subset_per_class", "target_seeds", "epochs", "evaluation_epochs")
    groups = {**{k: (v, "cifar10") for k, v in GROUPS.items()}, **{k: (v, "svhn") for k, v in SVHN_GROUPS.items()}}
    for name, ((slope, backbones), target) in groups.items():
        protocol = {k: base[k] for k in keep}
        if target == "svhn":
            protocol.update(target_dataset="svhn", validation=dict(per_class=1000, seed="svhn-validation-v1"))
        protocol.update(name=f"{name}_20261123", health_diagnostics=True, training_evaluation=True, save_checkpoints=True,
                        purpose="E2b main table, declared 23 Nov 2026 in docs/E2B_PROTOCOL_20261123.md: fully backprop-free "
                                "fine-tuning (no arm but the BP reference backpropagates). Stopping-half selection; scoring selects nothing.",
                        arms=arms(not args.without_dkp),
                        backbones=[dict(name=n, method=m, run=r, step=s, alignment=False) for n, m, r, s in backbones])
        if slope:
            protocol["negative_slope"] = slope
        if args.precision != "float64":
            protocol["precision"] = args.precision
        validate(protocol)
        path = ROOT / "configs/transfer" / f"{name}.json"
        path.write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
        print(path.relative_to(ROOT), len(protocol["arms"]), "arms x", len(backbones), "backbones")


if __name__ == "__main__":
    main()
