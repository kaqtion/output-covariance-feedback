"""Run a fresh protected-data ResNet source/transfer protocol, or a tiny synthetic end-to-end smoke."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ebd_credit.data import ProtectedCIFAR, stratified_split
from ebd_credit.resnet_study import run_source, run_transfer, validate, write_json, report
from ebd_credit.runtime import configure_device

ROOT = Path(__file__).resolve().parents[1]


def synthetic(classes):
    labels = np.repeat(np.arange(classes), 6)
    images = np.random.default_rng(18).integers(0, 256, (len(labels), 32, 32, 3), dtype=np.uint8)
    return ProtectedCIFAR(images, labels, stratified_split(labels, sizes=(4 * classes, classes, classes)), f"synthetic-cifar{classes}")


def smoke(output, device):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    source = json.loads((ROOT / "configs/resnet/source_bp_s1.json").read_text(encoding="utf-8"))
    source.update(epochs=1, evaluation_epochs=[0, 1], batch_size=20, model=dict(depth=8, width=2, num_classes=100))
    source_data, target_data = synthetic(100), synthetic(10)
    run_source(source, source_data, output / "source_run", device)
    transfer = json.loads((ROOT / "configs/resnet/transfer_screen.json").read_text(encoding="utf-8"))
    transfer.update(epochs=2, evaluation_epochs=[0, 1, 2], batch_size=4, subset_per_class=2, target_seeds=[50],
                    evaluation_batch_size=10, diagnostic_examples=10,
                    validation=dict(per_class=2, seed="synthetic-resnet-smoke"),
                    head_warmup=dict(epochs=1, learning_rate=1e-3),
                    backbones=[dict(name="synthetic_bp_s1", method="bp", checkpoint=str((output / "source_run/checkpoints/selected.pt").resolve()))],
                    arms=[dict(name=rule, rule=rule, body_learning_rate=1e-3) for rule in ("head", "bp", "ocf")])
    run_transfer(transfer, target_data, source_data, output / "transfer_run", device)
    write_json(output / "smoke_report.json", report(output / "transfer_run"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--smoke", action="store_true", help="Synthetic data only; no scientific result or protected evaluation")
    args = parser.parse_args()
    if args.smoke == (args.protocol is not None):
        parser.error("Specify exactly one of --smoke and --protocol")
    protocol = None if args.smoke else json.loads(args.protocol.read_text(encoding="utf-8"))
    if protocol is not None:
        validate(protocol)
    torch.set_num_threads(2 if protocol is None else protocol.get("threads", 2))
    device = configure_device(args.device, convolution_backend="cudnn")
    torch.backends.cudnn.deterministic = True
    if args.smoke:
        smoke(args.output, device)
    elif protocol["mode"] == "source":
        run_source(protocol, ProtectedCIFAR.official_train(args.data_root, "cifar100"), args.output, device)
    else:
        source_data = ProtectedCIFAR.official_train(args.data_root, "cifar100")
        target_data = ProtectedCIFAR.official_train(args.data_root, "cifar10")
        run_transfer(protocol, target_data, source_data, args.output, device)


if __name__ == "__main__":
    main()
