"""Launch the gated isolated-contribution study or an explicit synthetic smoke."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ebd_credit.contribution_study import run_study, validate
from ebd_credit.data import ProtectedCIFAR, stratified_split
from ebd_credit.resnet import CIFARResNet, ResNetConfig
from ebd_credit.runtime import configure_device
from ebd_credit.state import save_checkpoint

ROOT = Path(__file__).resolve().parents[1]


def synthetic(classes):
    labels = np.repeat(np.arange(classes), 8)
    images = np.random.default_rng(31).integers(0, 256, (len(labels), 32, 32, 3), dtype=np.uint8)
    return ProtectedCIFAR(images, labels, stratified_split(labels, sizes=(6 * classes, classes, classes)), f"synthetic-contribution{classes}")


def smoke(output, device):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    source, target = synthetic(100), synthetic(3)
    torch.manual_seed(37)
    backbone = CIFARResNet(ResNetConfig(depth=8, width=2, num_classes=100))
    checkpoint = output / "synthetic_source.pt"
    save_checkpoint(checkpoint, dict(step=0, family="cifar_resnet", config=backbone.config.to_dict(), model=backbone.state_dict(),
                                    context=dict(method="bp", source_seed=37, data=source.identity, synthetic_untrained=True)))
    protocol = json.loads((ROOT / "configs/contribution/isolated_screen.json").read_text(encoding="utf-8"))
    protocol.update(mode="synthetic_smoke", source_checkpoint=str(checkpoint.resolve()), code_width=3,
                    epochs=2, evaluation_epochs=[0, 1, 2], diagnostic_epochs=[0, 2], diagnostic_examples=6,
                    batch_size=4, evaluation_batch_size=6, subset_per_class=2, rates=[1e-4],
                    head_warmup=dict(epochs=1, learning_rate=.001), validation=dict(per_class=2, seed="contribution-smoke"))
    return run_study(protocol, target, source, output / "study", device)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.smoke == (args.protocol is not None):
        parser.error("Specify exactly one of --smoke or --protocol")
    torch.set_num_threads(2)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = configure_device(args.device, convolution_backend="cudnn")
    if args.smoke:
        result = smoke(args.output, device)
    else:
        protocol = json.loads(args.protocol.read_text(encoding="utf-8"))
        validate(protocol)
        if protocol["mode"] != "discovery":
            raise ValueError("Real-data launch requires discovery mode")
        result = run_study(protocol, ProtectedCIFAR.official_train(args.data_root, "cifar10"),
                           ProtectedCIFAR.official_train(args.data_root, "cifar100"), args.output, device)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
