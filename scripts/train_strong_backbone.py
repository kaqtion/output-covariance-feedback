"""Pretrain a standard-recipe CIFAR-100 backbone and export it, batch norm folded, as an EBDCNN source run.

Trains only on the protected split's training partition; the development partition is evaluated for reporting
(never for selection: the final epoch is exported). Assessment and official-test data are never loaded. The export
is a run directory the transfer runners accept: ``manifest.json`` (status completed, method bp) and
``checkpoints/step_XXXXXX.pt`` holding the folded float64 parameters, the CIFAR-100 data identity and the config.
"""

import argparse
import copy
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import time

import torch
from torch.nn import functional as F

from ebd_credit.data import ProtectedCIFAR, file_hash, json_hash
from ebd_credit.state import save_checkpoint, tree_hash
from ebd_credit.strong_backbone import StandardCNN, augment, cosine_rate, ebd_config, fold_batch_norm, folded_network

ROOT = Path(__file__).resolve().parents[1]
KEYS = {"schema", "kind", "dataset", "seed", "negative_slope", "epochs", "batch_size", "learning_rate", "momentum", "nesterov",
        "weight_decay", "warmup_epochs", "label_smoothing", "dropout", "channels", "hidden_width", "evaluate_every",
        "target_development_accuracy", "purpose", "name"}


def write_json(path, value):
    temporary = path.with_name(path.name + ".part")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def validate(protocol):
    missing, unknown = KEYS - set(protocol) - {"purpose", "name"}, set(protocol) - KEYS
    if missing or unknown:
        raise ValueError(f"Protocol keys: missing {sorted(missing)}, unknown {sorted(unknown)}")
    if protocol["kind"] != "standard_bn_folded" or protocol["dataset"] != "cifar100":
        raise ValueError("Only standard_bn_folded CIFAR-100 pretraining is implemented")
    for key in ("epochs", "batch_size", "warmup_epochs", "evaluate_every", "seed"):
        if type(protocol[key]) is not int or protocol[key] < (0 if key in ("warmup_epochs", "seed") else 1):
            raise ValueError(f"{key} must be a positive integer")


def code_files():
    return [ROOT / "src/ebd_credit/strong_backbone.py", ROOT / "src/ebd_credit/cnn.py", ROOT / "src/ebd_credit/config.py",
            ROOT / "src/ebd_credit/data.py", ROOT / "src/ebd_credit/state.py", Path(__file__).resolve()]


@torch.no_grad()
def accuracy(model, x, y, dtype=torch.float32, batch=500):
    mode = model.training
    model.eval()
    correct = sum((model(x[s:s + batch].to(dtype)).argmax(1) == y[s:s + batch]).sum().item() for s in range(0, len(x), batch))
    model.train(mode)
    return correct / len(x)


def smoke_data(device):
    """Synthetic stand-in for the smoke test: no CIFAR files, no scientific meaning."""
    generator = torch.Generator().manual_seed(0)
    x = torch.randn(512, 3, 32, 32, generator=generator)
    y = torch.randint(0, 100, (512,), generator=generator)
    return x[:384].to(device), y[:384].to(device), x[384:].to(device), y[384:].to(device), dict(dataset="synthetic-smoke")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--smoke", action="store_true", help="synthetic data, two epochs; checks the pipeline only")
    args = parser.parse_args()
    protocol = json.loads(args.protocol.read_text(encoding="utf-8"))
    validate(protocol)
    if args.smoke:
        protocol = dict(protocol, epochs=2, batch_size=64, evaluate_every=1, warmup_epochs=1)
    if args.output.exists():
        raise FileExistsError("Use a fresh output directory")
    device = torch.device(args.device)
    torch.manual_seed(protocol["seed"])
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    args.output.mkdir(parents=True)
    write_json(args.output / "protocol.json", protocol)
    for path in code_files():
        destination = args.output / "source" / path.relative_to(ROOT)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, destination)
    manifest = dict(schema=1, status="running", method="bp", kind=protocol["kind"], created_utc=datetime.now(timezone.utc).isoformat(),
                    protocol_sha256=json_hash(protocol), code_sha256={p.relative_to(ROOT).as_posix(): file_hash(p) for p in code_files()},
                    torch=torch.__version__, device=str(device), smoke=args.smoke,
                    device_name=torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
                    selection="none: the final epoch is exported", assessment_evaluated=False, official_test_evaluated=False)
    write_json(args.output / "manifest.json", manifest)
    try:
        if args.smoke:
            x_train, y_train, x_dev, y_dev, identity = smoke_data(device)
        else:
            data = ProtectedCIFAR.official_train(args.data_root, "cifar100")
            identity = data.identity
            x_train, y_train = data.batch(data.splits["train"], partition="train", device=device, dtype=torch.float32)
            x_dev, y_dev = data.batch(data.splits["development"], partition="development", device=device, dtype=torch.float32)
        manifest["data_identity"] = identity
        model = StandardCNN(num_classes=100, channels=tuple(protocol["channels"]), hidden_width=protocol["hidden_width"],
                            negative_slope=protocol["negative_slope"], dropout=protocol["dropout"]).to(device)
        optimizer = torch.optim.SGD(model.parameters(), lr=protocol["learning_rate"], momentum=protocol["momentum"],
                                    nesterov=protocol["nesterov"], weight_decay=protocol["weight_decay"])
        batch, n = protocol["batch_size"], len(x_train)
        steps_per_epoch = n // batch
        total, warmup = protocol["epochs"] * steps_per_epoch, protocol["warmup_epochs"] * steps_per_epoch
        order_generator = torch.Generator().manual_seed(protocol["seed"] + 1)
        augment_generator = torch.Generator(device=device).manual_seed(protocol["seed"] + 2)
        log, step, seconds = (args.output / "training.jsonl").open("w", encoding="utf-8"), 0, 0.
        for epoch in range(1, protocol["epochs"] + 1):
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            start, loss_sum, correct = time.perf_counter(), torch.zeros((), device=device), torch.zeros((), device=device)
            order = torch.randperm(n, generator=order_generator).to(device)
            model.train()
            for b in range(steps_per_epoch):
                for group in optimizer.param_groups:
                    group["lr"] = cosine_rate(protocol["learning_rate"], step, total, warmup)
                idx = order[b * batch:(b + 1) * batch]
                x, y = augment(x_train[idx], augment_generator), y_train[idx]
                logits = model(x)
                loss = F.cross_entropy(logits, y, label_smoothing=protocol["label_smoothing"])
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                loss_sum += loss.detach()
                correct += (logits.argmax(1) == y).sum()
                step += 1
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            seconds += time.perf_counter() - start
            if not torch.isfinite(loss_sum):
                raise FloatingPointError(f"non-finite loss in epoch {epoch}")
            row = dict(epoch=epoch, step=step, train_loss=(loss_sum / steps_per_epoch).item(),
                       train_batch_accuracy=(correct / (steps_per_epoch * batch)).item(), seconds=round(seconds, 1))
            if epoch % protocol["evaluate_every"] == 0 or epoch == protocol["epochs"]:
                row["development_accuracy"] = accuracy(model, x_dev, y_dev)  # reported, never used for selection
            log.write(json.dumps(row) + "\n")
            log.flush()
            print(json.dumps(row), flush=True)
        log.close()
        model.eval()
        bn_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        torch.save(bn_state, args.output / "bn_model.pt")
        # Folding check: the batch-norm network and the folded EBDCNN in float64 must compute the same logits.
        reference = copy.deepcopy(model).double().eval()
        folded = folded_network(model, device=device)
        with torch.no_grad():
            probe = x_dev[:1000].double()
            difference = (reference(probe) - folded(probe)).abs().max().item()
            scale = reference(probe).abs().max().item()
        if not difference <= 1e-9 * max(1., scale):
            raise AssertionError(f"Folded network differs from the batch-norm network: {difference:.3e}")
        evaluation = dict(development_accuracy_batch_norm_float32=accuracy(model, x_dev, y_dev),
                          development_accuracy_folded_float64=accuracy(folded, x_dev, y_dev, dtype=torch.float64),
                          folding_max_abs_logit_difference=difference, folding_logit_scale=scale, examples=len(x_dev),
                          target_development_accuracy=protocol["target_development_accuracy"],
                          target_met=accuracy(folded, x_dev, y_dev, dtype=torch.float64) >= protocol["target_development_accuracy"])
        write_json(args.output / "evaluation.json", evaluation)
        state = fold_batch_norm(model)
        snapshot = dict(schema=2, config=ebd_config(model).to_dict(), identity=dict(data=identity, pretraining_protocol_sha256=json_hash(protocol)),
                        model=state, step=step, pretraining=dict(kind=protocol["kind"], bn_model_sha256=tree_hash(bn_state)),
                        assessment_evaluated=False, official_test_evaluated=False)
        metadata = save_checkpoint(args.output / "checkpoints" / f"step_{step:06d}.pt", snapshot)
        manifest.update(status="completed", finished_utc=datetime.now(timezone.utc).isoformat(), final_step=step,
                        training_seconds=seconds, checkpoint=metadata, evaluation=evaluation)
        print(json.dumps(evaluation), flush=True)
    except BaseException as exc:
        manifest.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        manifest["updated_utc"] = datetime.now(timezone.utc).isoformat()
        write_json(args.output / "manifest.json", manifest)


if __name__ == "__main__":
    main()
