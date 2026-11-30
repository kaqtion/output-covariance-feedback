"""Exploratory design check for the OCF stability study; training partition only.

Reproduces the stage-2B OCF arm on the collapsed cell (bp_s2_pc500_t8) and on a stable cell with the same backbone
(bp_s2_pc500_t7), logging per-epoch weight, activity and weight-decay diagnostics, then repeats the collapsed cell
without weight decay on the hidden blocks. Each reproduction is checked against the stage-2B anchor hash and final
relative displacement. Diagnostics use only the cells' training subsets; the development, assessment and official
test partitions are not loaded. Nothing here is a declared endpoint.
"""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sys
import time

import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from ebd_credit.cnn import EBDCNN, LAYER_NAMES  # noqa: E402
from ebd_credit.data import ProtectedCIFAR, file_hash, private_seed  # noqa: E402
from ebd_credit.feedback import OutputCovarianceFeedback, broadcast_gradients, readout_gradient  # noqa: E402
from ebd_credit.runtime import configure_device, synchronize  # noqa: E402
from ebd_credit.state import load_checkpoint, tree_hash  # noqa: E402
from ebd_credit.transfer import backbone_from_snapshot, build_target, warm_head  # noqa: E402
from run_transfer_screen import HIDDEN, code_files, target_config, write_json  # noqa: E402

STAGE2B = ROOT / "runs/ocf_stage2b"
RUNS = (("bp_s2_pc500_t8", None), ("bp_s2_pc500_t7", None), ("bp_s2_pc500_t8", 0.0))
DIAGNOSTIC_EXAMPLES = 2000


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def build_anchor(protocol, spec, data, per_class, target_seed, device):
    """The runner's anchor construction for one cell."""
    state = load_checkpoint(ROOT / spec["run"] / "checkpoints" / f"step_{spec['step']:06d}.pt")
    backbone = backbone_from_snapshot(state)
    ids = data.fixed_probe("train", per_class=per_class, seed=private_seed("screen-subset", target_seed, per_class))
    inputs, labels = data.batch(ids, partition="train", device="cpu", dtype=torch.float32)
    anchor = build_target(target_config(protocol, "head", protocol["head_warmup"]["learning_rate"]), backbone,
                          head_seed=private_seed("screen-head", target_seed), device=device)
    warm_head(anchor, inputs, labels, epochs=protocol["head_warmup"]["epochs"], learning_rate=protocol["head_warmup"]["learning_rate"],
              weight_decay=protocol["weight_decay"], batch_size=protocol["batch_size"], seed=private_seed("screen-warmup", target_seed))
    return ids, inputs, labels, {k: v.detach().clone() for k, v in anchor.state_dict().items()}


@torch.no_grad()
def diagnostics(model, anchors, inputs, labels, device):
    """Training-subset fit, activity and weight-norm diagnostics."""
    n = min(DIAGNOSTIC_EXAMPLES, len(inputs))
    correct, squared, energy, zeros, totals, ever = 0, 0., 0., [0] * 4, [0] * 4, [None] * 4
    for s in range(0, n, 250):
        x = inputs[s:min(s + 250, n)].to(device, model.config.parameter_dtype)
        y = labels[s:min(s + 250, n)].to(device)
        logits, caches = model.forward_with_cache(x)
        correct += (logits.argmax(1) == y).sum().item()
        squared += (logits.double() - F.one_hot(y, 10).double()).square().sum().item()
        energy += logits.double().square().sum().item()
        for i in range(4):
            h = caches[i].activity
            zeros[i] += (h == 0).sum().item()
            totals[i] += h.numel()
            active = (h > 0).any(0).flatten(1).any(1) if h.dim() == 4 else (h > 0).any(0)
            ever[i] = active if ever[i] is None else ever[i] | active
    weights = {}
    for name, layer, anchor in zip(LAYER_NAMES, model.layers, anchors):
        w = layer.weight.detach()
        rows, anchor_rows = w.flatten(1).norm(dim=1), anchor.flatten(1).norm(dim=1)
        weights[name] = dict(norm_ratio=(w.norm() / anchor.norm()).item(), relative_displacement=((w - anchor).norm() / anchor.norm()).item(),
                             rows_below_10pct_of_anchor=(rows < 0.1 * anchor_rows).double().mean().item())
    return dict(train_subset_accuracy=correct / n, train_subset_mse=squared / (n * 10), mean_squared_output=energy / (n * 10),
                zero_fraction={name: zeros[i] / totals[i] for i, name in enumerate(HIDDEN)},
                never_active_units={name: 1 - ever[i].double().mean().item() for i, name in enumerate(HIDDEN)}, weights=weights)


class DecayPressure:
    """Per output unit/channel, epoch RMS of the applied broadcast gradient against the coupled weight-decay term."""

    def __init__(self):
        self.signal, self.steps = [None] * 4, 0

    @torch.no_grad()
    def add(self, gradients, coefficient):
        for k, gradient in enumerate(gradients):
            rows = (coefficient * gradient).double().flatten(1).square().sum(1)
            self.signal[k] = rows if self.signal[k] is None else self.signal[k] + rows
        self.steps += 1

    @torch.no_grad()
    def summary(self, model, weight_decay):
        result = {}
        for k, name in enumerate(HIDDEN):
            rms = (self.signal[k] / self.steps).sqrt()
            decay = weight_decay * model.layers[k].weight.detach().double().flatten(1).norm(dim=1)
            result[name] = dict(decay_dominated_rows=(rms < decay).double().mean().item(),
                                zero_signal_rows=(self.signal[k] == 0).double().mean().item(),
                                median_signal_to_decay=(rms / decay.clamp_min(1e-300)).median().item())
        return result


def train_ocf(protocol, arm, anchor_state, data, ids, inputs, labels, device, target_seed, hidden_weight_decay, label):
    """The runner's OCF arm (no frozen, backpropagated or bounded blocks) with diagnostics after every epoch."""
    lr, epochs = arm["learning_rate"], arm["epochs"]
    config = target_config(protocol, "ocf", lr)
    model = EBDCNN(config, device=device)
    model.load_state_dict(anchor_state)
    hidden = model.layers[:4]
    if hidden_weight_decay is None:
        optimizer = torch.optim.Adam(model.parameters(), lr=lr, betas=config.adam_betas, eps=config.adam_epsilon,
                                     weight_decay=config.weight_decay, foreach=False)
    else:
        hidden_ids = {id(layer.weight) for layer in hidden}
        groups = [dict(params=[p for p in model.parameters() if id(p) in hidden_ids], weight_decay=hidden_weight_decay),
                  dict(params=[p for p in model.parameters() if id(p) not in hidden_ids], weight_decay=config.weight_decay)]
        optimizer = torch.optim.Adam(groups, lr=lr, betas=config.adam_betas, eps=config.adam_epsilon, foreach=False)
    statistics, _ = OutputCovarianceFeedback.calibrate(model, data, ids, decay=protocol["ocf_decay"])
    anchors = [layer.weight.detach().clone() for layer in model.layers]
    batch, coefficient, steps = protocol["batch_size"], protocol["hidden_coefficient"], len(ids) // protocol["batch_size"]
    log, train_seconds = {"0": diagnostics(model, anchors, inputs, labels, device)}, 0.
    for epoch in range(1, epochs + 1):
        order = torch.randperm(len(ids), generator=torch.Generator().manual_seed(private_seed("screen-order", target_seed, epoch)))
        pressure = DecayPressure()
        synchronize(device)
        start = time.perf_counter()
        for b in range(steps):
            idx = order[b * batch:(b + 1) * batch]
            x = inputs[idx].to(device, config.parameter_dtype)
            y = F.one_hot(labels[idx].to(device), 10).to(config.parameter_dtype)
            with torch.no_grad():
                logits, caches = model.forward_with_cache(x)
                error = logits.double() - y.double()
                statistics.update(logits, caches)
                gradients = broadcast_gradients(model, caches, error, statistics.feedbacks())
                head = readout_gradient(caches, error).to(model.fc4.weight.dtype)
                pressure.add(gradients, coefficient)
            optimizer.zero_grad(set_to_none=True)
            for layer, gradient in zip(hidden, gradients):
                layer.weight.grad = coefficient * gradient
            model.fc4.weight.grad = head
            optimizer.step()
        synchronize(device)
        train_seconds += time.perf_counter() - start
        if any(not torch.isfinite(p).all() for p in model.parameters()):
            raise FloatingPointError(f"{label}: non-finite parameters at epoch {epoch}")
        entry = diagnostics(model, anchors, inputs, labels, device)
        entry["decay_pressure_at_protocol_weight_decay"] = pressure.summary(model, protocol["weight_decay"])
        log[str(epoch)] = entry
        print(json.dumps(dict(run=label, epoch=epoch, train_accuracy=round(entry["train_subset_accuracy"], 4),
                              fc3_never_active=round(entry["never_active_units"]["fc3"], 4),
                              fc3_norm_ratio=round(entry["weights"]["fc3"]["norm_ratio"], 4),
                              conv2_displacement=round(entry["weights"]["conv2"]["relative_displacement"], 4),
                              fc3_decay_dominated=round(entry["decay_pressure_at_protocol_weight_decay"]["fc3"]["decay_dominated_rows"], 4))),
              flush=True)
    return dict(label=label, epochs=epochs, learning_rate=lr, hidden_weight_decay=hidden_weight_decay, protocol_weight_decay=protocol["weight_decay"],
                train_seconds=train_seconds, curve=log,
                relative_displacement={name: ((layer.weight.detach() - anchor).norm() / anchor.norm()).item()
                                       for name, layer, anchor in zip(LAYER_NAMES, model.layers, anchors)})


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=ROOT / "runs/ocf_stability_design_check_20260913")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"{args.output} exists; use a fresh output directory")
    protocol = load_json(STAGE2B / "protocol.json")
    device = configure_device(args.device, convolution_backend="native")
    torch.set_num_threads(protocol["threads"])
    sources = code_files() + [Path(__file__).resolve()]
    args.output.mkdir(parents=True)
    for path in sources:
        destination = args.output / "source" / path.relative_to(ROOT)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, destination)
    manifest_path = args.output / "manifest.json"
    manifest = dict(schema=1, status="running", created_utc=datetime.now(timezone.utc).isoformat(),
                    purpose="exploratory OCF stability design check; training partition only; not a declared endpoint",
                    stage2b_protocol_sha256=file_hash(STAGE2B / "protocol.json"),
                    code_sha256={p.relative_to(ROOT).as_posix(): file_hash(p) for p in sources},
                    torch=torch.__version__, device=str(device), diagnostic_examples=DIAGNOSTIC_EXAMPLES,
                    development_loaded=False, assessment_loaded=False, official_test_loaded=False, runs=[])
    write_json(manifest_path, manifest)
    data = ProtectedCIFAR.official_train(args.data_root, "cifar10")
    specs = {spec["name"]: spec for spec in protocol["backbones"]}
    arm = next(a for a in protocol["arms"] if a["name"] == "ocf_locked")
    anchors = {}
    try:
        for cell, hidden_weight_decay in RUNS:
            backbone, rest = cell.rsplit("_pc", 1)
            per_class, target_seed = (int(v) for v in rest.split("_t"))
            if cell not in anchors:
                anchors[cell] = build_anchor(protocol, specs[backbone], data, per_class, target_seed, device)
                stored = load_json(STAGE2B / "cells" / cell / "anchor.json")
                if tree_hash(anchors[cell][3]) != stored["anchor_sha256"] or anchors[cell][0].tolist() != stored["subset_ids"]:
                    raise AssertionError(f"Anchor or subset for {cell} did not reproduce stage 2B")
            ids, inputs, labels, anchor_state = anchors[cell]
            label = f"{cell}_{'baseline' if hidden_weight_decay is None else 'hidden_weight_decay0'}"
            record = train_ocf(protocol, arm, anchor_state, data, ids, inputs, labels, device, target_seed, hidden_weight_decay, label)
            record["anchor_reproduced"] = True
            if hidden_weight_decay is None:
                reference = load_json(STAGE2B / "cells" / cell / "ocf_locked.json")["relative_displacement"]
                record["displacement_difference_from_stage2b"] = {name: record["relative_displacement"][name] - reference[name] for name in LAYER_NAMES}
            write_json(args.output / f"{label}.json", record)
            manifest["runs"].append(label)
            write_json(manifest_path, manifest)
        manifest["status"] = "completed"
    except BaseException as exc:
        manifest.update(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        manifest["updated_utc"] = datetime.now(timezone.utc).isoformat()
        write_json(manifest_path, manifest)


if __name__ == "__main__":
    main()
