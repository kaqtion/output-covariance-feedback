"""E1: FWM's fully connected benchmark under our protocol (docs/E1_FWM_BENCHMARK_PROTOCOL_20261123.md).

Pretrains FWM's "medium" MLP on the protected CIFAR-100 training partition, then fine-tunes it on CIFAR-10 and SVHN
training-partition subsets with the linear probe, BP, DFA, FWM and OCF (src/ebd_credit/mlp_benchmark.py). Every rule
is selected on the stopping half of a training-partition validation split; the scoring half selects nothing;
development, assessment and official-test data are never read. Only each method's selected checkpoint is kept.
"""

import argparse
import copy
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ebd_credit.classification import classification_metrics  # noqa: E402
from ebd_credit.data import ProtectedCIFAR, file_hash, json_hash, private_seed, target_training_data  # noqa: E402
from ebd_credit.mlp_benchmark import (MLP, OutputCovariance, broadcast_step, cross_entropy_error, orthogonal_feedback,  # noqa: E402
                                      train_fwm_feedback, weight_matching)
from ebd_credit.strong_backbone import augment, cosine_rate  # noqa: E402

METHODS = ("head", "bp", "dfa", "fwm", "ocf")
T_975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776}


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".part")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def code_files():
    return [ROOT / "src/ebd_credit/mlp_benchmark.py", ROOT / "src/ebd_credit/data.py", ROOT / "src/ebd_credit/strong_backbone.py",
            ROOT / "src/ebd_credit/classification.py", Path(__file__).resolve()]


def validation_split(data, per_class, label):
    generator, train, half = np.random.default_rng(private_seed("e1-validation", label)), data.splits["train"], per_class // 2
    stopping, scoring = [], []
    for c in range(data.classes):
        chosen = generator.choice(train[data.labels[train] == c], per_class, replace=False)
        stopping += chosen[:half].tolist()
        scoring += chosen[half:].tolist()
    return np.sort(np.asarray(stopping)), np.sort(np.asarray(scoring))


def target_subset(data, per_class, seed, excluded):
    generator, train = np.random.default_rng(private_seed("e1-subset", seed, per_class)), data.splits["train"]
    pool = train[~np.isin(train, excluded)]
    ids = [generator.choice(pool[data.labels[pool] == c], per_class, replace=False) for c in range(data.classes)]
    return np.sort(np.concatenate(ids))


def pretrain_source(protocol, data, device, output):
    """FWM's medium MLP on the CIFAR-100 training partition (cross-entropy, SGD + momentum, cosine, crop/flip)."""
    spec = protocol["source"]
    torch.manual_seed(spec["seed"])
    model = MLP(classes=100).to(device)
    x, y = data.batch(data.splits["train"], partition="train", device=device, dtype=torch.float32)
    dev_x, dev_y = data.batch(data.splits["development"], partition="development", device=device, dtype=torch.float32)
    optimizer = torch.optim.SGD(model.parameters(), lr=spec["lr"], momentum=.9, weight_decay=spec["weight_decay"])
    steps, step, rows = len(x) // spec["batch"], 0, []
    order_gen, aug_gen = torch.Generator().manual_seed(spec["seed"] + 1), torch.Generator(device=device).manual_seed(spec["seed"] + 2)
    for epoch in range(1, spec["epochs"] + 1):
        order = torch.randperm(len(x), generator=order_gen).to(device)
        for b in range(steps):
            for group in optimizer.param_groups:
                group["lr"] = cosine_rate(spec["lr"], step, spec["epochs"] * steps, steps)
            idx = order[b * spec["batch"]:(b + 1) * spec["batch"]]
            loss = F.cross_entropy(model(augment(x[idx], aug_gen)), y[idx])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            step += 1
        if epoch % 10 == 0 or epoch == spec["epochs"]:
            with torch.no_grad():
                accuracy = (torch.cat([model(dev_x[s:s + 1000]).argmax(1) for s in range(0, len(dev_x), 1000)]) == dev_y).double().mean().item()
            rows.append(dict(epoch=epoch, loss=loss.item(), development_accuracy=accuracy))
            print(json.dumps(dict(source=rows[-1])), flush=True)
    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save(state, output / "source" / "mlp_cifar100.pt")
    write_json(output / "source" / "pretrain.json", dict(spec=spec, curve=rows, development_accuracy=rows[-1]["development_accuracy"],
                                                        state_sha256=file_hash(output / "source" / "mlp_cifar100.pt")))
    return state


def make_optimizer(params, arm):
    if arm["optimizer"] == "sgd":
        return torch.optim.SGD(params, lr=arm["lr"], weight_decay=arm["weight_decay"])
    return torch.optim.AdamW(params, lr=arm["lr"], weight_decay=arm["weight_decay"])


def run_arm(arm, protocol, source_state, tensors, device, seed):
    """One fine-tuning arm; returns (record, selected state dict or None)."""
    x, y, val_x, val_y, cut = tensors
    torch.manual_seed(private_seed("e1-head", seed))
    model = MLP(classes=10).to(device)  # the new readout keeps PyTorch's default initialization, as released
    with torch.no_grad():
        for i, layer in enumerate(model.layers[:-1]):
            layer.weight.copy_(source_state[f"layers.{i}.weight"].to(device))
    method, record, feedbacks, tracker = arm["method"], dict(arm=arm, status="completed"), None, None
    if method == "fwm":
        spec = protocol["fwm_feedback"]
        feedbacks, history = train_fwm_feedback(model.layers[0].weight.detach(), [l.weight.detach() for l in model.layers[1:-1]], x,
                                                classes=10, epochs=spec["epochs"], lr=spec["lr"], seed=private_seed("e1-fwm", seed))
        weight_matching(model, feedbacks, seed=private_seed("e1-fwm-layer0", seed))
        record["fwm_feedback_loss"] = history
    elif method == "dfa":
        feedbacks = [b.to(device) for b in orthogonal_feedback(10, model.hidden, len(model.layers) - 1, seed=private_seed("e1-dfa", seed))]
    elif method == "ocf":
        tracker = OutputCovariance(model, x, decay=protocol["ocf_decay"])
    if method == "head":
        for layer in model.layers[:-1]:
            layer.weight.requires_grad_(False)
    optimizer = make_optimizer([p for p in model.parameters() if p.requires_grad], arm)
    batch, steps = protocol["batch"], len(x) // protocol["batch"]
    best, curve, start = None, {}, time.perf_counter()
    try:
        for epoch in range(1, protocol["epochs"] + 1):
            order = torch.randperm(len(x), generator=torch.Generator().manual_seed(private_seed("e1-order", seed, epoch))).to(device)
            model.train()
            for b in range(steps):
                idx = order[b * batch:(b + 1) * batch]
                xb, yb = x[idx], y[idx]
                optimizer.zero_grad(set_to_none=True)
                if method in ("head", "bp"):
                    F.cross_entropy(model(xb), yb).backward()
                else:
                    with torch.no_grad():
                        logits, caches = model.forward_with_cache(xb)
                        error = cross_entropy_error(logits, yb)
                        if tracker is not None:
                            tracker.update(logits, caches)
                        broadcast_step(model, caches, error, tracker.feedbacks() if tracker is not None else feedbacks,
                                       normalize=method in ("dfa", "fwm"))
                optimizer.step()
            if any(not torch.isfinite(p).all() for p in model.parameters()):
                raise FloatingPointError(f"non-finite parameters at epoch {epoch}")
            if epoch % protocol["evaluate_every"] == 0:
                with torch.no_grad():
                    model.eval()
                    logits = torch.cat([model(val_x[s:s + 2000]) for s in range(0, len(val_x), 2000)])
                predictions = logits.argmax(1)
                stopping = (predictions[:cut] == val_y[:cut]).double().mean().item()
                scoring = (predictions[cut:] == val_y[cut:]).double().mean().item()
                curve[str(epoch)] = dict(stopping=stopping, scoring=scoring)
                if not math.isfinite(stopping):
                    raise FloatingPointError("non-finite evaluation")
                if best is None or stopping > best["stopping"]:
                    best = dict(epoch=epoch, stopping=stopping, scoring=scoring, logits=logits[cut:].double().cpu().numpy(),
                                state={k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
    except FloatingPointError as exc:
        record.update(status="failed_nonfinite", failure=str(exc))
    record.update(curve=curve, train_seconds=time.perf_counter() - start)
    if best is None:
        return record, None
    metrics = classification_metrics(best["logits"], val_y[cut:].cpu().numpy())
    record.update(selected=dict(epoch=best["epoch"], stopping=best["stopping"], scoring=best["scoring"],
                                metrics={k: metrics[k] for k in ("accuracy", "macro_precision", "macro_recall", "macro_f1", "macro_auc")}))
    return record, best["state"]


def select(records):
    """Per method: the arm with the highest selected stopping accuracy (ties: earliest epoch, then smaller rate)."""
    chosen = {}
    for name, record in records.items():
        if "selected" not in record:
            continue
        arm, sel = record["arm"], record["selected"]
        key = (sel["stopping"], -sel["epoch"], -arm["lr"])
        if arm["method"] not in chosen or key > chosen[arm["method"]][0]:
            chosen[arm["method"]] = (key, name)
    return {method: name for method, (_, name) in chosen.items()}


def t_interval(values):
    mean = float(np.mean(values))
    if len(values) < 2:
        return mean, None
    half = T_975[len(values) - 1] * float(np.std(values, ddof=1)) / math.sqrt(len(values))
    return mean, [mean - half, mean + half]


def summarize(output, protocol):
    rows, readings = {}, {}
    for target in protocol["targets"]:
        per_method = {m: [] for m in METHODS}
        for seed in protocol["target_seeds"]:
            cell = output / "cells" / f"{target}_t{seed}"
            selection = json.loads((cell / "selection.json").read_text(encoding="utf-8"))
            for method, name in selection.items():
                record = json.loads((cell / f"{name}.json").read_text(encoding="utf-8"))
                per_method[method].append(dict(seed=seed, arm=name, **record["selected"]))
        rows[target] = per_method
        readings[target] = {}
        for other in ("fwm", "dfa", "bp", "head"):
            deltas = [100 * (a["scoring"] - b["scoring"]) for a, b in zip(per_method["ocf"], per_method[other])]
            if len(deltas) == len(protocol["target_seeds"]):
                mean, interval = t_interval(deltas)
                readings[target][other] = dict(mean_delta_points=mean, t95=interval,
                                               reading="win" if mean > .5 else "loss" if mean < -.5 else "tie")
    write_json(output / "e1_summary.json", dict(protocol="docs/E1_FWM_BENCHMARK_PROTOCOL_20261123.md", selections=rows, readings=readings))
    lines = ["# E1: FWM's fully connected benchmark (scoring half; selection on stopping half; mean over target seeds)", ""]
    for target, per_method in rows.items():
        lines += [f"## CIFAR-100 → {target}", "", "| Method | Acc | Macro P | Macro R | Macro F1 | Macro AUC | Selected arms |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | --- |"]
        for method, entries in per_method.items():
            if entries:
                mean = {k: 100 * np.mean([e["metrics"][k] for e in entries]) for k in entries[0]["metrics"]}
                lines.append(f"| {method} | {mean['accuracy']:.2f} | {mean['macro_precision']:.2f} | {mean['macro_recall']:.2f} | "
                             f"{mean['macro_f1']:.2f} | {mean['macro_auc']:.2f} | {', '.join(e['arm'] for e in entries)} |")
        lines.append("\nOCF minus: " + "; ".join(f"{k} {v['mean_delta_points']:+.2f}" + (f" [{v['t95'][0]:+.2f}, {v['t95'][1]:+.2f}]" if v["t95"] else "")
                                                 + f" ({v['reading']})" for k, v in readings[target].items()))
        lines.append("")
    (output / "e1_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    protocol = json.loads(args.protocol.read_text(encoding="utf-8"))
    device = torch.device(args.device)
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    output, code = args.output, {p.relative_to(ROOT).as_posix(): file_hash(p) for p in code_files()}
    manifest_path = output / "manifest.json"
    if output.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest["protocol_sha256"] != json_hash(protocol) or manifest["code_sha256"] != code:
            raise ValueError("Resume requires the identical protocol and code")
    else:
        (output / "source").mkdir(parents=True)
        write_json(output / "protocol.json", protocol)
        for path in code_files():
            destination = output / "code" / path.relative_to(ROOT)
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, destination)
        manifest = dict(schema=1, created_utc=datetime.now(timezone.utc).isoformat(), protocol_sha256=json_hash(protocol), code_sha256=code,
                        torch=torch.__version__, assessment_evaluated=False, official_test_evaluated=False, development_evaluated_for="source report only")
    manifest["status"] = "running"
    write_json(manifest_path, manifest)
    try:
        source_path = output / "source" / "mlp_cifar100.pt"
        if source_path.exists():
            source_state = torch.load(source_path, map_location="cpu", weights_only=True)
        else:
            source_state = pretrain_source(protocol, ProtectedCIFAR.official_train(args.data_root, "cifar100"), device, output)
        for target in protocol["targets"]:
            data = target_training_data(args.data_root, target)
            stopping, scoring = validation_split(data, protocol["validation_per_class"], protocol["validation_seed"])
            val_ids = np.concatenate([stopping, scoring])
            val_x, val_y = data.batch(val_ids, partition="train", device=device, dtype=torch.float32)
            for seed in protocol["target_seeds"]:
                cell = output / "cells" / f"{target}_t{seed}"
                if (cell / "selection.json").exists():
                    continue
                ids = target_subset(data, protocol["per_class"], seed, val_ids)
                x, y = data.batch(ids, partition="train", device=device, dtype=torch.float32)
                tensors = (x, y, val_x, val_y, len(stopping))
                records = {}
                for arm in protocol["arms"]:
                    path = cell / f"{arm['name']}.json"
                    if path.exists():
                        records[arm["name"]] = json.loads(path.read_text(encoding="utf-8"))
                        continue
                    record, state = run_arm(arm, protocol, source_state, tensors, device, seed)
                    write_json(path, record)
                    if state is not None:
                        (cell / "states").mkdir(parents=True, exist_ok=True)
                        torch.save(state, cell / "states" / f"{arm['name']}.pt")
                    records[arm["name"]] = record
                    print(json.dumps(dict(cell=cell.name, arm=arm["name"], status=record["status"],
                                          selected=record.get("selected", {}).get("scoring"), seconds=round(record["train_seconds"], 1))), flush=True)
                selection = select(records)
                for name in [p.stem for p in (cell / "states").glob("*.pt")]:
                    if name not in selection.values():
                        (cell / "states" / f"{name}.pt").unlink()
                write_json(cell / "selection.json", selection)
        summarize(output, protocol)
        manifest["status"] = "completed"
    except BaseException as exc:
        manifest.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        manifest["updated_utc"] = datetime.now(timezone.utc).isoformat()
        write_json(manifest_path, manifest)


if __name__ == "__main__":
    main()
