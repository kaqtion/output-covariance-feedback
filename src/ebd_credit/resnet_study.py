"""Protected-data source training and paired ResNet transfer screens.

Runs are fresh-directory only. Checkpoints support inference/feature analysis,
not mid-epoch optimizer replay. No assessment or official-test evaluator exists.
"""

from dataclasses import replace
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
import shutil
import time

import numpy as np
import torch
from torch.nn import functional as F

from .analysis_checkpoints import AnalysisCheckpoints
from .data import file_hash, json_hash, private_seed
from .resnet import CIFARResNet, ResNetConfig, ResNetOCF, assign_ocf_gradients, task_loss
from .runtime import synchronize
from .state import cpu_tree, load_checkpoint, tree_hash

ROOT = Path(__file__).resolve().parents[2]


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".part")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def positive(value, name, *, integer=False, allow_zero=False):
    if (type(value) not in ((int,) if integer else (int, float)) or not math.isfinite(value)
            or (value < 0 if allow_zero else value <= 0)):
        raise ValueError(f"Invalid {name}")


def safe_name(name):
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", name):
        raise ValueError("Names must contain only letters, digits, underscores and hyphens")


def validate(protocol):
    if protocol.get("schema") != 1 or protocol.get("mode") not in {"source", "transfer"}:
        raise ValueError("ResNet protocol requires schema 1 and source/transfer mode")
    positive(protocol["epochs"], "epochs", integer=True)
    positive(protocol["batch_size"], "batch_size", integer=True)
    positive(protocol.get("threads", 2), "threads", integer=True)
    epochs = protocol["evaluation_epochs"]
    if (not isinstance(epochs, list) or any(type(e) is not int or not 0 <= e <= protocol["epochs"] for e in epochs)
            or epochs != sorted(set(epochs)) or not {0, protocol["epochs"]}.issubset(epochs)):
        raise ValueError("evaluation_epochs must be sorted, unique, and include zero and the horizon")
    if protocol["mode"] == "source":
        ResNetConfig(**protocol["model"])
        if protocol.get("method") != "bp" or protocol.get("dataset") != "cifar100" or protocol["model"]["num_classes"] != 100:
            raise ValueError("Source pilot supports BP on CIFAR-100 only; residual EBD is not specified")
        positive(protocol["seed"], "seed", integer=True, allow_zero=True)
        positive(protocol["learning_rate"], "learning_rate")
        positive(protocol["weight_decay"], "weight_decay", allow_zero=True)
        if type(protocol.get("augment")) is not bool:
            raise ValueError("Source augment must be boolean")
        return
    if protocol.get("target_dataset") != "cifar10" or protocol.get("batch_norm") != "frozen_statistics_trainable_affine":
        raise ValueError("Transfer requires CIFAR-10 and the declared frozen BN statistics policy")
    if protocol.get("loss") not in {"mse", "cross_entropy"}:
        raise ValueError("Transfer loss must be mse or cross_entropy")
    for key in ("subset_per_class", "evaluation_batch_size", "diagnostic_examples"):
        positive(protocol[key], key, integer=True)
    positive(protocol["head_learning_rate"], "head_learning_rate")
    positive(protocol["hidden_coefficient"], "hidden_coefficient")
    positive(protocol["weight_decay"], "weight_decay", allow_zero=True)
    positive(protocol["head_warmup"]["epochs"], "warmup epochs", integer=True, allow_zero=True)
    positive(protocol["head_warmup"]["learning_rate"], "warmup learning_rate")
    if not 0 <= protocol["ocf_decay"] <= 1:
        raise ValueError("OCF decay must lie in [0,1]")
    seeds = protocol["target_seeds"]
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Nonempty distinct target_seeds required")
    for seed in seeds:
        positive(seed, "target seed", integer=True, allow_zero=True)
    per_class = protocol["validation"]["per_class"]
    positive(per_class, "validation per_class", integer=True)
    if per_class % 2:
        raise ValueError("Validation requires equal class-stratified stopping/scoring halves")
    for collection in (protocol["arms"], protocol["backbones"]):
        if not collection or len({v["name"] for v in collection}) != len(collection):
            raise ValueError("Nonempty unique arm/backbone names required")
        for value in collection:
            safe_name(value["name"])
    for backbone in protocol["backbones"]:
        if backbone.get("method") != "bp" or not backbone.get("checkpoint"):
            raise ValueError("Only declared BP ResNet source checkpoints are supported")
    for arm in protocol["arms"]:
        if set(arm) != {"name", "rule", "body_learning_rate"} or arm["rule"] not in {"head", "bp", "ocf"}:
            raise ValueError("Arms specify name, head/bp/ocf rule and body_learning_rate only")
        positive(arm["body_learning_rate"], "body_learning_rate")
    if protocol.get("stage") not in {"screen", "confirmation"}:
        raise ValueError("Declare screen or confirmation stage")
    if protocol["stage"] == "confirmation":
        rules = [a["rule"] for a in protocol["arms"]]
        if rules.count("bp") != 1 or rules.count("ocf") != 1 or rules.count("head") > 1:
            raise ValueError("Confirmation requires one locked BP and OCF recipe")


def begin_run(output, protocol, data):
    validate(protocol)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    paths = sorted((ROOT / "src/ebd_credit").glob("*.py"))
    paths += [ROOT / "scripts" / name for name in ("run_resnet_study.py", "report_resnet_study.py", "probe_resnet_study.py")]
    code = {}
    for path in paths:
        if path.is_file():
            relative = path.relative_to(ROOT)
            destination = output / "source" / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, destination)
            code[relative.as_posix()] = file_hash(path)
    write_json(output / "protocol.json", protocol)
    manifest = dict(schema=1, status="running", created_utc=datetime.now(timezone.utc).isoformat(),
                    protocol_sha256=json_hash(protocol), code_sha256=code, data=data.identity,
                    assessment_used=False, official_test_used=False, mode=protocol["mode"],
                    checkpoint_kind="analysis_only", cells=[])
    write_json(output / "manifest.json", manifest)
    return output, manifest


def finish_run(output, manifest, error=None):
    manifest.update(status="completed" if error is None else "failed", updated_utc=datetime.now(timezone.utc).isoformat())
    if error is not None:
        manifest["error"] = f"{type(error).__name__}: {error}"
    write_json(output / "manifest.json", manifest)


@torch.no_grad()
def evaluate(model, inputs, labels, *, loss, batch_size=256):
    model.eval()
    device = next(model.parameters()).device
    scores = torch.cat([model(inputs[i:i + batch_size].to(device)).cpu() for i in range(0, len(inputs), batch_size)])
    if not torch.isfinite(scores).all():
        raise FloatingPointError("Non-finite evaluation predictions")
    return dict(examples=len(labels), accuracy=float((scores.argmax(1) == labels).float().mean()),
                mse=float(task_loss(scores, labels, "mse")), cross_entropy=float(task_loss(scores, labels, "cross_entropy")),
                task_loss=float(task_loss(scores, labels, loss))), scores.numpy()


def tensor_metrics(scores, labels, loss):
    values = torch.as_tensor(scores)
    return dict(accuracy=float((values.argmax(1) == labels).float().mean()),
                mse=float(task_loss(values, labels, "mse")), task_loss=float(task_loss(values, labels, loss)))


def validation_split(data, spec):
    # Same split identities as the original CNN screen, to keep the assessment untouched.
    generator = np.random.default_rng(private_seed("screen-validation", spec["seed"]))
    halves = {"stopping": [], "scoring": []}
    for label in range(data.classes):
        pool = data.splits["train"][data.labels[data.splits["train"]] == label]
        chosen = generator.choice(pool, spec["per_class"], replace=False)
        half = len(chosen) // 2
        halves["stopping"].extend(chosen[:half].tolist())
        halves["scoring"].extend(chosen[half:].tolist())
    return {key: np.sort(value).astype(np.int64) for key, value in halves.items()}


def target_subset(data, per_class, seed, excluded):
    generator = np.random.default_rng(private_seed("screen-subset", seed, per_class))
    pool = data.splits["train"][~np.isin(data.splits["train"], excluded)]
    return np.concatenate([generator.choice(pool[data.labels[pool] == label], per_class, replace=False)
                           for label in range(data.classes)])


def augment_batch(x, seed):
    """Stateless reflection-pad-4 crop and horizontal flip, on normalized images."""
    generator = torch.Generator().manual_seed(seed)
    offsets = torch.randint(0, 9, (len(x), 2), generator=generator)
    padded = F.pad(x, (4, 4, 4, 4), mode="reflect")
    cropped = torch.stack([padded[i, :, top:top + 32, left:left + 32] for i, (top, left) in enumerate(offsets.tolist())])
    flipped = (torch.rand(len(x), generator=generator) < .5).to(x.device).view(-1, 1, 1, 1)
    return torch.where(flipped, cropped.flip(-1), cropped)


def train_epoch(model, optimizer, inputs, labels, *, epoch, seed, batch_size, rule, loss,
                feedback=None, coefficient=.1, augment=False, source=False):
    if source:
        model.train()
    else:
        model.transfer_mode(rule)
    device = next(model.parameters()).device
    order = torch.randperm(len(inputs), generator=torch.Generator().manual_seed(private_seed("resnet-order", seed, epoch)))
    total, steps = 0., 0
    for start in range(0, len(inputs), batch_size):
        chosen = order[start:start + batch_size]
        x, y = inputs[chosen].to(device), labels[chosen].to(device)
        if augment:
            x = augment_batch(x, private_seed("resnet-augmentation", seed, epoch, start))
        optimizer.zero_grad(set_to_none=True)
        if rule == "ocf":
            logits, activities, _ = model.forward_with_sites(x, local=True)
            objective = assign_ocf_gradients(model, logits, activities, y, feedback, coefficient=coefficient, loss=loss)
        else:
            objective = task_loss(model(x), y, loss)
            objective.backward()
        if not torch.isfinite(objective):
            raise FloatingPointError("Non-finite training loss")
        optimizer.step()
        total += float(objective.detach()) * len(chosen)
        steps += 1
    return dict(task_loss=total / len(inputs), steps=steps)


def run_source(protocol, data, output, device):
    output, manifest = begin_run(output, protocol, data)
    try:
        if data.classes != 100:
            raise ValueError("Source data must have 100 classes")
        torch.manual_seed(protocol["seed"])
        model = CIFARResNet(ResNetConfig(**protocol["model"])).to(device)
        x, y = data.batch(data.splits["train"], partition="train", dtype=torch.float32)
        dev_x, dev_y = data.batch(data.splits["development"], partition="development", dtype=torch.float32)
        optimizer = torch.optim.SGD(model.parameters(), lr=protocol["learning_rate"], momentum=.9,
                                    weight_decay=protocol["weight_decay"], nesterov=True)
        checkpoints = AnalysisCheckpoints(output / "checkpoints", model, family="cifar_resnet", config=model.config.to_dict(),
                         context=dict(method="bp", source_seed=protocol["seed"], data=data.identity,
                                      protocol_sha256=json_hash(protocol), assessment_used=False))
        curve = {"0": evaluate(model, dev_x, dev_y, loss="cross_entropy")[0]}
        steps, start = 0, time.perf_counter()
        for epoch in range(1, protocol["epochs"] + 1):
            for group in optimizer.param_groups:
                group["lr"] = protocol["learning_rate"] * .5 * (1 + math.cos(math.pi * (epoch - 1) / protocol["epochs"]))
            training = train_epoch(model, optimizer, x, y, epoch=epoch, seed=protocol["seed"], batch_size=protocol["batch_size"],
                                   rule="bp", loss="cross_entropy", augment=protocol["augment"], source=True)
            steps += training["steps"]
            if epoch in protocol["evaluation_epochs"]:
                curve[str(epoch)] = evaluate(model, dev_x, dev_y, loss="cross_entropy")[0]
                checkpoints.consider(model, epoch=epoch, step=steps, stopping_accuracy=curve[str(epoch)]["accuracy"])
            write_json(output / "progress.json", dict(epoch=epoch, training=training, curve=curve))
            print(json.dumps(dict(mode="source", epoch=epoch, training=training,
                                  development=curve.get(str(epoch)))), flush=True)
        synchronize(device)
        saved = checkpoints.finish(model, epoch=epoch, step=steps)
        write_json(output / "result.json", dict(curve=curve, checkpoints=saved, seconds=time.perf_counter() - start,
                                                selected_epoch=saved["selected"]["epoch"]))
    except BaseException as error:
        finish_run(output, manifest, error)
        raise
    finish_run(output, manifest)


def target_from_source(snapshot, classes, seed, device):
    if snapshot.get("family") != "cifar_resnet" or snapshot.get("context", {}).get("method") != "bp":
        raise ValueError("A declared BP-pretrained CIFAR ResNet checkpoint is required")
    config = replace(ResNetConfig(**snapshot["config"]), num_classes=classes)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(private_seed("resnet-head", seed))
        model = CIFARResNet(config)
    result = model.load_state_dict({k: v for k, v in snapshot["model"].items() if not k.startswith("head.")}, strict=False)
    if set(result.missing_keys) != {"head.weight", "head.bias"} or result.unexpected_keys:
        raise ValueError("Source backbone state does not match target architecture")
    return model.to(device)


def transfer_optimizer(model, *, body_rate, head_rate, weight_decay, rule):
    model.transfer_mode(rule)
    groups = [dict(params=list(model.head.parameters()), lr=head_rate)]
    if rule != "head":
        groups.append(dict(params=[p for n, p in model.named_parameters() if not n.startswith("head.")], lr=body_rate))
    return torch.optim.Adam(groups, weight_decay=weight_decay, foreach=False)


@torch.no_grad()
def health(model, anchor, inputs, batch_size=128):
    model.eval()
    device, zeros, counts, ever = next(model.parameters()).device, {}, {}, {}
    for start in range(0, len(inputs), batch_size):
        _, activities, _ = model.forward_with_sites(inputs[start:start + batch_size].to(device))
        for (name, _), activity in zip(model.sites(), activities):
            zeros[name] = zeros.get(name, 0) + int((activity == 0).sum())
            counts[name] = counts.get(name, 0) + activity.numel()
            active = (activity > 0).any((0, 2, 3))
            ever[name] = active if name not in ever else ever[name] | active
    weights = {}
    for name, site in model.sites():
        initial = anchor[name + ".conv.weight"].to(device)
        current = site.conv.weight
        norm = initial.norm().clamp_min(1e-30)
        weights[name] = dict(relative_displacement=float((current - initial).norm() / norm),
                             norm_ratio=float(current.norm() / norm),
                             weight_cosine=float(F.cosine_similarity(current.flatten(), initial.flatten(), dim=0)))
    return dict(weights=weights, zero_fraction={n: zeros[n] / counts[n] for n in zeros},
                never_active_channels={n: float((~v).float().mean()) for n, v in ever.items()}, examples=len(inputs))


def run_transfer_arm(model, protocol, arm, inputs, labels, validation, cell_dir, context):
    device, directory = next(model.parameters()).device, Path(cell_dir) / arm["name"]
    directory.mkdir(parents=True, exist_ok=False)
    anchor = cpu_tree(model.state_dict())
    optimizer = transfer_optimizer(model, body_rate=arm["body_learning_rate"], head_rate=protocol["head_learning_rate"],
                                    weight_decay=protocol["weight_decay"], rule=arm["rule"])
    checkpoints = AnalysisCheckpoints(directory / "checkpoints", model, family="cifar_resnet", config=model.config.to_dict(),
                    context=dict(context, arm=arm, loss=protocol["loss"], selection="stopping_accuracy", assessment_used=False))
    feedback = None
    synchronize(device)
    start = time.perf_counter()
    if arm["rule"] == "ocf":
        feedback = ResNetOCF.calibrate(model, inputs, decay=protocol["ocf_decay"], batch_size=protocol["batch_size"])
    synchronize(device)
    calibration_seconds = time.perf_counter() - start
    curve, training_curve, health_curve = {}, {}, {}
    diagnostic_ids = torch.randperm(len(inputs), generator=torch.Generator().manual_seed(
        private_seed("resnet-diagnostics", context["target_seed"])))[:protocol["diagnostic_examples"]]
    batch_size = protocol["evaluation_batch_size"]
    vx, vy, cut = validation
    selected_scores, best, steps = None, -math.inf, 0
    for epoch in range(protocol["epochs"] + 1):
        if epoch:
            training = train_epoch(model, optimizer, inputs, labels, epoch=epoch, seed=context["target_seed"],
                                   batch_size=protocol["batch_size"], rule=arm["rule"], loss=protocol["loss"],
                                   feedback=feedback, coefficient=protocol["hidden_coefficient"])
            steps += training["steps"]
        if epoch in protocol["evaluation_epochs"]:
            metrics, scores = evaluate(model, vx, vy, loss=protocol["loss"], batch_size=batch_size)
            metrics["halves"] = {"stopping": tensor_metrics(scores[:cut], vy[:cut], protocol["loss"]),
                                  "scoring": tensor_metrics(scores[cut:], vy[cut:], protocol["loss"])}
            curve[str(epoch)] = metrics
            training_curve[str(epoch)] = evaluate(model, inputs, labels, loss=protocol["loss"], batch_size=batch_size)[0]
            health_curve[str(epoch)] = health(model, anchor, inputs[diagnostic_ids])
            if epoch:
                accuracy = metrics["halves"]["stopping"]["accuracy"]
                checkpoints.consider(model, epoch=epoch, step=steps, stopping_accuracy=accuracy)
                if accuracy > best:
                    selected_scores, best = scores.copy(), accuracy
        write_json(directory / "progress.json", dict(epoch=epoch, steps=steps, curve=curve))
    saved = checkpoints.finish(model, epoch=epoch, step=steps)
    np.savez_compressed(directory / "selected_scores.npz", scores=selected_scores, labels=vy.numpy(), stopping_count=cut,
                        epoch=saved["selected"]["epoch"])
    np.savez_compressed(directory / "final_scores.npz", scores=scores, labels=vy.numpy(), stopping_count=cut, epoch=epoch)
    synchronize(device)
    record = dict(status="completed", arm=arm, context=context, anchor_sha256=tree_hash(anchor),
                  curve=curve, training_curve=training_curve, health=health_curve, checkpoints=saved,
                  selected_epoch=saved["selected"]["epoch"], calibration_seconds=calibration_seconds,
                  total_seconds=time.perf_counter() - start, batch_norm=protocol["batch_norm"],
                  diagnostic_subset_offsets=diagnostic_ids.tolist())
    write_json(directory / "result.json", record)
    return record


def run_transfer(protocol, data, source_data, output, device):
    output, manifest = begin_run(output, protocol, data)
    try:
        halves = validation_split(data, protocol["validation"])
        excluded = np.concatenate(list(halves.values()))
        vx, vy = data.batch(excluded, partition="train", dtype=torch.float32)
        validation = vx, vy, len(halves["stopping"])
        write_json(output / "validation.json", dict(data=data.identity, **{k: v.tolist() for k, v in halves.items()}))
        for spec in protocol["backbones"]:
            path = Path(spec["checkpoint"])
            path = path if path.is_absolute() else ROOT / path
            snapshot = load_checkpoint(path)
            if snapshot.get("context", {}).get("data") != source_data.identity:
                raise ValueError("Source checkpoint identity does not match the protected source data")
            if snapshot["config"]["num_classes"] != 100 or source_data.classes != 100 or data.classes != 10:
                raise ValueError("Pilot requires CIFAR-100 to CIFAR-10")
            for seed in protocol["target_seeds"]:
                ids = target_subset(data, protocol["subset_per_class"], seed, excluded)
                inputs, labels = data.batch(ids, partition="train", dtype=torch.float32)
                anchor = target_from_source(snapshot, data.classes, seed, device)
                warmup = protocol["head_warmup"]
                optimizer = transfer_optimizer(anchor, body_rate=warmup["learning_rate"], head_rate=warmup["learning_rate"],
                                                weight_decay=protocol["weight_decay"], rule="head")
                for epoch in range(1, warmup["epochs"] + 1):
                    train_epoch(anchor, optimizer, inputs, labels, epoch=epoch, seed=private_seed("resnet-warmup", seed),
                                batch_size=protocol["batch_size"], rule="head", loss=protocol["loss"])
                state = cpu_tree(anchor.state_dict())
                cell = f"{spec['name']}_pc{protocol['subset_per_class']}_t{seed}"
                cell_dir = output / "cells" / cell
                context = dict(cell=cell, backbone=spec["name"], source_seed=snapshot["context"]["source_seed"],
                               target_seed=seed, source_checkpoint_sha256=file_hash(path),
                               data=data.identity, subset_ids=ids.tolist(), subset_sha256=tree_hash(ids.tolist()),
                               protocol_sha256=json_hash(protocol), anchor_sha256=tree_hash(state))
                write_json(cell_dir / "anchor.json", context)
                for arm in protocol["arms"]:
                    model = CIFARResNet(anchor.config).to(device)
                    model.load_state_dict(state)
                    try:
                        record = run_transfer_arm(model, protocol, arm, inputs, labels, validation, cell_dir, context)
                    except FloatingPointError as error:
                        record = dict(status="failed_nonfinite", arm=arm, context=context, error=str(error))
                        write_json(cell_dir / arm["name"] / "result.json", record)
                    print(json.dumps(dict(cell=cell, arm=arm["name"], status=record["status"],
                                          selected_epoch=record.get("selected_epoch"), seconds=record.get("total_seconds"))), flush=True)
                    del model
                manifest["cells"].append(cell)
                write_json(output / "manifest.json", manifest)
    except BaseException as error:
        finish_run(output, manifest, error)
        raise
    finish_run(output, manifest)


def blocked_contrast(rows):
    """Target-seed blocks, conditional on a fixed complete source set; never n=source*target IID."""
    sources = sorted({row["source"] for row in rows})
    seeds = sorted({row["target"] for row in rows})
    pairs = {(r["source"], r["target"]) for r in rows}
    if not rows or len(pairs) != len(rows) or len(rows) != len(sources) * len(seeds):
        raise ValueError("A complete, nonduplicated source-by-target contrast is required")
    blocks = {str(seed): float(np.mean([r["difference"] for r in rows if r["target"] == seed])) for seed in seeds}
    means = np.array(list(blocks.values()))
    # Exact tabulated .975 quantiles for the small pilot designs; no low-df asymptotic expansion.
    critical = {1: 12.7062047364, 2: 4.3026527299, 3: 3.1824463053, 4: 2.7764451052,
                5: 2.5705818356, 6: 2.4469118488, 7: 2.3646242516, 8: 2.3060041352, 9: 2.2621571629}
    interval = None
    if len(means) - 1 in critical:
        half = critical[len(means) - 1] * float(means.std(ddof=1)) / math.sqrt(len(means))
        interval = [float(means.mean()) - half, float(means.mean()) + half]
    return dict(mean=float(means.mean()), by_target_seed=blocks, target_blocks=len(means), interval95=interval,
                positive_cells=sum(r["difference"] > 0 for r in rows), cells=rows,
                by_source={s: float(np.mean([r["difference"] for r in rows if r["source"] == s])) for s in sources},
                scope="Conditional on fixed source checkpoints and evaluation examples; t assumptions with few target blocks. "
                      "No interval for fewer than 2 or more than 10 blocks; not an independent assessment.")


def report(run):
    run = Path(run)
    protocol = json.loads((run / "protocol.json").read_text(encoding="utf-8"))
    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    if manifest["status"] != "completed" or protocol["mode"] != "transfer" or json_hash(protocol) != manifest["protocol_sha256"]:
        raise ValueError("A completed, unmodified transfer run is required")
    expected = [f"{b['name']}_pc{protocol['subset_per_class']}_t{s}" for b in protocol["backbones"] for s in protocol["target_seeds"]]
    if sorted(expected) != sorted(manifest["cells"]):
        raise ValueError("Incomplete cell set")
    records, summary, failed = {}, {}, {}
    for arm in protocol["arms"]:
        values = []
        for cell in expected:
            record = json.loads((run / "cells" / cell / arm["name"] / "result.json").read_text(encoding="utf-8"))
            if record["arm"] != arm or record["context"]["protocol_sha256"] != manifest["protocol_sha256"]:
                raise ValueError("Mismatched arm record")
            if record["status"] == "failed_nonfinite":
                failed.setdefault(arm["name"], []).append(cell)
                continue
            if record["status"] != "completed":
                raise ValueError("Incomplete arm record")
            selected = min((e for e in record["curve"] if int(e) > 0),
                           key=lambda e: (-record["curve"][e]["halves"]["stopping"]["accuracy"], int(e)))
            if int(selected) != record["selected_epoch"]:
                raise ValueError("Stored checkpoint selection disagrees with stopping-half rule")
            records[cell, arm["name"]] = record
            values.append(record["curve"][selected]["halves"])
        summary[arm["name"]] = dict(rule=arm["rule"], body_learning_rate=arm["body_learning_rate"],
                                   status="excluded_nonfinite" if arm["name"] in failed else "completed",
                                   **({half: 100 * float(np.mean([v[half]["accuracy"] for v in values])) for half in ("stopping", "scoring")}
                                      if arm["name"] not in failed else {}))
    selected = {}
    for rule in ("head", "bp", "ocf"):
        options = [a for a in protocol["arms"] if a["rule"] == rule and a["name"] not in failed]
        if options:
            selected[rule] = min(options, key=lambda a: (-summary[a["name"]]["stopping"], a["body_learning_rate"], a["name"]))["name"]
    contrast = None
    if "bp" in selected and "ocf" in selected:
        rows = []
        for cell in expected:
            ocf, bp = (records[cell, selected[rule]] for rule in ("ocf", "bp"))
            score = lambda r: r["curve"][str(r["selected_epoch"])]["halves"]["scoring"]["accuracy"]
            rows.append(dict(source=ocf["context"]["backbone"], target=ocf["context"]["target_seed"], difference=100 * (score(ocf) - score(bp))))
        contrast = blocked_contrast(rows)
    edge = {}
    if protocol["stage"] == "screen":
        for rule in ("bp", "ocf"):
            rates = [a["body_learning_rate"] for a in protocol["arms"] if a["rule"] == rule]
            if rule in selected:
                edge[rule] = summary[selected[rule]]["body_learning_rate"] in (min(rates), max(rates))
    return dict(stage=protocol["stage"], arms=summary, selected_by_stopping=selected, rate_selection_at_grid_edge=edge, ocf_minus_bp=contrast,
                failed_cells_by_arm=failed, failure_policy="Exclude a recipe from selection if any cell is non-finite; report every failure.",
                exploratory=True, assessment_used=False)
