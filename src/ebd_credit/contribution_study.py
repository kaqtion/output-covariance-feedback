"""Gated isolated-module discovery screen; assessment access is unavailable.

Only M2/M3 and the predeclared BP-only joint-head fallback execute here. Coupled
studies and independent confirmations need separate protocols and runners.
"""

from copy import deepcopy
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import shutil
import time

import numpy as np
import torch
from torch import nn

from .analysis_checkpoints import AnalysisCheckpoints
from .contribution_feedback import (RULES, assign_local_gradients, covariance, estimate_feedback,
                                    output_derivative, vector_metrics)
from .contribution_network import ContributionNetwork, cache_stage_features
from .data import file_hash, json_hash, private_seed
from .representation_probes import ridge_probe
from .resnet import task_loss
from .resnet_study import validation_split, target_subset, target_from_source, write_json
from .runtime import synchronize
from .state import cpu_tree, load_checkpoint, tree_hash

ROOT = Path(__file__).resolve().parents[2]


def validate(protocol):
    if protocol.get("schema") != 1 or protocol.get("study") != "isolated_contribution":
        raise ValueError("A contribution study protocol is required")
    if protocol.get("mode") not in {"discovery", "synthetic_smoke"} or protocol.get("coupling") != 0:
        raise ValueError("Only an isolated discovery or synthetic smoke is implemented")
    if protocol.get("phase") != "fixed_readout" or protocol.get("loss") != "mse":
        raise ValueError("The first contribution screen requires fixed readouts and MSE")
    if protocol.get("batch_norm") != "all_frozen" or protocol.get("weight_decay") != 0:
        raise ValueError("Backbone BN and all decay must follow the locked protocol")
    for key in ("code_width", "epochs", "batch_size", "evaluation_batch_size", "subset_per_class", "diagnostic_examples"):
        if type(protocol.get(key)) is not int or protocol[key] < 1:
            raise ValueError(f"Invalid {key}")
    if protocol["batch_size"] <= protocol["code_width"]:
        raise ValueError("The declared batch must exceed the code width")
    if not isinstance(protocol.get("rates"), list) or not protocol["rates"] or any(
            type(r) not in (int, float) or not math.isfinite(r) or r <= 0 for r in protocol["rates"]):
        raise ValueError("Positive finite rate grid required")
    if protocol["rates"] != sorted(set(protocol["rates"])):
        raise ValueError("Rates must be unique and sorted")
    epochs = protocol["evaluation_epochs"]
    if epochs != sorted(set(epochs)) or not {0, protocol["epochs"]}.issubset(epochs) or any(
            type(e) is not int or e < 0 or e > protocol["epochs"] for e in epochs):
        raise ValueError("Evaluation epochs must include zero and the horizon")
    if any(e not in epochs for e in protocol["diagnostic_epochs"]):
        raise ValueError("Diagnostics require an evaluated epoch")
    for key in ("target_seed", "module_seed"):
        if type(protocol.get(key)) is not int or protocol[key] < 0:
            raise ValueError(f"Invalid {key}")
    if protocol["validation"]["per_class"] < 2 or protocol["validation"]["per_class"] % 2:
        raise ValueError("Equal stopping/scoring halves required")
    for value in (protocol["head_warmup"]["learning_rate"], protocol["readout_learning_rate"],
                  protocol["ridge_relative"], protocol["ridge_floor"]):
        if not math.isfinite(value) or value <= 0:
            raise ValueError("Finite positive rates and ridge settings required")
    if type(protocol["head_warmup"]["epochs"]) is not int or protocol["head_warmup"]["epochs"] < 1:
        raise ValueError("Positive fixed warm-up horizon required")
    if type(protocol.get("joint_bp_fallback")) is not bool or protocol.get("rules") != list(RULES):
        raise ValueError("The five rules and explicit fallback policy are required")


def merged_batches(n, batch_size, *, seed, epoch):
    if n < 2:
        raise ValueError("At least two training samples required")
    order = torch.randperm(n, generator=torch.Generator().manual_seed(private_seed("contribution-order", seed, epoch)))
    batches = list(order.split(batch_size))
    if len(batches) > 1 and len(batches[-1]) < batch_size:
        batches[-2] = torch.cat((batches[-2], batches[-1]))
        batches.pop()
    return batches


def indices_on(ids, tensor):
    return ids.to(tensor.device)


def take(features, ids):
    return tuple(h[indices_on(ids, h)] for h in features)


def metrics(scores, labels):
    scores, labels = torch.as_tensor(scores).cpu(), labels.cpu()
    return dict(accuracy=float((scores.argmax(1) == labels).double().mean()),
                task_loss=float(task_loss(scores, labels, "mse")))


def select_epoch(curve):
    return min(curve, key=lambda e: (-curve[e]["stopping"]["accuracy"], int(e)))


def select_recipe(records):
    usable = [r for r in records if r["status"] == "completed"]
    if not usable:
        return None
    return min(usable, key=lambda r: (-r["curve"][str(r["selected_epoch"])]["stopping"]["accuracy"],
                                      r["arm"]["learning_rate"], r["arm"]["name"]))


def capacity_gate(bp_records, anchor, controls):
    selected = select_recipe(bp_records)
    strongest = max(value["stopping_accuracy"] for value in controls.values())
    if selected is None:
        return dict(passed=False, reason="No finite BP recipe", strongest_control_stopping=strongest)
    chosen = selected["curve"][str(selected["selected_epoch"]) ]
    fit = chosen["training"]["task_loss"] < anchor["training"]["task_loss"]
    anchor_gain = chosen["stopping"]["accuracy"] > anchor["stopping"]["accuracy"]
    control_gain = chosen["stopping"]["accuracy"] > strongest
    return dict(passed=fit and anchor_gain and control_gain, bp_arm=selected["arm"]["name"],
                training_loss_improves=fit, anchor_stopping_improves=anchor_gain,
                strongest_control_beaten=control_gain, strongest_control_stopping=strongest,
                selected_bp_stopping=chosen["stopping"]["accuracy"],
                reason="Require lower training loss and stopping accuracy strictly above anchor and all declared frozen controls; scoring is unused")


@torch.no_grad()
def evaluate(model, features, labels, batch_size):
    values = [model.from_features(tuple(h[start:start + batch_size] for h in features)).logits.cpu()
              for start in range(0, len(labels), batch_size)]
    scores = torch.cat(values)
    if not torch.isfinite(scores).all():
        raise FloatingPointError("Non-finite evaluation predictions")
    return metrics(scores, labels), scores.numpy()


@torch.no_grad()
def dense_features(model, features, *, kind, batch_size):
    if kind == "base":
        return features[-1].mean((2, 3))
    if kind == "multistage":
        return torch.cat([h.mean((2, 3)) for h in features], dim=1)
    if kind != "frozen_modules":
        raise ValueError("Unknown readout control")
    chunks = []
    for start in range(0, len(features[0]), batch_size):
        output = model.from_features(tuple(h[start:start + batch_size] for h in features))
        chunks.append(torch.cat((output.features[-1].mean((2, 3)), *output.codes), dim=1))
    return torch.cat(chunks)


def dense_from_heads(model):
    head = nn.Linear(model.base_head.in_features + 3 * model.code_width, model.base_head.out_features)
    head = head.to(device=model.base_head.weight.device, dtype=model.base_head.weight.dtype)
    with torch.no_grad():
        head.weight.copy_(torch.cat((model.base_head.weight, *(h.weight for h in model.readouts)), dim=1))
        head.bias.copy_(model.base_head.bias)
    return head


@torch.no_grad()
def heads_from_dense(model, head):
    offset = model.base_head.in_features
    model.base_head.weight.copy_(head.weight[:, :offset])
    model.base_head.bias.copy_(head.bias)
    for readout in model.readouts:
        readout.weight.copy_(head.weight[:, offset:offset + model.code_width])
        offset += model.code_width


def dense_epoch(head, optimizer, x, y, *, seed, epoch, batch_size):
    for ids in merged_batches(len(x), batch_size, seed=seed, epoch=epoch):
        ix = indices_on(ids, x)
        optimizer.zero_grad(set_to_none=True)
        loss = task_loss(head(x[ix]), y[ix], "mse")
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite readout loss")
        loss.backward()
        optimizer.step()


def run_control(kind, model, data, labels, protocol, directory, warm_head=None):
    directory.mkdir(parents=True, exist_ok=False)
    features = {split: dense_features(model, maps, kind=kind, batch_size=protocol["evaluation_batch_size"])
                for split, maps in data.items()}
    train, stopping, scoring = (features[k] for k in ("training", "stopping", "scoring"))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(private_seed("contribution-control", protocol["target_seed"], kind))
        head = nn.Linear(train.shape[1], model.base_head.out_features).to(train.device)
    warmup = protocol["head_warmup"]
    if warm_head is None:
        optimizer = torch.optim.Adam(head.parameters(), lr=warmup["learning_rate"], foreach=False)
        for epoch in range(1, warmup["epochs"] + 1):
            dense_epoch(head, optimizer, train, labels["training"], seed=protocol["target_seed"], epoch=-epoch,
                        batch_size=protocol["batch_size"])
    else:
        head.load_state_dict(warm_head.state_dict())
    checkpoints = AnalysisCheckpoints(directory / "checkpoints", head, family="contribution_linear_control",
                                      config=dict(in_features=train.shape[1], classes=model.base_head.out_features),
                                      context=dict(kind=kind, assessment_used=False), allow_initial_selection=True)
    optimizer = torch.optim.Adam(head.parameters(), lr=protocol["readout_learning_rate"], foreach=False)
    curve, best_score, best_predictions, steps = {}, -math.inf, None, 0
    validation = torch.cat((stopping, scoring))
    for epoch in range(protocol["epochs"] + 1):
        if epoch:
            dense_epoch(head, optimizer, train, labels["training"], seed=protocol["target_seed"], epoch=epoch,
                        batch_size=protocol["batch_size"])
            steps += len(merged_batches(len(train), protocol["batch_size"], seed=protocol["target_seed"], epoch=epoch))
        if epoch not in protocol["evaluation_epochs"]:
            continue
        with torch.no_grad():
            predictions = head(validation).cpu().numpy()
            train_predictions = head(train).cpu().numpy()
        if not np.isfinite(predictions).all():
            raise FloatingPointError("Non-finite control predictions")
        curve[str(epoch)] = dict(training=metrics(train_predictions, labels["training"]),
                                stopping=metrics(predictions[:len(stopping)], labels["stopping"]),
                                scoring=metrics(predictions[len(stopping):], labels["scoring"]))
        score = curve[str(epoch)]["stopping"]["accuracy"]
        checkpoints.consider(head, epoch=epoch, step=steps, stopping_accuracy=score)
        if score > best_score:
            best_score, best_predictions = score, predictions.copy()
    saved = checkpoints.finish(head, epoch=protocol["epochs"], step=steps)
    probe = ridge_probe(train.cpu(), labels["training"].cpu(), validation.cpu(),
                        torch.cat((labels["stopping"], labels["scoring"])).cpu(),
                        stopping_count=len(stopping), classes=model.base_head.out_features,
                        strengths=protocol["readout_ridge_strengths"])
    np.savez_compressed(directory / "predictions.npz", selected=best_predictions, final=predictions,
                        labels=torch.cat((labels["stopping"], labels["scoring"])).cpu().numpy(), stopping_count=len(stopping))
    selected_epoch = int(select_epoch(curve))
    record = dict(status="completed", kind=kind, selected_epoch=selected_epoch, curve=curve, ridge=probe, checkpoints=saved)
    write_json(directory / "result.json", record)
    return record


def feedback_diagnostics(model, features, labels, protocol):
    # Fixed training-only examples. No RNG, optimizer or model mutation.
    output = model.from_features(features)
    delta = output_derivative(output.logits, labels, "mse")
    params = tuple(model.modules_local.parameters())
    full = torch.autograd.grad(task_loss(output.logits, labels, "mse"), params, retain_graph=True)
    result, offset = [], 0
    for module, head, code, contribution in zip(model.modules_local, model.readouts, output.codes, output.contributions):
        local_params = tuple(module.parameters())
        actual = torch.cat([g.flatten() for g in full[offset:offset + len(local_params)]])
        offset += len(local_params)
        sigma = covariance(code, code)
        own = covariance(contribution, code)
        expected = head.weight.detach().double() @ sigma
        item = dict(identity_relative_error=float((own - expected).norm() / expected.norm().clamp_min(1e-30)),
                    code_mean_norm=float(code.detach().mean(0).norm()),
                    contribution_rms=float(contribution.detach().square().mean().sqrt()), rules={})
        direct = torch.autograd.grad(code, local_params, grad_outputs=delta @ head.weight.detach(), retain_graph=True)
        item["direct_vs_full"] = vector_metrics(torch.cat([g.flatten() for g in direct]), actual)
        for rule in RULES[1:]:
            matrix, stats = estimate_feedback(output.logits, code, contribution, rule=rule,
                                              ridge_relative=protocol["ridge_relative"], ridge_floor=protocol["ridge_floor"], diagnostics=True)
            gradients = torch.autograd.grad(code, local_params, grad_outputs=(delta.double() @ matrix).to(code.dtype), retain_graph=True)
            item["rules"][rule] = dict(operator=vector_metrics(matrix, head.weight), covariance=stats,
                                       gradient=vector_metrics(torch.cat([g.flatten() for g in gradients]), actual))
        result.append(item)
    return result


def run_module_arm(model, protocol, arm, data, labels, directory, context):
    directory.mkdir(parents=True, exist_ok=False)
    phase = arm.get("phase", "fixed_readout")
    model.configure_phase(phase)
    frozen = {n: t.detach().cpu().clone() for n, t in model.state_dict().items()
              if n.startswith("backbone.") or (phase == "fixed_readout" and (n.startswith("base_head.") or n.startswith("readouts.")))}
    initial = [p.detach().clone() for p in model.modules_local.parameters()]
    optimizer = torch.optim.Adam([dict(params=model.modules_local.parameters(), lr=arm["learning_rate"])] +
                                 ([dict(params=model.head_parameters(), lr=protocol["readout_learning_rate"])] if phase == "joint" else []),
                                 foreach=False)
    checkpoints = AnalysisCheckpoints(directory / "checkpoints", model, family="contribution_network", config=model.config_dict(),
                                      context=dict(context, arm=arm), allow_initial_selection=True)
    curve, diagnostics, steps, path_length, best, best_predictions = {}, {}, 0, 0., -math.inf, None
    train, y = data["training"], labels["training"]
    diag_order = torch.randperm(len(y), generator=torch.Generator().manual_seed(private_seed("contribution-probe", protocol["target_seed"])))
    diag_ids = diag_order[:min(protocol["diagnostic_examples"], len(y))]
    synchronize(y.device)
    started = time.perf_counter()
    for epoch in range(protocol["epochs"] + 1):
        step_record = None
        if epoch:
            for batch_index, ids in enumerate(merged_batches(len(y), protocol["batch_size"], seed=protocol["target_seed"], epoch=epoch)):
                inputs, target = take(train, ids), y[indices_on(ids, y)]
                optimizer.zero_grad(set_to_none=True)
                reference = None
                if batch_index == 0:
                    reference_output = model.from_features(inputs)
                    reference = torch.autograd.grad(task_loss(reference_output.logits, target, "mse"), tuple(model.modules_local.parameters()))
                before = [p.detach().clone() for p in model.modules_local.parameters()]
                if arm["rule"] == "bp":
                    objective = task_loss(model.from_features(inputs).logits, target, "mse")
                    objective.backward()
                else:
                    output = model.from_features(inputs, local=True)
                    objective = assign_local_gradients(model, output, target, rule=arm["rule"],
                                                       ridge_relative=protocol["ridge_relative"], ridge_floor=protocol["ridge_floor"])
                if not torch.isfinite(objective) or any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
                    raise FloatingPointError("Non-finite task loss or gradient")
                optimizer.step()
                displacements = [p.detach() - value for p, value in zip(model.modules_local.parameters(), before)]
                step_norm = float(torch.stack([d.square().sum() for d in displacements]).sum().sqrt())
                path_length += step_norm
                if reference is not None:
                    displacement = torch.cat([d.flatten() for d in displacements])
                    gradient = torch.cat([g.flatten() for g in reference])
                    step_record = dict(step_norm=step_norm, negative_gradient_vs_step=vector_metrics(displacement, -gradient),
                                       descent_inner_product=float(-torch.dot(displacement, gradient)))
                steps += 1
        if epoch in protocol["evaluation_epochs"]:
            row, predictions = {}, []
            for split in ("training", "stopping", "scoring"):
                row[split], scores = evaluate(model, data[split], labels[split], protocol["evaluation_batch_size"])
                if split != "training":
                    predictions.append(scores)
            predictions = np.concatenate(predictions)
            row["first_step_diagnostic"] = step_record
            row["module_path_length"] = path_length
            row["module_endpoint_distance"] = float(torch.stack([(p.detach() - v).square().sum()
                                                                  for p, v in zip(model.modules_local.parameters(), initial)]).sum().sqrt())
            curve[str(epoch)] = row
            score = row["stopping"]["accuracy"]
            checkpoints.consider(model, epoch=epoch, step=steps, stopping_accuracy=score)
            if score > best:
                best, best_predictions = score, predictions.copy()
            if epoch in protocol["diagnostic_epochs"]:
                diagnostics[str(epoch)] = feedback_diagnostics(model, take(train, diag_ids), y[indices_on(diag_ids, y)], protocol)
            write_json(directory / "progress.json", dict(epoch=epoch, arm=arm, curve=curve, elapsed_seconds=time.perf_counter() - started))
            print(json.dumps(dict(arm=arm["name"], epoch=epoch, training=row["training"], stopping=row["stopping"],
                                  elapsed_seconds=time.perf_counter() - started)), flush=True)
    for name, value in frozen.items():
        if not torch.equal(model.state_dict()[name].cpu(), value):
            raise AssertionError(f"Frozen state changed: {name}")
    saved = checkpoints.finish(model, epoch=protocol["epochs"], step=steps)
    selected = int(select_epoch(curve))
    if saved["selected"]["epoch"] != selected:
        raise AssertionError("Checkpoint selection differs from stopping-only selection")
    np.savez_compressed(directory / "predictions.npz", selected=best_predictions, final=predictions,
                        labels=torch.cat((labels["stopping"], labels["scoring"])).cpu().numpy(),
                        stopping_count=len(labels["stopping"]), selected_epoch=selected)
    synchronize(y.device)
    record = dict(status="completed", arm=arm, selected_epoch=selected, curve=curve, diagnostics=diagnostics,
                  checkpoints=saved, context=context, seconds=time.perf_counter() - started, frozen_state_verified=True,
                  timing_scope="Includes evaluations, checkpoint writing and BP diagnostics; not an efficiency benchmark")
    write_json(directory / "result.json", record)
    return record


def run_study(protocol, data, source_data, output, device):
    validate(protocol)
    synthetic = protocol["mode"] == "synthetic_smoke"
    if synthetic and not (data.dataset.startswith("synthetic") and source_data.dataset.startswith("synthetic")):
        raise ValueError("Synthetic gate override cannot be used with real data")
    if not synthetic and (data.classes != 10 or source_data.classes != 100):
        raise ValueError("Discovery requires CIFAR-100 to CIFAR-10")
    if not synthetic:
        geometry_path = ROOT / protocol["geometry_result"]
        geometry = json.loads(geometry_path.read_text(encoding="utf-8"))
        if geometry.get("status") != "passed":
            raise ValueError("Geometry gate has not passed")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "protocol.json", protocol)
    manifest = dict(status="running", created_utc=datetime.now(timezone.utc).isoformat(),
                    protocol_sha256=json_hash(protocol), data=data.identity, assessment_used=False, official_test_used=False,
                    code_sha256={}, mode=protocol["mode"], checkpoint_kind="analysis_only")
    for path in sorted((ROOT / "src/ebd_credit").glob("*.py")) + sorted((ROOT / "scripts").glob("*contribution*.py")):
        relative = path.relative_to(ROOT)
        destination = output / "source" / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, destination)
        manifest["code_sha256"][relative.as_posix()] = file_hash(path)
    write_json(output / "manifest.json", manifest)
    try:
        source_path = Path(protocol["source_checkpoint"])
        source_path = source_path if source_path.is_absolute() else ROOT / source_path
        snapshot = load_checkpoint(source_path)
        if snapshot.get("context", {}).get("data") != source_data.identity:
            raise ValueError("Source checkpoint does not match protected source data")
        halves = validation_split(data, protocol["validation"])
        excluded = np.concatenate(list(halves.values()))
        ids = dict(training=target_subset(data, protocol["subset_per_class"], protocol["target_seed"], excluded), **halves)
        for split, values in ids.items():
            data.check_indices(values, "train")
            if len(np.unique(values)) != len(values):
                raise ValueError("Duplicate split identities")
        if len(np.unique(np.concatenate(list(ids.values())))) != sum(map(len, ids.values())):
            raise ValueError("Training/stopping/scoring overlap")
        backbone = target_from_source(snapshot, data.classes, protocol["target_seed"], "cpu")
        model = ContributionNetwork(backbone, code_width=protocol["code_width"], seed=protocol["module_seed"]).to(device)
        labels, caches, cache_records = {}, {}, {}
        for split, values in ids.items():
            inputs, labels_cpu = data.batch(values, partition="train", dtype=torch.float32)
            features = cache_stage_features(model, inputs, batch_size=protocol["evaluation_batch_size"])
            cache_records[split] = dict(sample_ids=values.tolist(), sample_ids_sha256=tree_hash(values.tolist()),
                                       feature_sha256=tree_hash(features), shapes=[list(t.shape) for t in features])
            labels[split] = labels_cpu.to(device)
            caches[split] = tuple(t.to(device) for t in features)
        write_json(output / "cache_provenance.json", dict(data=data.identity, splits=cache_records, source_sha256=file_hash(source_path),
                                                          storage="In-memory float32 stage maps; no transform fitted on evaluation data"))
        initialization = cpu_tree(model.state_dict())
        dense = dense_features(model, caches["training"], kind="frozen_modules", batch_size=protocol["evaluation_batch_size"])
        head = dense_from_heads(model)
        warmup = protocol["head_warmup"]
        optimizer = torch.optim.Adam(head.parameters(), lr=warmup["learning_rate"], foreach=False)
        for epoch in range(1, warmup["epochs"] + 1):
            dense_epoch(head, optimizer, dense, labels["training"], seed=protocol["target_seed"], epoch=-epoch,
                        batch_size=protocol["batch_size"])
        heads_from_dense(model, head)
        warm_state = cpu_tree(model.state_dict())
        context = dict(target_seed=protocol["target_seed"], module_seed=protocol["module_seed"],
                       source_checkpoint_sha256=file_hash(source_path), source_seed=snapshot["context"]["source_seed"],
                       protocol_sha256=json_hash(protocol), anchor_sha256=tree_hash(warm_state),
                       initialization_sha256=tree_hash(initialization), data=data.identity, assessment_used=False)
        # An explicit shared anchor is saved even if the capacity gate later stops the study.
        anchor_writer = AnalysisCheckpoints(output / "anchor", model, family="contribution_network", config=model.config_dict(),
                                           context=context, allow_initial_selection=True)
        anchor_metrics = {split: evaluate(model, caches[split], labels[split], protocol["evaluation_batch_size"])[0] for split in ids}
        write_json(output / "anchor.json", dict(context=context, metrics=anchor_metrics, checkpoints=anchor_writer.records))
        controls, control_metrics = {}, {}
        for kind in ("base", "multistage", "frozen_modules"):
            controls[kind] = run_control(kind, model, caches, labels, protocol, output / "controls" / kind,
                                         warm_head=head if kind == "frozen_modules" else None)
            selected = controls[kind]["curve"][str(controls[kind]["selected_epoch"])]
            control_metrics[kind + "_adam"] = dict(stopping_accuracy=selected["stopping"]["accuracy"])
            control_metrics[kind + "_ridge"] = dict(stopping_accuracy=controls[kind]["ridge"]["stopping_accuracy"])
            print(json.dumps(dict(control=kind, stopping=selected["stopping"], ridge_stopping=controls[kind]["ridge"]["stopping_accuracy"])), flush=True)
        records = []

        def execute(rule, rate, phase="fixed_readout"):
            name = f"{phase}_{rule}_{rate:g}"
            arm = dict(name=name, rule=rule, learning_rate=rate, phase=phase)
            replica = deepcopy(model)
            replica.load_state_dict(warm_state)
            if tree_hash(replica.state_dict()) != context["anchor_sha256"]:
                raise AssertionError("An arm changed its starting state")
            try:
                record = run_module_arm(replica, protocol, arm, caches, labels, output / "arms" / name, context)
            except FloatingPointError as error:
                record = dict(status="failed_nonfinite", arm=arm, context=context, error=str(error))
                write_json(output / "arms" / name / "result.json", record)
            records.append(record)
            del replica

        for rate in protocol["rates"]:
            execute("bp", rate)
        gate = capacity_gate(records, anchor_metrics, control_metrics)
        gate["synthetic_override"] = synthetic
        write_json(output / "capacity_gate.json", gate)
        print(json.dumps(dict(capacity_gate=gate)), flush=True)
        if gate["passed"] or synthetic:
            for rule in RULES[1:]:
                for rate in protocol["rates"]:
                    execute(rule, rate)
        elif protocol["joint_bp_fallback"]:
            for rate in protocol["rates"]:
                execute("bp", rate, "joint")
        manifest.update(status="completed", finished_utc=datetime.now(timezone.utc).isoformat(),
                        geometry_result_sha256=None if synthetic else file_hash(geometry_path),
                        capacity_gate_passed=gate["passed"], feedback_screen_ran=gate["passed"] or synthetic,
                        arms=[r["arm"]["name"] for r in records], controls=list(controls))
        write_json(output / "manifest.json", manifest)
        result = report(output)
        write_json(output / "report.json", result)
        return result
    except BaseException as error:
        manifest.update(status="failed", error=str(error), finished_utc=datetime.now(timezone.utc).isoformat())
        write_json(output / "manifest.json", manifest)
        raise


def report(output):
    output = Path(output)
    protocol = json.loads((output / "protocol.json").read_text(encoding="utf-8"))
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    if manifest["status"] != "completed" or manifest["protocol_sha256"] != json_hash(protocol):
        raise ValueError("A completed unmodified contribution run is required")
    records, selected, summaries = [], {}, {}
    for name in manifest["arms"]:
        record = json.loads((output / "arms" / name / "result.json").read_text(encoding="utf-8"))
        if record["context"]["protocol_sha256"] != manifest["protocol_sha256"] or record["arm"]["name"] != name:
            raise ValueError("Mismatched arm provenance")
        if record["status"] == "completed" and int(select_epoch(record["curve"])) != record["selected_epoch"]:
            raise ValueError("Stored epoch differs from stopping-only selection")
        records.append(record)
    for phase in ("fixed_readout", "joint"):
        for rule in RULES:
            candidates = [r for r in records if r["arm"]["phase"] == phase and r["arm"]["rule"] == rule]
            best = select_recipe(candidates)
            if best is None:
                continue
            key = f"{phase}/{rule}"
            chosen = best["curve"][str(best["selected_epoch"])]
            selected[key] = best["arm"]["name"]
            summaries[key] = dict(learning_rate=best["arm"]["learning_rate"], selected_epoch=best["selected_epoch"],
                                 stopping=chosen["stopping"], scoring=chosen["scoring"], training=chosen["training"],
                                 rate_at_grid_edge=best["arm"]["learning_rate"] in (min(protocol["rates"]), max(protocol["rates"])))
    controls = {}
    for name in manifest["controls"]:
        record = json.loads((output / "controls" / name / "result.json").read_text(encoding="utf-8"))
        chosen = record["curve"][str(record["selected_epoch"])]
        controls[name] = dict(selected_epoch=record["selected_epoch"], stopping=chosen["stopping"], scoring=chosen["scoring"], ridge=record["ridge"])
    return dict(selected_by_stopping=selected, selected_metrics=summaries, controls=controls,
                capacity_gate=json.loads((output / "capacity_gate.json").read_text(encoding="utf-8")),
                failures=[dict(arm=r["arm"], error=r["error"]) for r in records if r["status"] != "completed"],
                exploratory=True, assessment_used=False, interval95=None,
                scope="One inspected source/target cell and module initialization; no independent confirmation or equivalence claim")
