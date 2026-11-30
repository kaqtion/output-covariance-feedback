"""Run a declared backbone -> CIFAR-10 or SVHN local adaptation screen with resumable per-arm records.

Training-partition examples supply target subsets, head warmup and calibration. Evaluation uses the complete
target development partition or, when the protocol declares a validation split, class-stratified stopping and
scoring halves of training-partition examples that no target subset uses; the development partition is then not
loaded. Assessment and official-test data are never loaded.
"""

import argparse
from contextlib import contextmanager
from dataclasses import replace
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import shutil
import time

import numpy as np
import torch
from torch.nn import functional as F

from ebd_credit.classification import classification_metrics
from ebd_credit.analysis_checkpoints import AnalysisCheckpoints
from ebd_credit.cnn import EBDCNN, LAYER_NAMES
from ebd_credit.config import EBDConfig
from ebd_credit.data import ProtectedCIFAR, file_hash, json_hash, private_seed, target_training_data
from ebd_credit.feedback import (LearnedDirectFeedback, OutputCovarianceFeedback, broadcast_gradients, jacobian_feedback,
                                 random_feedback, readout_gradient)
from ebd_credit.histories import initialize_histories
from ebd_credit.history_calibration import calibrate_correlations
from ebd_credit.local_losses import LocalClassifiers
from ebd_credit.local_update import commit_local_update, propose_local_update
from ebd_credit.objectives import own_surrogate
from ebd_credit.runtime import configure_device, synchronize
from ebd_credit.state import load_checkpoint, tree_hash
from ebd_credit.transfer import backbone_from_snapshot, backbone_hash, build_target, project_displacement, project_norm, warm_head

ROOT = Path(__file__).resolve().parents[1]
RULES = ("head", "bp", "ocf", "dfa", "jacfb", "dkp", "ebd_native", "restore", "local")
BROADCAST_RULES = ("ocf", "dfa", "jacfb", "dkp")
OPTIMIZER_RULES = ("head", "bp", "local") + BROADCAST_RULES
ARM_KEYS = {"name", "rule", "learning_rate", "epochs", "frozen_layers", "bp_layers", "displacement_ball", "precondition", "refresh_epochs",
            "lr_schedule", "hidden_weight_decay", "norm_cap", "weight_decay", "layer_learning_rates", "anchor_penalty", "dropout"}
LR_SCHEDULES = ("constant", "cosine")
HIDDEN = LAYER_NAMES[:4]
HALVES = ("stopping", "scoring")


def write_json(path, value):
    temporary = path.with_name(path.name + ".part")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def code_files():
    return sorted((ROOT / "src/ebd_credit").glob("*.py")) + [Path(__file__).resolve()] + sorted((ROOT / "tests").glob("*.py"))


def validate(protocol):
    if type(protocol.get("save_checkpoints", False)) is not bool:
        raise ValueError("save_checkpoints must be true or false")
    names = [arm["name"] for arm in protocol["arms"]]
    if len(set(names)) != len(names):
        raise ValueError("Arm names must be unique")
    horizon, evaluated = protocol["epochs"], set(protocol["evaluation_epochs"])
    if protocol["target_dataset"] not in ("cifar10", "svhn") or 0 not in evaluated or horizon not in evaluated:
        raise ValueError("Target must be CIFAR-10 or SVHN and evaluation epochs must include 0 and the final epoch")
    for arm in protocol["arms"]:
        rule, unknown = arm["rule"], set(arm) - ARM_KEYS
        frozen, bp_layers = set(arm.get("frozen_layers", [])), set(arm.get("bp_layers", []))
        epochs, decay, caps = arm.get("epochs", horizon), arm.get("hidden_weight_decay", 0.), arm.get("norm_cap", {})
        rates, penalty = arm.get("layer_learning_rates", {}), arm.get("anchor_penalty")
        number = lambda v: type(v) in (int, float) and math.isfinite(v)
        problems = [f"unknown keys {sorted(unknown)}" if unknown else "", "unknown rule" if rule not in RULES else "",
                    "epochs must be an evaluated integer within the horizon" if type(epochs) is not int or not 1 <= epochs <= horizon or epochs not in evaluated else "",
                    "layer lists must name hidden blocks and be disjoint" if not (frozen | bp_layers) <= set(HIDDEN) or frozen & bp_layers else "",
                    "backpropagated blocks require a broadcast rule" if bp_layers and rule not in BROADCAST_RULES else "",
                    "head-only arms take no layer, displacement, hidden weight-decay or norm-cap options"
                    if rule == "head" and (frozen or bp_layers or {"displacement_ball", "hidden_weight_decay", "norm_cap"} & set(arm)) else "",
                    "precondition/refresh_epochs apply only to jacfb" if rule != "jacfb" and ({"precondition", "refresh_epochs"} & set(arm)) else "",
                    "displacement_ball must be positive" if "displacement_ball" in arm and not arm["displacement_ball"] > 0 else "",
                    "refresh_epochs must be a nonnegative integer" if type(arm.get("refresh_epochs", 0)) is not int or arm.get("refresh_epochs", 0) < 0 else "",
                    "lr_schedule must be constant or cosine" if arm.get("lr_schedule", "constant") not in LR_SCHEDULES else "",
                    "lr_schedule, weight_decay, hidden_weight_decay and norm_cap apply only to head, bp and broadcast rules"
                    if rule not in OPTIMIZER_RULES and ({"lr_schedule", "weight_decay", "hidden_weight_decay", "norm_cap"} & set(arm)) else "",
                    "hidden_weight_decay must be a finite nonnegative number" if type(decay) not in (int, float) or not math.isfinite(decay) or decay < 0 else "",
                    "weight_decay must be a finite nonnegative number" if "weight_decay" in arm and (type(arm["weight_decay"]) not in (int, float)
                                                                                                    or not math.isfinite(arm["weight_decay"]) or arm["weight_decay"] < 0) else "",
                    "norm_cap must map trainable hidden blocks to finite positive ratios"
                    if "norm_cap" in arm and (not isinstance(caps, dict) or not caps or not set(caps) <= set(HIDDEN) or set(caps) & frozen
                                              or any(type(v) not in (int, float) or not math.isfinite(v) or v <= 0 for v in caps.values())) else "",
                    "layer_learning_rates must map layer names to finite positive rates"
                    if "layer_learning_rates" in arm and (not isinstance(rates, dict) or not rates or not set(rates) <= set(LAYER_NAMES)
                                                          or any(not number(v) or v <= 0 for v in rates.values())) else "",
                    "anchor_penalty needs trainable hidden layers and a finite positive strength"
                    if penalty is not None and (not isinstance(penalty, dict) or set(penalty) != {"layers", "strength"}
                                                or not penalty["layers"] or not set(penalty["layers"]) <= set(HIDDEN)
                                                or set(penalty["layers"]) & frozen or not number(penalty["strength"]) or penalty["strength"] <= 0) else "",
                    "layer_learning_rates and anchor_penalty apply only to head, bp and broadcast rules"
                    if rule not in OPTIMIZER_RULES and ({"layer_learning_rates", "anchor_penalty"} & set(arm)) else "",
                    "dropout applies only to bp (a broadcast rule's covariance would see the masks) and must lie in [0, 1)"
                    if "dropout" in arm and (rule != "bp" or not number(arm["dropout"]) or not 0 <= arm["dropout"] < 1) else "",
                    "missing ocf_decay" if rule == "ocf" and "ocf_decay" not in protocol else "",
                    "missing dkp_decay" if rule == "dkp" and "dkp_decay" not in protocol else "",
                    "local arms warm their classifiers with the protocol's head_warmup"
                    if rule == "local" and "head_warmup" not in protocol else ""]
        problems = [p for p in problems if p]
        if problems:
            raise ValueError(f"Invalid arm {arm['name']}: {'; '.join(problems)}")
    for spec in protocol["backbones"]:
        if not set(spec.get("arms", names)) <= set(names):
            raise ValueError(f"Unknown arm listed for backbone {spec['name']}")
    if any(type(e) is not int or not 0 <= e <= horizon for e in protocol.get("trajectory_alignment_epochs", [])):
        raise ValueError("Trajectory alignment epochs must lie within the horizon")
    validation = protocol.get("validation")
    if validation is not None and (not isinstance(validation, dict) or set(validation) != {"per_class", "seed"}
                                   or type(validation["per_class"]) is not int or validation["per_class"] < 2 or validation["per_class"] % 2
                                   or type(validation["seed"]) is not str or not validation["seed"]):
        raise ValueError("Validation needs exactly an even per_class of at least 2 and a nonempty seed label")
    if type(protocol.get("health_diagnostics", False)) is not bool:
        raise ValueError("health_diagnostics must be true or false")
    slope = protocol.get("negative_slope", 0.)
    if type(slope) not in (int, float) or not math.isfinite(slope) or not 0 <= slope < 1:
        raise ValueError("negative_slope must lie in [0, 1)")
    if slope and any(arm["rule"] in ("ebd_native", "restore") for arm in protocol["arms"]):
        raise ValueError("Native EBD and restoration arms require ReLU backbones")
    every = protocol.get("step_diagnostics_every")
    if every is not None and (type(every) is not int or every < 1):
        raise ValueError("step_diagnostics_every must be a positive integer")
    if every is not None and any(arm["rule"] not in OPTIMIZER_RULES for arm in protocol["arms"]):
        raise ValueError("Step diagnostics apply only to head, bp and broadcast rules")
    if type(protocol.get("training_evaluation", False)) is not bool:
        raise ValueError("training_evaluation must be true or false")
    if protocol.get("precision", "float64") not in ("float64", "float32_stats64"):
        raise ValueError("precision must be float64 or float32_stats64")
    if protocol.get("precision", "float64") != "float64" and (protocol.get("trajectory_alignment_epochs")
                                                             or any(spec.get("alignment", True) for spec in protocol["backbones"])):
        raise ValueError("Alignment diagnostics are float64-only; disable them for float32_stats64 screens")


def target_config(protocol, rule, learning_rate):
    """Target configuration; ``negative_slope`` (default 0, ReLU) must match the backbones' activation."""
    base = EBDConfig.transfer_pilot(num_classes=10)
    base = replace(base, history_policy="native_random", weight_decay=protocol["weight_decay"], precision=protocol.get("precision", "float64"),
                   covariance_coefficients=(1e-6,) * 4 + (protocol["readout_covariance_coefficient"],),
                   cnn=replace(base.cnn, negative_slope=protocol.get("negative_slope", 0.)))
    schedule = replace(base.schedule, learning_rate=learning_rate)
    if rule == "restore":
        return replace(base, history_policy="calibrated", sparsity_coefficients=(0.,) * 5,
                       covariance_coefficients=(0.,) * 4 + (protocol["readout_covariance_coefficient"],),
                       schedule=replace(schedule, correlation_decay=protocol["restore_correlation_decay"]))
    return replace(base, schedule=schedule)


def compact(metrics):
    return {key: metrics[key] for key in ("accuracy", "mse", "macro_f1", "macro_auc")}


def evaluation_entry(metrics, scores, labels, halves):
    """Compact metrics; with validation halves, also each half's metrics from the same scores."""
    entry = compact(metrics)
    if halves is not None:
        entry["halves"] = {name: compact(classification_metrics(scores[part], labels[part])) for name, part in halves.items()}
    return entry


def lr_factor(schedule, step, total):
    """Multiplier of the base learning rate for zero-based optimizer step ``step`` of ``total``."""
    if schedule == "constant":
        return 1.
    if schedule == "cosine":
        return .5 * (1 + math.cos(math.pi * step / total))
    raise ValueError("Unknown learning-rate schedule")


def make_optimizer(model, arm, config):
    """Adam with coupled weight decay: ``weight_decay`` replaces the protocol's for every parameter (the head warmup
    keeps the protocol's), and ``hidden_weight_decay`` replaces it for the four hidden weights."""
    options = dict(lr=arm["learning_rate"], betas=config.adam_betas, eps=config.adam_epsilon, foreach=False)
    decay = arm.get("weight_decay", config.weight_decay)
    if "layer_learning_rates" in arm:
        rates, groups, seen = arm["layer_learning_rates"], [], set()
        for name, layer in zip(LAYER_NAMES, model.layers):
            parameters = [p for p in (layer.weight, layer.bias) if p is not None]
            seen.update(id(p) for p in parameters)
            groups.append(dict(params=parameters, lr=rates.get(name, arm["learning_rate"]),
                               weight_decay=arm["hidden_weight_decay"] if name in HIDDEN and "hidden_weight_decay" in arm else decay))
        rest = [p for p in model.parameters() if id(p) not in seen]
        return torch.optim.Adam(groups + ([dict(params=rest, lr=arm["learning_rate"], weight_decay=decay)] if rest else []), **options)
    if "hidden_weight_decay" not in arm:
        return torch.optim.Adam(model.parameters(), weight_decay=decay, **options)
    hidden = {id(layer.weight) for layer in model.layers[:4]}
    return torch.optim.Adam([dict(params=[p for p in model.parameters() if id(p) in hidden], weight_decay=arm["hidden_weight_decay"]),
                             dict(params=[p for p in model.parameters() if id(p) not in hidden], weight_decay=decay)], **options)


def validation_split(data, spec):
    """Class-stratified training-partition examples, split within each class into stopping and scoring halves."""
    generator, train, half = np.random.default_rng(private_seed("screen-validation", spec["seed"])), data.splits["train"], spec["per_class"] // 2
    halves = {name: [] for name in HALVES}
    for label in range(data.classes):
        chosen = generator.choice(train[data.labels[train] == label], spec["per_class"], replace=False)
        halves["stopping"].extend(chosen[:half].tolist())
        halves["scoring"].extend(chosen[half:].tolist())
    return {name: np.sort(np.asarray(ids, dtype=np.int64)) for name, ids in halves.items()}


def target_subset(data, per_class, target_seed, excluded=None):
    """The cell's stratified training subset; with ``excluded``, the same draw from the remaining training examples."""
    seed = private_seed("screen-subset", target_seed, per_class)
    if excluded is None:
        return data.fixed_probe("train", per_class=per_class, seed=seed)
    generator, train = np.random.default_rng(seed), data.splits["train"]
    pool = train[~np.isin(train, excluded)]
    ids = []
    for label in range(data.classes):
        candidates = pool[data.labels[pool] == label]
        if len(candidates) < per_class:
            raise ValueError("Requested subset exceeds the training examples outside the validation split")
        ids.extend(generator.choice(candidates, per_class, replace=False).tolist())
    return np.asarray(ids, dtype=np.int64)


def cosine(a, b):
    return (torch.dot(a.flatten(), b.flatten()) / (a.norm() * b.norm() + 1e-300)).item()


@contextmanager
def differentiable_weights(model):
    """Temporarily make every weight differentiable (for Jacobians/diagnostics); restores trainability exactly."""
    flags = [p.requires_grad for p in model.parameters()]
    try:
        for layer in model.layers:
            layer.weight.requires_grad_(True)
        yield
    finally:
        for parameter, flag in zip(model.parameters(), flags):
            parameter.requires_grad_(flag)


@torch.no_grad()
def evaluate(model, inputs, labels, device, batch=250):
    mode = model.training
    model.eval()
    scores = np.concatenate([model(inputs[s:s + batch].to(device, model.config.parameter_dtype)).double().cpu().numpy()
                             for s in range(0, len(inputs), batch)])
    model.train(mode)
    if not np.isfinite(scores).all():
        raise FloatingPointError("non-finite development scores")
    metrics = classification_metrics(scores, labels.numpy())
    metrics.pop("per_class_auc")
    return metrics, scores


@torch.no_grad()
def activity(model, inputs, device, examples):
    zeros, totals, dead, energy = [0] * 4, [0] * 4, [0] * 4, 0.
    mode = model.training
    model.eval()  # an evaluation diagnostic: never under training-time dropout
    try:
        for s in range(0, examples, 250):
            _, caches = model.forward_with_cache(inputs[s:min(s + 250, examples)].to(device, model.config.parameter_dtype))
            for i in range(4):
                off = caches[i].preactivation <= 0  # equals activity == 0 for ReLU; also defined for leaky ReLU
                zeros[i] += off.sum().item()
                totals[i] += off.numel()
                dead[i] += off.flatten(1).all(1).sum().item()
            energy += caches[4].activity.double().square().sum().item()
    finally:
        model.train(mode)
    return dict(examples=examples, zero_fraction={n: zeros[i] / totals[i] for i, n in enumerate(HIDDEN)},
                all_zero_examples={n: dead[i] for i, n in enumerate(HIDDEN)}, mean_squared_output=energy / (examples * 10))


@torch.no_grad()
def health(model, anchors, inputs, device, examples):
    """Unit activity on evaluation examples and each block's weight change from the anchor."""
    zeros, totals, ever = [0] * 4, [0] * 4, [None] * 4
    mode = model.training
    model.eval()  # an evaluation diagnostic: never under training-time dropout
    try:
        for s in range(0, examples, 250):
            _, caches = model.forward_with_cache(inputs[s:min(s + 250, examples)].to(device, model.config.parameter_dtype))
            for i in range(4):
                on = caches[i].preactivation > 0  # equals activity > 0 for ReLU; also defined for leaky ReLU
                zeros[i] += (~on).sum().item()
                totals[i] += on.numel()
                active = on.any(0).flatten(1).any(1) if on.dim() == 4 else on.any(0)
                ever[i] = active if ever[i] is None else ever[i] | active
    finally:
        model.train(mode)
    weights = {}
    for name, layer, anchor in zip(LAYER_NAMES, model.layers, anchors):
        w = layer.weight.detach()
        weights[name] = dict(norm_ratio=(w.norm() / anchor.norm()).item(), relative_displacement=((w - anchor).norm() / anchor.norm()).item(),
                             rows_below_tenth_of_anchor=(w.flatten(1).norm(dim=1) < .1 * anchor.flatten(1).norm(dim=1)).double().mean().item())
    return dict(examples=examples, zero_fraction={n: zeros[i] / totals[i] for i, n in enumerate(HIDDEN)},
                never_active_units={n: 1 - ever[i].double().mean().item() for i, n in enumerate(HIDDEN)}, weights=weights)


def exact_surrogate_gradients(model, histories, inputs, targets, decay):
    weights = [layer.weight for layer in model.layers[:4]]
    logits, caches = model.forward_with_cache(inputs)
    error = logits - targets
    gradients = []
    for k in range(4):
        correlation = decay * histories.layers[k].correlation.flatten(1) + (1 - decay) * error.T @ caches[k].activity.flatten(1) / len(inputs)
        gradients.append(torch.autograd.grad(own_surrogate(correlation, decay), weights[k], retain_graph=k < 3)[0].detach())
    return gradients


def trajectory_cosines(model, feedbacks, inputs, labels, device, protocol, target_seed):
    """Cosine of the current broadcast gradient with the task gradient on fixed training batches."""
    size = protocol["alignment_batch_size"]
    order = torch.randperm(len(inputs), generator=torch.Generator().manual_seed(private_seed("screen-trajectory", target_seed)))
    task_total = rule_total = None
    with differentiable_weights(model):
        weights = [layer.weight for layer in model.layers[:4]]
        for b in range(protocol["alignment_batches"]):
            idx = order[b * size:(b + 1) * size]
            x, y = inputs[idx].to(device, torch.float64), F.one_hot(labels[idx].to(device), 10).double()
            logits, caches = model.forward_with_cache(x)
            task = torch.autograd.grad(F.mse_loss(logits, y), weights)
            rule = broadcast_gradients(model, caches, (logits - y).detach(), feedbacks)
            if task_total is None:
                task_total, rule_total = [g.detach().double().clone() for g in task], [g.double().clone() for g in rule]
            else:
                for total, g in zip(task_total, task):
                    total += g.detach().double()
                for total, g in zip(rule_total, rule):
                    total += g.double()
    return {layer: cosine(rule_total[k], task_total[k]) for k, layer in enumerate(HIDDEN)}


def alignment(model, data, ids, inputs, labels, device, protocol, target_seed):
    """Cosines between the task gradient and each broadcast rule's local gradient at the anchor."""
    weights, shapes, n = [layer.weight for layer in model.layers[:4]], model.history_shapes[:4], len(ids)
    with torch.no_grad():
        widths = [int(np.prod(s[1:])) for s in shapes]
        hat = [torch.zeros(10, w, device=device, dtype=torch.float64) for w in widths]
        lab = [torch.zeros(10, w, device=device, dtype=torch.float64) for w in widths]
        act = [torch.zeros(w, device=device, dtype=torch.float64) for w in widths]
        mean_hat = torch.zeros(10, device=device, dtype=torch.float64)
        mean_lab = torch.zeros(10, device=device, dtype=torch.float64)
        for s in range(0, n, 64):
            logits, caches = model.forward_with_cache(inputs[s:s + 64].to(device, torch.float64))
            y = F.one_hot(labels[s:s + 64].to(device), 10).double()
            for i in range(4):
                h = caches[i].activity.flatten(1)
                hat[i] += logits.T @ h
                lab[i] += y.T @ h
                act[i] += h.sum(0)
            mean_hat += logits.sum(0)
            mean_lab += y.sum(0)
        mean_hat, mean_lab, act = mean_hat / n, mean_lab / n, [a / n for a in act]
        cov_hat = [(hat[i] / n - torch.outer(mean_hat, act[i])).reshape(shapes[i]) for i in range(4)]
        cov_lab = [(lab[i] / n - torch.outer(mean_lab, act[i])).reshape(shapes[i]) for i in range(4)]
        native = initialize_histories(model, generator=torch.Generator(device=device).manual_seed(private_seed("screen-ebd-history", target_seed)))
        sets = dict(ocf=cov_hat, ebd_centered=[a - b for a, b in zip(cov_hat, cov_lab)], ebd_label_term=[-b for b in cov_lab],
                    ebd_uncentered=[((hat[i] - lab[i]) / n).reshape(shapes[i]) for i in range(4)],
                    ebd_native_random=[h.correlation for h in native.layers[:4]],
                    dfa=list(random_feedback(model, seed=private_seed("screen-dfa", target_seed))))
    with differentiable_weights(model):
        sets["mean_jacobian"] = list(jacobian_feedback(model, data, ids, precondition=False)[0])
        sets["preconditioned_jacobian"] = list(jacobian_feedback(model, data, ids, precondition=True)[0])
    order = torch.randperm(n, generator=torch.Generator().manual_seed(private_seed("screen-alignment", target_seed)))
    size, decay, totals = protocol["alignment_batch_size"], .99999, None
    for b in range(protocol["alignment_batches"]):
        idx = order[b * size:(b + 1) * size]
        x, y = inputs[idx].to(device, torch.float64), F.one_hot(labels[idx].to(device), 10).double()
        logits, caches = model.forward_with_cache(x)
        error = logits - y
        rows = dict(task=torch.autograd.grad(F.mse_loss(logits, y), weights, retain_graph=True))
        exact = []
        for k in range(4):
            r = decay * sets["ebd_uncentered"][k].flatten(1) + (1 - decay) * error.T @ caches[k].activity.flatten(1) / len(idx)
            exact.append(torch.autograd.grad(own_surrogate(r, decay), weights[k], retain_graph=True)[0])
        rows["ebd_exact_uncentered"] = exact
        for name, feedbacks in sets.items():
            rows[name] = broadcast_gradients(model, caches, error.detach(), feedbacks)
        if totals is None:
            totals = {name: [g.detach().double().clone() for g in grads] for name, grads in rows.items()}
        else:
            for name, grads in rows.items():
                for total, g in zip(totals[name], grads):
                    total += g.detach().double()
    identity = {layer: ((totals["ebd_centered"][k] - totals["ocf"][k] - totals["ebd_label_term"][k]).norm()
                        / (totals["ebd_centered"][k].norm() + 1e-300)).item() for k, layer in enumerate(HIDDEN)}
    similarity = {pair: {layer: cosine(sets[pair.split("_vs_")[0]][k], sets[pair.split("_vs_")[1]][k]) for k, layer in enumerate(HIDDEN)}
                  for pair in ("ocf_vs_preconditioned_jacobian", "ocf_vs_mean_jacobian")}
    return dict(cosine_with_task_gradient={name: {layer: cosine(totals[name][k], totals["task"][k]) for k, layer in enumerate(HIDDEN)}
                                           for name in totals if name != "task"},
                summed_gradient_norms={name: {layer: totals[name][k].norm().item() for k, layer in enumerate(HIDDEN)} for name in totals},
                feedback_similarity=similarity, decomposition_relative_error=identity, batches=protocol["alignment_batches"],
                batch_size=size, statistics_examples=n,
                note="Statistics from the training subset at the post-warmup anchor; EBD matrices omit the per-batch EMA term.")


def anchor_penalty_gradients(model, spec, anchors):
    """Add the gradient of (strength/2) * sum_l ||W_l - W_l^0||^2 / ||W_l^0||^2 to each named layer, and return its value."""
    total = None
    for name in spec["layers"]:
        weight, anchor = getattr(model, name).weight, anchors[name]
        if not weight.requires_grad:
            continue
        difference, scale = weight.detach() - anchor, spec["strength"] / (anchor.square().sum() + 1e-12)
        weight.grad = scale * difference if weight.grad is None else weight.grad + scale * difference
        value = .5 * scale * difference.square().sum()
        total = value if total is None else total + value
    return total


def minibatch_bp_gradients(model, x, y, names):
    """BP minibatch gradients of the mean squared error for the named blocks, without touching ``.grad``."""
    with differentiable_weights(model):
        return dict(zip(names, torch.autograd.grad(F.mse_loss(model(x), y), [getattr(model, name).weight for name in names])))


def run_arm(arm, protocol, anchor_state, data, ids, inputs, labels, evaluation, device, target_seed, cell_dir):
    rule, lr = arm["rule"], arm["learning_rate"]
    epochs = arm.get("epochs", protocol["epochs"])
    config = target_config(protocol, rule, lr)
    if arm.get("dropout", 0.):
        config = replace(config, cnn=replace(config.cnn, dropout=float(arm["dropout"])))
    model = EBDCNN(config, device=device)
    model.load_state_dict(anchor_state)
    hidden = model.layers[:4]
    frozen = set(HIDDEN) if rule == "head" else set(arm.get("frozen_layers", []))
    bp_layers = [name for name in HIDDEN if name in set(arm.get("bp_layers", []))]
    for name, layer in zip(HIDDEN, hidden):
        if name in frozen:
            layer.weight.requires_grad_(False)
    trainable = [name for name in HIDDEN if name not in frozen]
    optimizer = make_optimizer(model, arm, config)
    schedule, base_rates = arm.get("lr_schedule", "constant"), [group["lr"] for group in optimizer.param_groups]
    record = dict(arm=arm, cell=cell_dir.name, status="completed", failure=None, epochs=epochs)
    checkpoints = (AnalysisCheckpoints(cell_dir / "checkpoints" / arm["name"], model,
                   family="ebd_cnn", config=config.to_dict(),
                   context=dict(cell=cell_dir.name, arm=arm, target_seed=target_seed,
                                selection="stopping_accuracy" if evaluation["halves"] is not None else "development_accuracy",
                                assessment_used=False)) if protocol.get("save_checkpoints", False) else None)
    statistics = feedback = histories = learned = local = local_optimizer = None
    calibration_start = time.perf_counter()
    if rule == "local":
        warmup = protocol["head_warmup"]
        local, record["calibration"] = LocalClassifiers.fit(model, inputs, labels, epochs=warmup["epochs"], learning_rate=warmup["learning_rate"],
                                                            weight_decay=protocol["weight_decay"], batch_size=protocol["batch_size"],
                                                            seed=private_seed("screen-local-warmup", target_seed))
        local_optimizer = torch.optim.Adam(local.parameters(), lr=lr, betas=config.adam_betas, eps=config.adam_epsilon, foreach=False)
    elif rule == "ocf":
        statistics, record["calibration"] = OutputCovarianceFeedback.calibrate(model, data, ids, decay=protocol["ocf_decay"])
    elif rule == "dfa":
        feedback = random_feedback(model, seed=private_seed("screen-dfa", target_seed))
    elif rule == "dkp":
        learned = LearnedDirectFeedback(random_feedback(model, seed=private_seed("screen-dfa", target_seed)), decay=protocol["dkp_decay"])
    elif rule == "jacfb":
        with differentiable_weights(model):
            feedback, record["calibration"] = jacobian_feedback(model, data, ids, precondition=arm.get("precondition", False))
    elif rule == "ebd_native":
        histories = initialize_histories(model, generator=torch.Generator(device=device).manual_seed(private_seed("screen-ebd-history", target_seed)))
    elif rule == "restore":
        correlations, calibration = calibrate_correlations(model, data, ids)
        histories = initialize_histories(model, calibrated_correlations=correlations)
        record["calibration"] = {k: v for k, v in calibration.items() if k not in ("sample_ids", "input_batch_sha256")}
    feedback_seconds = dict(calibration=time.perf_counter() - calibration_start, refreshes=0, refresh_total=0.)

    def current_feedback():
        return statistics.feedbacks() if statistics is not None else learned.feedbacks() if learned is not None else feedback

    anchors = [layer.weight.detach().clone() for layer in model.layers]
    hidden_anchors = dict(zip(HIDDEN, anchors[:4]))
    ball, projections, trajectory = arm.get("displacement_ball"), 0, {}
    trajectory_epochs = set(protocol.get("trajectory_alignment_epochs", [])) if rule in BROADCAST_RULES else set()
    eval_x, eval_y, partition = evaluation["x"], evaluation["y"], evaluation["partition"]
    health_log = {} if protocol.get("health_diagnostics", False) else None
    metrics, scores = evaluate(model, eval_x, eval_y, device)
    curve = {"0": evaluation_entry(metrics, scores, evaluation["labels"], evaluation["halves"])}
    if health_log is not None:
        health_log["0"] = health(model, anchors, eval_x, device, protocol["activity_examples"])
    if 0 in trajectory_epochs:
        trajectory["0"] = trajectory_cosines(model, current_feedback(), inputs, labels, device, protocol, target_seed)
    training_curve = {} if protocol.get("training_evaluation", False) else None
    if training_curve is not None:
        training_curve["0"] = compact(evaluate(model, inputs, labels, device)[0])
    every, diagnostics = protocol.get("step_diagnostics_every"), {}
    diagnosed = [name for name in HIDDEN if name not in frozen]
    penalty, penalties = arm.get("anchor_penalty"), {}
    batch, coefficient, steps = protocol["batch_size"], protocol["hidden_coefficient"], len(ids) // protocol["batch_size"]
    if device.type == "cuda":
        synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    train_seconds, epoch = 0., 0
    try:
        for epoch in range(1, epochs + 1):
            refresh = arm.get("refresh_epochs", 0)
            if rule == "jacfb" and refresh and epoch > 1 and (epoch - 1) % refresh == 0:
                synchronize(device)
                refresh_start = time.perf_counter()
                with differentiable_weights(model):
                    feedback, _ = jacobian_feedback(model, data, ids, precondition=arm.get("precondition", False))
                synchronize(device)
                feedback_seconds["refreshes"] += 1
                feedback_seconds["refresh_total"] += time.perf_counter() - refresh_start
            order = torch.randperm(len(ids), generator=torch.Generator().manual_seed(private_seed("screen-order", target_seed, epoch)))
            synchronize(device)
            start = time.perf_counter()
            loss_sum, penalty_sum, checks = torch.zeros((), dtype=torch.float64, device=device), torch.zeros((), dtype=torch.float64, device=device), []
            for b in range(steps):
                if schedule != "constant":
                    factor = lr_factor(schedule, (epoch - 1) * steps + b, epochs * steps)
                    for group, base in zip(optimizer.param_groups, base_rates):
                        group["lr"] = base * factor
                    if local_optimizer is not None:
                        local_optimizer.param_groups[0]["lr"] = lr * factor
                idx = order[b * batch:(b + 1) * batch]
                if config.cnn.dropout:  # one mask per step, shared by the diagnostic and the training pass
                    model.set_dropout_seed(private_seed("screen-dropout", target_seed, epoch, b))
                x = inputs[idx].to(device, config.parameter_dtype)
                y = F.one_hot(labels[idx].to(device), 10).to(config.parameter_dtype)
                check = every is not None and rule != "head" and b % every == 0
                if check:
                    reference = minibatch_bp_gradients(model, x, y, diagnosed)
                    before = {name: getattr(model, name).weight.detach().clone() for name in diagnosed}
                if rule in ("head", "bp"):
                    optimizer.zero_grad(set_to_none=True)
                    loss = F.mse_loss(model(x), y)
                    loss.backward()
                    loss_sum += loss.detach().double()
                    if penalty is not None:
                        penalty_sum += anchor_penalty_gradients(model, penalty, hidden_anchors)
                    if check:
                        applied = {name: getattr(model, name).weight.grad.detach().clone() for name in diagnosed}
                    optimizer.step()
                elif rule in BROADCAST_RULES:
                    backpropagated = {}
                    if bp_layers:
                        logits, caches = model.forward_with_cache(x)
                        values = torch.autograd.grad(F.mse_loss(logits, y), [getattr(model, name).weight for name in bp_layers])
                        backpropagated = dict(zip(bp_layers, values))
                        logits = logits.detach()
                        caches = tuple(type(c)(c.incoming.detach(), c.preactivation.detach(), c.activity.detach()) for c in caches)
                    with torch.no_grad():
                        if not bp_layers:
                            logits, caches = model.forward_with_cache(x)
                        error = logits.double() - y.double()
                        if statistics is not None:
                            statistics.update(logits, caches)
                        gradients = broadcast_gradients(model, caches, error, current_feedback())
                        head = readout_gradient(caches, error).to(model.fc4.weight.dtype)
                    optimizer.zero_grad(set_to_none=True)
                    for name, layer, gradient in zip(HIDDEN, hidden, gradients):
                        if name not in frozen:
                            layer.weight.grad = backpropagated[name] if name in backpropagated else coefficient * gradient
                    model.fc4.weight.grad = head
                    if penalty is not None:
                        penalty_sum += anchor_penalty_gradients(model, penalty, hidden_anchors)
                    if every is not None:
                        loss_sum += error.square().mean()
                        if check:
                            applied = {name: getattr(model, name).weight.grad.detach().clone() for name in diagnosed}
                    optimizer.step()
                    if learned is not None:
                        learned.update(error, caches)
                elif rule == "local":
                    with torch.no_grad():
                        logits, caches = model.forward_with_cache(x)
                        error = logits.double() - y.double()
                        head = readout_gradient(caches, error).to(model.fc4.weight.dtype)
                    optimizer.zero_grad(set_to_none=True)
                    local_optimizer.zero_grad(set_to_none=True)
                    gradients, _ = local.gradients(model, caches, y, [name not in frozen for name in HIDDEN])
                    for name, layer, gradient in zip(HIDDEN, hidden, gradients):
                        if name not in frozen:
                            layer.weight.grad = gradient
                    model.fc4.weight.grad = head
                    if penalty is not None:
                        penalty_sum += anchor_penalty_gradients(model, penalty, hidden_anchors)
                    if every is not None:
                        loss_sum += error.square().mean()
                        if check:
                            applied = {name: getattr(model, name).weight.grad.detach().clone() for name in diagnosed}
                    optimizer.step()
                    local_optimizer.step()
                elif rule == "ebd_native":
                    histories = commit_local_update(model, optimizer, histories, propose_local_update(model, histories, x, y))
                else:
                    exact = exact_surrogate_gradients(model, histories, x, y, config.schedule.correlation_decay)
                    proposal = propose_local_update(model, histories, x, y)
                    restored = tuple((config.decorrelation_coefficients[k] * exact[k] + config.covariance_coefficients[k] * proposal.components[k].covariance
                                      + config.sparsity_coefficients[k] * proposal.components[k].sparsity).to(model.layers[k].weight.dtype)
                                     for k in range(4)) + proposal.gradients[4:]
                    histories = commit_local_update(model, optimizer, histories, replace(proposal, gradients=restored))
                if ball is not None:
                    projections += len(project_displacement(model, hidden_anchors, ball, trainable))
                if "norm_cap" in arm:
                    counts = record.setdefault("norm_cap_projections", dict.fromkeys(arm["norm_cap"], 0))
                    for name in project_norm(model, hidden_anchors, arm["norm_cap"]):
                        counts[name] += 1
                if check:
                    row = {}
                    for name in diagnosed:
                        step = getattr(model, name).weight.detach() - before[name]
                        row[name] = (cosine(applied[name], reference[name]), cosine(step, -reference[name]),
                                     (step.norm() / hidden_anchors[name].norm()).item())
                    checks.append(row)
            synchronize(device)
            train_seconds += time.perf_counter() - start
            if penalty is not None:
                penalties[str(epoch)] = (penalty_sum / steps).item()
            if every is not None:
                diagnostics[str(epoch)] = dict(training_batch_mse=(loss_sum / steps).item(), checks=len(checks), **(
                    {key: {name: float(np.mean([row[name][i] for row in checks])) for name in diagnosed}
                     for i, key in enumerate(("rule_bp_cosine", "step_descent_cosine", "step_relative_norm"))} if checks else {}))
            if any(not torch.isfinite(p).all() for p in model.parameters()):
                raise FloatingPointError("non-finite parameters")
            if epoch in protocol["evaluation_epochs"]:
                metrics, scores = evaluate(model, eval_x, eval_y, device)
                curve[str(epoch)] = evaluation_entry(metrics, scores, evaluation["labels"], evaluation["halves"])
                if checkpoints is not None:
                    entry = curve[str(epoch)]
                    stopping = entry["halves"]["stopping"]["accuracy"] if "halves" in entry else entry["accuracy"]
                    checkpoints.consider(model, epoch=epoch, step=epoch * steps, stopping_accuracy=stopping)
                if health_log is not None:
                    health_log[str(epoch)] = health(model, anchors, eval_x, device, protocol["activity_examples"])
                if training_curve is not None:
                    training_curve[str(epoch)] = compact(evaluate(model, inputs, labels, device)[0])
            if epoch in trajectory_epochs:
                trajectory[str(epoch)] = trajectory_cosines(model, current_feedback(), inputs, labels, device, protocol, target_seed)
    except FloatingPointError as exc:
        record.update(status="failed_nonfinite", failure=f"epoch {epoch}: {exc}")
    record.update(curve=curve, train_seconds=train_seconds, steps_per_epoch=steps,
                  epochs_completed=epochs if record["status"] == "completed" else epoch - 1,
                  displacement_projections=projections if ball is not None else None, trajectory_alignment=trajectory,
                  peak_allocated_mib=torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else None)
    if record["status"] == "completed":
        if checkpoints is not None:
            record["checkpoints"] = checkpoints.finish(model, epoch=epochs, step=epochs * steps)
        record[f"final_{partition}"] = metrics
        record["relative_displacement"] = {name: ((layer.weight.detach() - anchor).norm() / anchor.norm()).item()
                                           for name, layer, anchor in zip(LAYER_NAMES, model.layers, anchors)}
        record[f"{partition}_activity"] = activity(model, eval_x, device, protocol["activity_examples"])
        np.savez_compressed(cell_dir / f"{arm['name']}_scores.npz", scores=scores)
    if health_log is not None:
        record["health"] = health_log
    if training_curve is not None:
        record["training_curve"] = training_curve
    if every is not None:
        record["step_diagnostics"] = diagnostics
    if penalty is not None:
        record["anchor_penalty_value"] = penalties
    if rule in ("ocf", "jacfb"):
        record["feedback_seconds"] = feedback_seconds
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    args = parser.parse_args()
    protocol = json.loads(args.protocol.read_text(encoding="utf-8"))
    validate(protocol)
    device = configure_device(args.device, convolution_backend="native")
    torch.set_num_threads(protocol["threads"])
    code = {p.relative_to(ROOT).as_posix(): file_hash(p) for p in code_files()}
    output, manifest_path = args.output, args.output / "manifest.json"
    validation = protocol.get("validation")
    if output.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest["protocol_sha256"] != json_hash(protocol) or manifest["code_sha256"] != code:
            raise ValueError("Resume requires the identical protocol and code; use a fresh output directory")
        manifest["resumed_utc"] = manifest.get("resumed_utc", []) + [datetime.now(timezone.utc).isoformat()]
        manifest["status"] = "running"
    else:
        output.mkdir(parents=True)
        write_json(output / "protocol.json", protocol)
        for path in code_files():
            destination = output / "source" / path.relative_to(ROOT)
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, destination)
        manifest = dict(schema=1, status="running", created_utc=datetime.now(timezone.utc).isoformat(), protocol_sha256=json_hash(protocol),
                        code_sha256=code, torch=torch.__version__, cuda=torch.version.cuda, device=str(device),
                        device_name=torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU", convolution_backend="native",
                        evaluation=("class-stratified stopping and scoring halves of a CIFAR-10 training-partition validation split"
                                    if validation else "complete CIFAR-10 development partition"),
                        **({"evaluation_partition": "validation", "development_evaluated": False} if validation else {}),
                        assessment_evaluated=False, official_test_evaluated=False, cells={})
    write_json(manifest_path, manifest)
    data = target_training_data(args.data_root, protocol["target_dataset"])
    manifest["target_data_identity"] = data.identity
    excluded = None
    if validation:
        split = validation_split(data, validation)
        stored = dict(seed=validation["seed"], per_class=validation["per_class"], **{name: split[name].tolist() for name in HALVES})
        validation_path = output / "validation.json"
        if validation_path.exists():
            if json.loads(validation_path.read_text(encoding="utf-8")) != stored:
                raise AssertionError("Validation split did not reproduce; refusing to mix branches")
        else:
            write_json(validation_path, stored)
        excluded = np.concatenate([split[name] for name in HALVES])
        eval_x, eval_y = data.batch(excluded, partition="train", device="cpu", dtype=torch.float32)
        cut = len(split["stopping"])
        evaluation = dict(x=eval_x, y=eval_y, labels=eval_y.numpy(), halves=dict(stopping=slice(0, cut), scoring=slice(cut, None)),
                          partition="validation")
    else:
        dev_x, dev_y = data.batch(data.splits["development"], partition="development", device="cpu", dtype=torch.float32)
        evaluation = dict(x=dev_x, y=dev_y, labels=dev_y.numpy(), halves=None, partition="development")
    source = None
    try:
        for spec in protocol["backbones"]:
            run = ROOT / spec["run"]
            run_manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
            if run_manifest["status"] != "completed" or run_manifest["method"] != spec["method"]:
                raise ValueError(f"Backbone run {spec['run']} is incomplete or used another method")
            checkpoint = run / "checkpoints" / f"step_{spec['step']:06d}.pt"
            state = load_checkpoint(checkpoint)
            if state["step"] != spec["step"]:
                raise ValueError("Backbone checkpoint step differs from the protocol")
            backbone = backbone_from_snapshot(state, negative_slope=protocol.get("negative_slope", 0.))
            record_path = output / "backbones" / f"{spec['name']}.json"
            if not record_path.exists():
                if source is None:
                    source_data = ProtectedCIFAR.official_train(args.data_root, "cifar100")
                    source = (source_data, *source_data.batch(source_data.splits["development"], partition="development",
                                                              device="cpu", dtype=torch.float32))
                if state["identity"]["data"] != source[0].identity:
                    raise ValueError("Backbone was not trained on the protected CIFAR-100 split")
                source_model = EBDCNN(EBDConfig.from_dict(state["config"]), device=device)
                source_model.load_state_dict(state["model"])
                source_metrics, _ = evaluate(source_model, source[1], source[2], device)
                record_path.parent.mkdir(exist_ok=True)
                write_json(record_path, dict(spec=spec, checkpoint=checkpoint.relative_to(ROOT).as_posix(), checkpoint_sha256=file_hash(checkpoint),
                                             source_protocol_sha256=run_manifest["protocol_sha256"], step=state["step"],
                                             source_development=compact(source_metrics), backbone_sha256=tree_hash(backbone)))
                del source_model
            names = spec.get("arms", [arm["name"] for arm in protocol["arms"]])
            arms = [arm for arm in protocol["arms"] if arm["name"] in names]
            for per_class in protocol["subset_per_class"]:
                for target_seed in protocol["target_seeds"]:
                    cell = f"{spec['name']}_pc{per_class}_t{target_seed}"
                    cell_dir = output / "cells" / cell
                    pending = [arm for arm in arms if not (cell_dir / f"{arm['name']}.json").exists()]
                    alignment_needed = spec.get("alignment", True) and not (cell_dir / "alignment.json").exists()
                    if not pending and not alignment_needed:
                        continue
                    cell_dir.mkdir(parents=True, exist_ok=True)
                    ids = target_subset(data, per_class, target_seed, excluded)
                    inputs, labels = data.batch(ids, partition="train", device="cpu", dtype=torch.float32)
                    anchor = build_target(target_config(protocol, "head", protocol["head_warmup"]["learning_rate"]), backbone,
                                          head_seed=private_seed("screen-head", target_seed), device=device)
                    warm = warm_head(anchor, inputs, labels, epochs=protocol["head_warmup"]["epochs"],
                                     learning_rate=protocol["head_warmup"]["learning_rate"], weight_decay=protocol["weight_decay"],
                                     batch_size=protocol["batch_size"], seed=private_seed("screen-warmup", target_seed))
                    anchor_state = {k: v.detach().clone() for k, v in anchor.state_dict().items()}
                    anchor_sha = tree_hash(anchor_state)
                    anchor_path = cell_dir / "anchor.json"
                    if anchor_path.exists():
                        if json.loads(anchor_path.read_text(encoding="utf-8"))["anchor_sha256"] != anchor_sha:
                            raise AssertionError(f"Anchor for {cell} did not reproduce; refusing to mix branches")
                    else:
                        metrics, scores = evaluate(anchor, evaluation["x"], evaluation["y"], device)
                        anchor_record = dict(cell=cell, backbone=spec["name"], per_class=per_class, target_seed=target_seed,
                                             subset_ids=ids.tolist(), backbone_sha256=backbone_hash(anchor), anchor_sha256=anchor_sha,
                                             head_warmup=warm)
                        anchor_record[evaluation["partition"]] = metrics
                        if evaluation["halves"] is not None:
                            anchor_record["validation_halves"] = evaluation_entry(metrics, scores, evaluation["labels"], evaluation["halves"])["halves"]
                        anchor_record[f"{evaluation['partition']}_activity"] = activity(anchor, evaluation["x"], device, protocol["activity_examples"])
                        write_json(anchor_path, anchor_record)
                    if alignment_needed:
                        write_json(cell_dir / "alignment.json", alignment(anchor, data, ids, inputs, labels, device, protocol, target_seed))
                    del anchor
                    for arm in pending:
                        record = run_arm(arm, protocol, anchor_state, data, ids, inputs, labels, evaluation, device, target_seed, cell_dir)
                        write_json(cell_dir / f"{arm['name']}.json", record)
                        final = record["curve"].get(str(record["epochs"]), {}).get("accuracy")
                        print(json.dumps(dict(cell=cell, arm=arm["name"], status=record["status"], final_accuracy=final,
                                              train_seconds=round(record["train_seconds"], 1))), flush=True)
                        if device.type == "cuda":
                            torch.cuda.empty_cache()
                    manifest["cells"][cell] = sorted(p.stem for p in cell_dir.glob("*.json") if p.stem not in ("anchor", "alignment"))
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
