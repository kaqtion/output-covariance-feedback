"""Design check, 17 September 2026: does a useful shared feedback matrix exist, and does OCF estimate it?

Separates three explanations for failed broadcast adaptation: no single feedback matrix carries enough of the
example-dependent credit (feedback limitation), a good shared matrix exists but output covariance does not estimate it
(estimator limitation), or both align and the failure lies in training dynamics.

Per backbone, at the same CIFAR-10 anchor as the gate-sharing check (target seed 49, 500 images per class, usual head
warmup) and the same split into an estimation set (4,000) and a held-out evaluation set (1,000), for conv2, conv3 and
fc3, with hidden credit g(x) = J(x)^T e(x) (J = d y_hat / d h, e = y_hat - y) and activation derivative d(x):
- mean Jacobian E[J];
- task-weighted shared oracle F_plain = argmin E||g - F^T e||^2 = E[e e^T]^-1 E[e g^T];
- derivative-weighted shared oracle F_deriv: per unit j, argmin E[d_j^2 (g_j - f_j^T e)^2], the credit that reaches
  the weights;
- the same two oracles conditioned on the predicted class, each class's fit shrunk toward the global oracle by 50
  pseudo-examples with the global per-example moments (a small-sample smoke run showed unshrunk per-unit class fits
  overfitting badly; fixed before the real run); units with global derivative weight below 10 use the plain oracle;
- OCF's centered covariance Cov(y_hat, h), plain and diagonally whitened (ridge 1e-3 of the mean variance).
All oracles use BP's Jacobians and are diagnostics, not local rules. Held-out metrics: cosine between the summed weight
update and the BP gradient (shared matrices through the library's broadcast_gradients, conditional ones per example),
derivative-weighted credit explained with a scale fitted on the estimation set, and exact-Jacobian sanity (cosine 1).
Sanity on the estimation set: F_deriv's derivative-weighted credit error is no larger than any other matrix's at its
best scale, and F_plain's plain error likewise.

Readings fixed before running, at conv2 and conv3 separately, using the derivative-weighted oracles and plain OCF:
- a useful shared matrix exists if F_deriv's held-out update cosine is at least 0.7;
- estimator limitation if, in addition, OCF's cosine is more than 0.3 below F_deriv's;
- example dependence if F_deriv is below 0.4 and the class-conditional F_deriv reaches at least 0.7;
- if both F_deriv and OCF align well on a backbone where OCF training failed, the failure lies in training dynamics.
Only the CIFAR-10 training partition is loaded.
"""

import argparse
from dataclasses import replace
import importlib.util
import json
import math
from pathlib import Path
import shutil
import time

import numpy as np
import torch
from torch.nn import functional as F

from ebd_credit.config import EBDConfig
from ebd_credit.data import ProtectedCIFAR, private_seed
from ebd_credit.feedback import broadcast_gradients
from ebd_credit.runtime import configure_device
from ebd_credit.state import load_checkpoint
from ebd_credit.transfer import backbone_from_snapshot, build_target, warm_head

ROOT = Path(__file__).resolve().parents[1]


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


runner = module("runner", "scripts/run_transfer_screen.py")
gates = module("gates", "scripts/check_gate_sharing.py")
BLOCKS, JACOBIAN_BLOCKS, BATCH, SEED = gates.BLOCKS, gates.JACOBIAN_BLOCKS, gates.BATCH, gates.SEED
BACKBONES = {"bp_s1": "runs/bp_backbone_cifar100_s1", "bp_s2": "runs/bp_backbone_cifar100_s2", "bp_s3": "runs/bp_backbone_cifar100_s3",
             "ebd_s1": "runs/ebd_backbone_cifar100_s1", "ebd_s2": "runs/ebd_backbone_cifar100_s2", "ebd_s3": "runs/ebd_backbone_cifar100_s3",
             "leaky03_s1": "runs/bp_leaky03_backbone_cifar100_s1"}
SHARED = ("mean_jacobian", "oracle_plain", "oracle_deriv", "ocf", "ocf_diag")
CONDITIONAL = ("oracle_plain_class", "oracle_deriv_class")
PSEUDO, MIN_WEIGHT, USEFUL, GAP, WEAK = 50., 10., .7, .3, .4


def solve(a, b, ridge=1e-8):
    """Batched ridge solve of a x = b with a [..., k, k], b [..., k, m]; ridge relative to the mean diagonal."""
    scale = a.diagonal(dim1=-2, dim2=-1).mean(-1)[..., None, None]
    eye = torch.eye(a.shape[-1], dtype=a.dtype, device=a.device)
    return torch.linalg.solve(a + ridge * scale * eye, b)


def unit_oracle(a_units, b_units, weight, fallback):
    """Per-unit derivative-weighted solves [10, D]; units with too little derivative weight take the fallback column."""
    weak = weight < MIN_WEIGHT
    a, b = a_units.view(-1, 10, 10).clone(), b_units.clone()
    a[weak], b[weak] = torch.eye(10, dtype=a.dtype, device=a.device), 0.
    value = solve(a, b[:, :, None]).squeeze(-1).T
    value[:, weak] = fallback[:, weak]
    return value


def analyze(model, inputs, labels, device, n_estimation, n_evaluation):
    order = torch.randperm(len(inputs), generator=torch.Generator().manual_seed(private_seed("gate-sharing-split", SEED)))
    est, ev = order[:n_estimation], order[n_estimation:n_estimation + n_evaluation]
    shapes = {name: model.history_shapes[BLOCKS[name]] for name in JACOBIAN_BLOCKS}
    dims = {name: math.prod(shapes[name][1:]) for name in JACOBIAN_BLOCKS}
    z = lambda *shape: torch.zeros(*shape, dtype=torch.float64, device=device)
    s = {name: dict(jac=z(10, dims[name]), b_plain=z(10, dims[name]), c_plain=z(()), a_units=z(dims[name], 100), b_units=z(dims[name], 10),
                    c_units=z(dims[name]), weight=z(dims[name]), b_plain_class=z(10, 10, dims[name]), a_units_class=z(10, dims[name], 100),
                    b_units_class=z(10, dims[name], 10), weight_class=z(10, dims[name]), yh=z(10, dims[name]), h=z(dims[name]), h2=z(dims[name]))
         for name in JACOBIAN_BLOCKS}
    a_plain, a_class, y_sum, counts = z(10, 10), z(10, 10, 10), z(10), z(10)
    with runner.differentiable_weights(model):
        for start in range(0, len(est), BATCH):
            idx = est[start:start + BATCH]
            y = F.one_hot(labels[idx].to(device), 10).double()
            logits, caches, jac = gates.with_jacobians(model, inputs[idx].to(device, torch.float64))
            y_hat = logits.detach().double()
            e, predicted = y_hat - y, y_hat.argmax(1)
            outer = (e[:, :, None] * e[:, None, :]).flatten(1)
            a_plain += e.T @ e
            y_sum += y_hat.sum(0)
            classes = [int(c) for c in predicted.unique()]
            for c in classes:
                mask = predicted == c
                a_class[c] += e[mask].T @ e[mask]
                counts[c] += mask.sum()
            for name in JACOBIAN_BLOCKS:
                t, cache = s[name], caches[BLOCKS[name]]
                j = jac[name].flatten(2)
                g = torch.einsum("bqd,bq->bd", j, e)
                d2 = model.activation_derivative(cache.preactivation).double().flatten(1).square()
                h = cache.activity.detach().double().flatten(1)
                t["jac"] += j.sum(0)
                t["b_plain"] += e.T @ g
                t["c_plain"] += g.square().sum()
                t["a_units"] += d2.T @ outer
                t["b_units"] += (d2 * g).T @ e
                t["c_units"] += (d2 * g.square()).sum(0)
                t["weight"] += d2.sum(0)
                t["yh"] += y_hat.T @ h
                t["h"] += h.sum(0)
                t["h2"] += h.square().sum(0)
                for c in classes:
                    mask = predicted == c
                    t["b_plain_class"][c] += e[mask].T @ g[mask]
                    t["a_units_class"][c] += d2[mask].T @ outer[mask]
                    t["b_units_class"][c] += (d2[mask] * g[mask]).T @ e[mask]
                    t["weight_class"][c] += d2[mask].sum(0)
            del logits, caches, jac
    n = len(est)
    feedback, conditional, sanity = {}, {}, {}
    for name in JACOBIAN_BLOCKS:
        t, shape = s[name], shapes[name]
        plain = solve(a_plain, t["b_plain"])  # [10, D]
        deriv = unit_oracle(t["a_units"], t["b_units"], t["weight"], plain)  # [10, D]
        mean_h, mean_y = t["h"] / n, y_sum / n
        covariance = t["yh"] / n - torch.outer(mean_y, mean_h)
        variance = (t["h2"] / n - mean_h.square()).clamp_min(0)
        diag = covariance / (variance + 1e-3 * variance.mean())
        shared = dict(mean_jacobian=t["jac"] / n, oracle_plain=plain, oracle_deriv=deriv, ocf=covariance, ocf_diag=diag)
        # Estimation-set optimality: each objective at the matrix's best scale, from accumulated quadratic forms.
        a_units = t["a_units"].view(-1, 10, 10)
        rows = {}
        for key, matrix in shared.items():
            f = matrix.T  # [D, 10]
            linear_d, quad_d = (f * t["b_units"]).sum(), torch.einsum("dq,dqr,dr->", f, a_units, f)
            linear_p, quad_p = (matrix * t["b_plain"]).sum(), torch.einsum("qd,qr,rd->", matrix, a_plain, matrix)
            scale_d, scale_p = (linear_d / quad_d).item(), (linear_p / quad_p).item()
            rows[key] = dict(scale_deriv=scale_d, scale_plain=scale_p,
                             error_deriv=((t["c_units"].sum() - linear_d ** 2 / quad_d) / t["c_units"].sum()).item(),
                             error_plain=((t["c_plain"] - linear_p ** 2 / quad_p) / t["c_plain"]).item())
        if any(rows["oracle_deriv"]["error_deriv"] > r["error_deriv"] + 1e-6 for r in rows.values()) or \
                any(rows["oracle_plain"]["error_plain"] > r["error_plain"] + 1e-6 for r in rows.values()):
            raise AssertionError(f"{name}: an oracle is not optimal on the estimation set")
        sanity[name] = rows
        feedback[name] = {key: value.reshape(shape) for key, value in shared.items()}
        # Class fits shrunk toward the global oracle: PSEUDO pseudo-examples with the global per-example moments.
        plain_average = a_plain / n
        plain_class = torch.stack([solve(a_class[c] + PSEUDO * plain_average, t["b_plain_class"][c] + PSEUDO * plain_average @ plain)
                                   for c in range(10)])
        weak = t["weight"] < MIN_WEIGHT
        unit_average = a_units / t["weight"].clamp_min(1e-12)[:, None, None]
        unit_average[weak] = torch.eye(10, dtype=unit_average.dtype, device=device)
        prior = (unit_average @ deriv.T[:, :, None]).squeeze(-1)
        deriv_class = []
        for c in range(10):
            value = solve(t["a_units_class"][c].view(-1, 10, 10) + PSEUDO * unit_average, (t["b_units_class"][c] + PSEUDO * prior)[:, :, None]).squeeze(-1).T
            value[:, weak] = plain[:, weak]
            deriv_class.append(value)
        conditional[name] = dict(oracle_plain_class=plain_class, oracle_deriv_class=torch.stack(deriv_class))
    padding = z(*model.history_shapes[0])
    task, updates = {}, {}
    credit = {name: {key: [0., 0.] for key in (*SHARED, *CONDITIONAL)} for name in JACOBIAN_BLOCKS}
    with runner.differentiable_weights(model):
        weights = [model.layers[BLOCKS[name]].weight for name in JACOBIAN_BLOCKS]
        for start in range(0, len(ev), BATCH):
            idx = ev[start:start + BATCH]
            y = F.one_hot(labels[idx].to(device), 10).double()
            logits, caches, jac = gates.with_jacobians(model, inputs[idx].to(device, torch.float64))
            for name, gradient in zip(JACOBIAN_BLOCKS, torch.autograd.grad(F.mse_loss(logits, y), weights)):
                task[name] = gradient.detach().double() + task.get(name, 0)
            y_hat = logits.detach().double()
            e, predicted = y_hat - y, y_hat.argmax(1)
            for key in SHARED:
                gradients = broadcast_gradients(model, caches, e, (padding, *(feedback[name][key] for name in JACOBIAN_BLOCKS)))
                for name in JACOBIAN_BLOCKS:
                    updates[name, key] = gradients[BLOCKS[name]].double() + updates.get((name, key), 0)
            for name in JACOBIAN_BLOCKS:
                cache, shape = caches[BLOCKS[name]], shapes[name]
                updates[name, "exact_jacobian"] = gates.exact_update(model, name, cache, e, jac[name]) + updates.get((name, "exact_jacobian"), 0)
                for key in CONDITIONAL:
                    per_example = conditional[name][key][predicted].reshape(len(idx), *shape)
                    updates[name, key] = gates.exact_update(model, name, cache, e, per_example) + updates.get((name, key), 0)
                g = torch.einsum("bqd,bq->bd", jac[name].flatten(2), e)
                d2 = model.activation_derivative(cache.preactivation).double().flatten(1).square()
                for key in (*SHARED, *CONDITIONAL):
                    if key in SHARED:
                        predicted_credit = e @ feedback[name][key].reshape(10, -1) * sanity[name][key]["scale_deriv"]
                    else:
                        scale = sanity[name][key.removesuffix("_class")]["scale_deriv"]
                        predicted_credit = torch.einsum("bqd,bq->bd", conditional[name][key][predicted], e) * scale
                    credit[name][key][0] += (d2 * (g - predicted_credit).square()).sum().item()
                    credit[name][key][1] += (d2 * g.square()).sum().item()
            del logits, caches, jac
    return dict(estimation=n, evaluation=len(ev), class_counts=counts.tolist(), estimation_fit=sanity,
                held_out_update_cosine={f"{name}:{key}": gates.cosine(update, task[name]) for (name, key), update in updates.items()},
                held_out_credit_explained={f"{name}:{key}": 1 - v[0] / v[1] for name in JACOBIAN_BLOCKS for key, v in credit[name].items()})


def readings(cosines):
    out = {}
    for block in ("conv2", "conv3"):
        deriv, ocf, conditional = cosines[f"{block}:oracle_deriv"], cosines[f"{block}:ocf"], cosines[f"{block}:oracle_deriv_class"]
        out[block] = dict(useful_shared_matrix=deriv >= USEFUL, estimator_limitation=deriv >= USEFUL and ocf < deriv - GAP,
                          example_dependence=deriv < WEAK and conditional >= USEFUL, both_align=deriv >= USEFUL and ocf >= deriv - GAP)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--backbones", nargs="+", default=list(BACKBONES))
    parser.add_argument("--estimation", type=int, default=4000)
    parser.add_argument("--evaluation", type=int, default=1000)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(Path(__file__), args.output / "check_shared_feedback.py")
    device = configure_device("cuda", convolution_backend="native")
    torch.set_num_threads(2)
    protocol = json.loads((ROOT / "runs/ocf_stage3a/protocol.json").read_text(encoding="utf-8"))
    warmup = protocol["head_warmup"]
    data = ProtectedCIFAR.official_train(ROOT / "data", "cifar10")
    ids = runner.target_subset(data, 500, SEED)
    inputs, labels = data.batch(ids, partition="train", device="cpu", dtype=torch.float32)
    results = dict(note=__doc__, target_seed=SEED, backbones={})
    for name in args.backbones:
        start = time.time()
        state = load_checkpoint(ROOT / BACKBONES[name] / "checkpoints" / "step_025000.pt")
        slope = EBDConfig.from_dict(state["config"]).cnn.negative_slope
        config = runner.target_config(dict(protocol, negative_slope=slope), "head", warmup["learning_rate"])
        model = build_target(config, backbone_from_snapshot(state, negative_slope=slope), head_seed=private_seed("screen-head", SEED), device=device)
        warm_head(model, inputs, labels, epochs=warmup["epochs"], learning_rate=warmup["learning_rate"], weight_decay=protocol["weight_decay"],
                  batch_size=protocol["batch_size"], seed=private_seed("screen-warmup", SEED))
        entry = analyze(model, inputs, labels, device, args.estimation, args.evaluation)
        entry.update(run=BACKBONES[name], negative_slope=slope, readings=readings(entry["held_out_update_cosine"]), seconds=round(time.time() - start, 1))
        results["backbones"][name] = entry
        (args.output / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        c, x = entry["held_out_update_cosine"], entry["held_out_credit_explained"]
        print(f"\n{name} (slope {slope}), {entry['seconds']} s; held-out update cosine / derivative-weighted credit explained")
        for block in JACOBIAN_BLOCKS:
            print(f"  {block}: exact {c[block + ':exact_jacobian']:+.4f} | " + " | ".join(
                f"{key} {c[f'{block}:{key}']:+.2f} / {x[f'{block}:{key}']:+.2f}" for key in (*SHARED, *CONDITIONAL)))
        print("  readings: " + json.dumps(entry["readings"]))
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
