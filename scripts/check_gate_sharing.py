"""Design check, 17 September 2026: can a strong BP-pretrained backbone keep densely shared gating?

On EBD-pretrained backbones OCF beat tuned BP, mostly through the convolutions, where one fixed feedback matrix per layer
still aligns with the gradient. This measures, with one procedure for every backbone, whether a backbone gives fixed
feedback that alignment, and at what source accuracy.

Per backbone (a source run and step):
- source accuracy on the complete CIFAR-100 development partition, as in the transfer runner's backbone records;
- a CIFAR-10 transfer anchor: target seed 49 (unused so far; 31-42 stay reserved for stage 3B), 500 images per class from
  the training partition, the usual 30-epoch head warmup at 1e-3, the backbone's own activation slope;
- the subset split into an estimation set (4,000) and a held-out evaluation set (1,000);
- gate density: mean share of units with positive preactivation per example, per hidden block (estimation set);
- per-example Jacobians d y_hat / d h for conv2, conv3 and fc3: their estimation-set mean, and on the evaluation set the
  share of Jacobian energy the mean leaves unexplained and its mean cosine with each example's Jacobian;
- held-out update alignment, over batches of 25 from the evaluation set: cosine between the BP gradient and the summed
  update from broadcasting the error through (a) each example's exact Jacobian (sanity: 1), (b) the estimation-set mean
  Jacobian, (c) OCF's centered covariance feedback Cov(y_hat, h) from the estimation set, through the library's
  broadcast_gradients.
Decision rule for a leaky backbone, fixed before its pretraining: a full OCF-versus-BP transfer comparison follows only
if its source accuracy is at least the mean of the three ReLU BP backbones' records minus 2 points and its held-out conv3
mean-Jacobian update cosine is at least 0.8.
Only the CIFAR-10 training partition and the CIFAR-100 development partition are loaded.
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

from ebd_credit.cnn import EBDCNN
from ebd_credit.config import EBDConfig
from ebd_credit.data import ProtectedCIFAR, private_seed
from ebd_credit.feedback import broadcast_gradients
from ebd_credit.objectives import convolution_weight_pullback
from ebd_credit.runtime import configure_device
from ebd_credit.state import load_checkpoint, tree_hash
from ebd_credit.transfer import backbone_from_snapshot, build_target, warm_head

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("runner", ROOT / "scripts/run_transfer_screen.py")
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)
BLOCKS = {"conv1": 0, "conv2": 1, "conv3": 2, "fc3": 3}
JACOBIAN_BLOCKS = ("conv2", "conv3", "fc3")
REFERENCE = [f"runs/ocf_stage3a/backbones/bp_s{s}.json" for s in (1, 2, 3)]
BATCH, SEED, MIN_ALIGNMENT, ACCURACY_MARGIN = 25, 49, .8, .02


def cosine(a, b):
    return (torch.dot(a.flatten(), b.flatten()) / (a.norm() * b.norm() + 1e-300)).item()


def with_jacobians(model, x):
    """Logits, caches and per-example Jacobians d y_hat / d h for conv2, conv3 and fc3, shaped [B, 10, *h]."""
    logits, caches = model.forward_with_cache(x)
    activities = [caches[BLOCKS[name]].activity for name in JACOBIAN_BLOCKS]
    rows = [[] for _ in JACOBIAN_BLOCKS]
    for q in range(logits.shape[1]):
        for i, g in enumerate(torch.autograd.grad(logits[:, q].sum(), activities, retain_graph=True)):
            rows[i].append(g.detach().double())
    return logits, caches, {name: torch.stack(rows[i], 1) for i, name in enumerate(JACOBIAN_BLOCKS)}


def exact_update(model, name, cache, error, jacobian):
    """Update from each example's own Jacobian [B, 10, *h], with the activation derivative and incoming activity."""
    derivative, incoming, layer = model.activation_derivative(cache.preactivation), cache.incoming.detach().double(), model.layers[BLOCKS[name]]
    if name == "fc3":
        return (derivative * torch.einsum("bqd,bq->bd", jacobian, error)).T @ incoming
    signal = derivative * torch.einsum("bqpmn,bq->bpmn", jacobian, error)
    return convolution_weight_pullback(incoming, signal.permute(1, 0, 2, 3), kernel=layer.weight.shape[-1],
                                       stride=layer.stride[0], padding=layer.padding[0])


def analyze(model, inputs, labels, device, n_estimation, n_evaluation):
    order = torch.randperm(len(inputs), generator=torch.Generator().manual_seed(private_seed("gate-sharing-split", SEED)))
    est, ev = order[:n_estimation], order[n_estimation:n_estimation + n_evaluation]
    shapes = {name: model.history_shapes[i] for name, i in BLOCKS.items()}
    dims = {name: math.prod(shape[1:]) for name, shape in shapes.items()}
    zeros = lambda *shape: torch.zeros(*shape, dtype=torch.float64, device=device)
    density = {name: 0. for name in BLOCKS}
    jacobian_sum = {name: zeros(10, dims[name]) for name in JACOBIAN_BLOCKS}
    moments = {name: dict(yh=zeros(10, dims[name]), y=zeros(10), h=zeros(dims[name])) for name in JACOBIAN_BLOCKS}
    with runner.differentiable_weights(model):
        for s in range(0, len(est), BATCH):
            logits, caches, jac = with_jacobians(model, inputs[est[s:s + BATCH]].to(device, torch.float64))
            y_hat = logits.detach().double()
            for name, i in BLOCKS.items():
                density[name] += (caches[i].preactivation > 0).double().flatten(1).mean(1).sum().item()
            for name in JACOBIAN_BLOCKS:
                h = caches[BLOCKS[name]].activity.detach().double().flatten(1)
                jacobian_sum[name] += jac[name].flatten(2).sum(0)
                moments[name]["yh"] += y_hat.T @ h
                moments[name]["y"] += y_hat.sum(0)
                moments[name]["h"] += h.sum(0)
            del logits, caches, jac
    n = len(est)
    mean_jacobian = {name: (jacobian_sum[name] / n).reshape(shapes[name]) for name in JACOBIAN_BLOCKS}
    covariance = {name: (m["yh"] / n - torch.outer(m["y"] / n, m["h"] / n)).reshape(shapes[name]) for name, m in moments.items()}
    padding = zeros(*shapes["conv1"])
    feedback_sets = dict(mean_jacobian=mean_jacobian, ocf=covariance)
    task, updates, stats = {}, {}, {name: [0., 0., 0., 0] for name in JACOBIAN_BLOCKS}
    with runner.differentiable_weights(model):
        weights = [model.layers[BLOCKS[name]].weight for name in JACOBIAN_BLOCKS]
        for s in range(0, len(ev), BATCH):
            idx = ev[s:s + BATCH]
            y = F.one_hot(labels[idx].to(device), 10).double()
            logits, caches, jac = with_jacobians(model, inputs[idx].to(device, torch.float64))
            for name, gradient in zip(JACOBIAN_BLOCKS, torch.autograd.grad(F.mse_loss(logits, y), weights)):
                task[name] = gradient.detach().double() + task.get(name, 0)
            error = (logits - y).detach().double()
            for kind, feedback in feedback_sets.items():
                gradients = broadcast_gradients(model, caches, error, (padding, *(feedback[name] for name in JACOBIAN_BLOCKS)))
                for name in JACOBIAN_BLOCKS:
                    updates[name, kind] = gradients[BLOCKS[name]].double() + updates.get((name, kind), 0)
            for name in JACOBIAN_BLOCKS:
                cache = caches[BLOCKS[name]]
                updates[name, "exact_jacobian"] = exact_update(model, name, cache, error, jac[name]) + updates.get((name, "exact_jacobian"), 0)
                a, b = jac[name].flatten(1), mean_jacobian[name].flatten()[None]
                stats[name][0] += (a - b).square().sum().item()
                stats[name][1] += a.square().sum().item()
                stats[name][2] += ((a * b).sum(1) / (a.norm(dim=1) * b.norm() + 1e-300)).sum().item()
                stats[name][3] += len(a)
            del logits, caches, jac
    return dict(estimation=n, evaluation=len(ev),
                gate_density={name: density[name] / n for name in BLOCKS},
                held_out_update_cosine={f"{name}:{kind}": cosine(update, task[name]) for (name, kind), update in updates.items()},
                held_out_jacobian={name: dict(unexplained_share=s[0] / s[1], mean_example_cosine=s[2] / s[3]) for name, s in stats.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--backbones", nargs="+", required=True, help="name=run_directory[:step] (default step 25000)")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--estimation", type=int, default=4000)
    parser.add_argument("--evaluation", type=int, default=1000)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(Path(__file__), args.output / "check_gate_sharing.py")
    device = configure_device(args.device, convolution_backend="native")
    torch.set_num_threads(2)
    protocol = json.loads((ROOT / "runs/ocf_stage3a/protocol.json").read_text(encoding="utf-8"))
    warmup = protocol["head_warmup"]
    target, source = ProtectedCIFAR.official_train(ROOT / "data", "cifar10"), ProtectedCIFAR.official_train(ROOT / "data", "cifar100")
    dev_x, dev_y = source.batch(source.splits["development"], partition="development", device="cpu", dtype=torch.float32)
    reference = float(np.mean([json.loads((ROOT / path).read_text(encoding="utf-8"))["source_development"]["accuracy"] for path in REFERENCE]))
    ids = runner.target_subset(target, 500, SEED)
    inputs, labels = target.batch(ids, partition="train", device="cpu", dtype=torch.float32)
    results = dict(note=__doc__, target_seed=SEED, reference_relu_source_accuracy=reference, backbones={})
    for item in args.backbones:
        start = time.time()
        name, location = item.split("=", 1)
        run, separator, step = location.rpartition(":")
        if not separator or not step.isdigit():  # no step given; a drive letter's colon is not one
            run, step = location, "25000"
        state = load_checkpoint(ROOT / run / "checkpoints" / f"step_{int(step):06d}.pt")
        config = EBDConfig.from_dict(state["config"])
        if state["identity"]["data"] != source.identity:
            raise ValueError(f"{name} was not trained on the protected CIFAR-100 split")
        slope = config.cnn.negative_slope
        source_model = EBDCNN(config, device=device)
        source_model.load_state_dict(state["model"])
        source_metrics, _ = runner.evaluate(source_model, dev_x, dev_y, device)
        del source_model
        target_config = runner.target_config(protocol, "head", warmup["learning_rate"])
        target_config = replace(target_config, cnn=replace(target_config.cnn, negative_slope=slope))
        model = build_target(target_config, backbone_from_snapshot(state, negative_slope=slope), head_seed=private_seed("screen-head", SEED), device=device)
        warm_head(model, inputs, labels, epochs=warmup["epochs"], learning_rate=warmup["learning_rate"], weight_decay=protocol["weight_decay"],
                  batch_size=protocol["batch_size"], seed=private_seed("screen-warmup", SEED))
        entry = analyze(model, inputs, labels, device, args.estimation, args.evaluation)
        entry.update(run=run, step=state["step"], negative_slope=slope, source_development=runner.compact(source_metrics),
                     anchor_sha256=tree_hash(model.state_dict()), seconds=round(time.time() - start, 1))
        if slope > 0:
            conv3 = entry["held_out_update_cosine"]["conv3:mean_jacobian"]
            entry["decision"] = dict(source_accuracy_ok=source_metrics["accuracy"] >= reference - ACCURACY_MARGIN,
                                     conv3_alignment_ok=conv3 >= MIN_ALIGNMENT)
            entry["decision"]["transfer_comparison"] = all(entry["decision"].values())
        results["backbones"][name] = entry
        (args.output / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        c, j = entry["held_out_update_cosine"], entry["held_out_jacobian"]
        print(f"\n{name}: slope {slope}, step {entry['step']}, CIFAR-100 development accuracy {100 * source_metrics['accuracy']:.2f}% "
              f"(ReLU reference {100 * reference:.2f}%), {entry['seconds']} s")
        print("  gate density: " + ", ".join(f"{b} {v:.3f}" for b, v in entry["gate_density"].items()))
        for block in JACOBIAN_BLOCKS:
            print(f"  {block}: update cosine exact {c[block + ':exact_jacobian']:+.4f}, mean Jacobian {c[block + ':mean_jacobian']:+.2f}, "
                  f"OCF {c[block + ':ocf']:+.2f}; mean Jacobian leaves {j[block]['unexplained_share']:.2f} unexplained, "
                  f"example cosine {j[block]['mean_example_cosine']:.2f}")
        if "decision" in entry:
            print("  decision: " + json.dumps(entry["decision"]))
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
