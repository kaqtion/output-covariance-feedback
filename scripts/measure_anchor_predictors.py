"""P0 anchor predictors: quantities measurable before any hidden-layer adaptation.

For each pretrained backbone, at one common CIFAR-10 anchor (the usual target subset and 30-epoch
head warm-up), this records per hidden block:

- ``ocf_vs_mean_jacobian``     cosine between the broadcast matrix OCF actually tracks,
                               C = Cov(y_hat, h), and the mean downstream Jacobian E[J];
- ``ocf_vs_preconditioned``    cosine between C and E[J] Sigma, OCF's population target under
                               Stein's lemma. One minus this measures how far real ReLU activity
                               departs from the Gaussian argument;
- ``stein_residual``           ||C - E[J] Sigma|| / ||C||, the same departure as a norm fraction;
- ``preconditioning_rotation`` cosine between E[J] and E[J] Sigma: how far the activity covariance
                               turns the true mean credit direction, independent of any estimator;
- ``cross_path_mass``          1 minus that cosine. In the contribution architecture the analogous
                               quantity was decisive, and at a chain layer the mixing it measures is
                               between units of the same layer rather than between parallel paths;
- spectrum of the sample activity covariance (effective rank, condition number, top-eigenvalue
  share), from the example Gram matrix, whose nonzero eigenvalues are those of Sigma.

All quantities use the training partition only, at an unchanged anchor, and none of them reads an
adaptation outcome. They are candidate predictors, not results: whether any of them ranks the
measured outcomes is the separate question P0 asks.
"""

import argparse
import json
import math
from pathlib import Path
import shutil
import time

import torch

from ebd_credit.config import EBDConfig
from ebd_credit.data import ProtectedCIFAR, private_seed
from ebd_credit.feedback import HIDDEN_BLOCKS, OutputCovarianceFeedback, jacobian_feedback
from ebd_credit.runtime import configure_device
from ebd_credit.state import load_checkpoint, tree_hash
from ebd_credit.transfer import backbone_from_snapshot, build_target, warm_head

import importlib.util

ROOT = Path(__file__).resolve().parents[1]
HIDDEN = ("conv1", "conv2", "conv3", "fc3")
BACKBONES = {"bp_s1": "runs/bp_backbone_cifar100_s1", "bp_s2": "runs/bp_backbone_cifar100_s2",
             "bp_s3": "runs/bp_backbone_cifar100_s3", "ebd_s1": "runs/ebd_backbone_cifar100_s1",
             "ebd_s2": "runs/ebd_backbone_cifar100_s2", "ebd_s3": "runs/ebd_backbone_cifar100_s3",
             "leaky03_s1": "runs/bp_leaky03_backbone_cifar100_s1"}
SEED = 49


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


runner = module("runner", "scripts/run_transfer_screen.py")


def resolve(spec):
    """``name`` from the built-in table, or ``name=run_directory[:step]``; returns (name, run, step)."""
    if spec in BACKBONES:
        return spec, BACKBONES[spec], 25000
    name, _, target = spec.partition("=")
    if not target:
        raise ValueError(f"Unknown backbone {spec!r}; give name=run_directory[:step]")
    run, separator, step = target.rpartition(":")
    if separator and step.isdigit():
        return name, run, int(step)
    return name, target, 25000


def cosine(a, b):
    a, b = a.flatten().double(), b.flatten().double()
    return float(a @ b / (a.norm() * b.norm() + 1e-300))


def relative_gap(a, b):
    a, b = a.flatten().double(), b.flatten().double()
    return float((a - b).norm() / (a.norm() + 1e-300))


@torch.no_grad()
def activity_spectrum(model, data, ids, *, batch_size, device):
    """Eigenvalues of each block's sample activity covariance, via the example Gram matrix.

    The Gram matrix of the centered activity has the same nonzero eigenvalues as the covariance, so
    this measures the spectrum the rule actually sees on this many examples. Rank is capped by the
    example count, which is recorded.
    """
    mode = model.training
    model.eval()
    try:
        blocks = [[] for _ in range(HIDDEN_BLOCKS)]
        for start in range(0, len(ids), batch_size):
            x, _ = data.batch(ids[start:start + batch_size], partition="train", device=device,
                              dtype=model.config.parameter_dtype)
            _, caches = model.forward_with_cache(x)
            for k in range(HIDDEN_BLOCKS):
                blocks[k].append(caches[k].activity.flatten(1).float())
        out = {}
        for k, name in enumerate(HIDDEN):
            activity = torch.cat(blocks[k])
            activity -= activity.mean(0, keepdim=True)
            gram = (activity @ activity.T).double() / len(activity)
            values = torch.linalg.eigvalsh(gram).clamp_min(0).flip(0)
            total = float(values.sum())
            share = values / (total + 1e-300)
            positive = values[values > values[0] * 1e-12]
            out[name] = dict(examples=len(activity), width=activity.shape[1],
                             effective_rank=float(torch.exp(-(share[share > 0] * share[share > 0].log()).sum())),
                             stable_rank=float(total / (values[0] + 1e-300)),
                             condition_number=float(values[0] / positive[-1]) if len(positive) else float("inf"),
                             top_eigenvalue_share=float(share[0]), numerical_rank=int(len(positive)))
            del activity, gram
        return out
    finally:
        model.train(mode)


def measure(model, data, ids, *, device, gram_examples, gram_batch):
    anchor = tree_hash(model.state_dict())
    covariance, _ = OutputCovarianceFeedback.calibrate(model, data, ids, decay=1.)
    tracked = covariance.feedbacks()
    with runner.differentiable_weights(model):
        mean_jacobian, _ = jacobian_feedback(model, data, ids, precondition=False)
        preconditioned, _ = jacobian_feedback(model, data, ids, precondition=True)
    if tree_hash(model.state_dict()) != anchor:
        raise AssertionError("Anchor measurement changed the model")
    spectrum = activity_spectrum(model, data, ids[:gram_examples], batch_size=gram_batch, device=device)
    blocks = {}
    for k, name in enumerate(HIDDEN):
        c, j, p = tracked[k], mean_jacobian[k], preconditioned[k]
        rotation = cosine(j, p)
        blocks[name] = dict(ocf_vs_mean_jacobian=cosine(c, j), ocf_vs_preconditioned=cosine(c, p),
                            stein_residual=relative_gap(c, p * (c.flatten() @ p.flatten() / (p.flatten() @ p.flatten() + 1e-300))),
                            stein_residual_unscaled=relative_gap(c, p), preconditioning_rotation=rotation,
                            cross_path_mass=1 - rotation,
                            norm_ocf=float(c.double().norm()), norm_mean_jacobian=float(j.double().norm()),
                            norm_preconditioned=float(p.double().norm()), spectrum=spectrum[name])
    return blocks


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--backbones", nargs="+", default=list(BACKBONES),
                        help="Named entries from the built-in table, or name=run_directory[:step] (default step 25000)")
    parser.add_argument("--per-class", type=int, default=500)
    parser.add_argument("--calibration", type=int, default=4000)
    parser.add_argument("--gram-examples", type=int, default=512)
    parser.add_argument("--gram-batch", type=int, default=64)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(Path(__file__), args.output / Path(__file__).name)
    device = configure_device(args.device, convolution_backend="native")
    torch.set_num_threads(2)
    protocol = json.loads((ROOT / "runs/ocf_stage3a/protocol.json").read_text(encoding="utf-8"))
    warmup = protocol["head_warmup"]
    data = ProtectedCIFAR.official_train(ROOT / "data", "cifar10")
    ids = runner.target_subset(data, args.per_class, SEED)
    inputs, labels = data.batch(ids, partition="train", device="cpu", dtype=torch.float32)
    if args.calibration > len(ids):
        raise ValueError("Calibration sample exceeds the target subset")
    results = dict(note=__doc__, target_seed=SEED, per_class=args.per_class, calibration_examples=args.calibration,
                   gram_examples=args.gram_examples, data_identity=data.identity, assessment_used=False,
                   official_test_used=False, backbones={})
    for spec in args.backbones:
        start = time.time()
        name, run, step = resolve(spec)
        state = load_checkpoint(ROOT / run / "checkpoints" / f"step_{step:06d}.pt")
        slope = EBDConfig.from_dict(state["config"]).cnn.negative_slope
        config = runner.target_config(dict(protocol, negative_slope=slope), "head", warmup["learning_rate"])
        model = build_target(config, backbone_from_snapshot(state, negative_slope=slope),
                             head_seed=private_seed("screen-head", SEED), device=device)
        warm_head(model, inputs, labels, epochs=warmup["epochs"], learning_rate=warmup["learning_rate"],
                  weight_decay=protocol["weight_decay"], batch_size=protocol["batch_size"],
                  seed=private_seed("screen-warmup", SEED))
        blocks = measure(model, data, ids[:args.calibration], device=device,
                         gram_examples=args.gram_examples, gram_batch=args.gram_batch)
        results["backbones"][name] = dict(run=run, checkpoint_step=step, negative_slope=slope, blocks=blocks,
                                          anchor_sha256=tree_hash(model.state_dict()), seconds=round(time.time() - start, 1))
        (args.output / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        print(f"\n{name} (slope {slope}), {results['backbones'][name]['seconds']} s")
        for block in HIDDEN:
            b = blocks[block]
            print(f"  {block:6} ocf~E[J] {b['ocf_vs_mean_jacobian']:+.3f} | ocf~E[J]S {b['ocf_vs_preconditioned']:+.3f} "
                  f"| stein_res {b['stein_residual']:.3f} | cross_path {b['cross_path_mass']:.3f} "
                  f"| eff_rank {b['spectrum']['effective_rank']:.1f}/{b['spectrum']['numerical_rank']}")
        del model
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
    print(f"\nWrote {args.output / 'results.json'}")


if __name__ == "__main__":
    main()
