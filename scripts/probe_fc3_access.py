"""Design check, 17 September 2026: is target information lost at fc3?

Same-backbone ridge probes at three sites of each frozen pretrained backbone, for CIFAR-10 with 500 images per class:
fc3's input (conv3's output, flattened), fc3's preactivation and fc3's output (after its activation). Each probe is a
ridge regression onto one-hot targets (the transfer head's squared-error objective), solved directly, with and without
an intercept (the transfer head has none). The ridge strength is chosen per cell, site and variant from a grid relative
to the mean feature eigenvalue, on the stopping half of the regime check's validation split, and scored on its scoring
half. Cells are target seeds 43-45 with the regime check's subsets. The SGD head-only runs on the same cells (learning
rate 1e-4, stopped on the stopping half) are the reference.
Backbones: BP ReLU s1-s3, EBD s1-s3 and the leaky-ReLU BP backbone s1. Only the CIFAR-10 training partition is loaded.

Readings fixed before running, per backbone (means over cells):
- the frozen-feature baseline is limited by its optimization if the ridge probe on fc3's output without intercept beats
  the SGD head by at least 2 points;
- fc3's activation is a bottleneck on the ReLU BP backbones if the better of the input and preactivation probes beats
  the output probe (all with intercept) by at least 6.9 points (half the leaky - ReLU head-only gap) on all three;
- otherwise the ReLU-leaky head-only gap is attributed to the trunk rather than to fc3's activation.
"""

import argparse
from dataclasses import replace
import importlib.util
import json
from pathlib import Path
import shutil
import time

import numpy as np
import torch

from ebd_credit.config import EBDConfig
from ebd_credit.data import ProtectedCIFAR
from ebd_credit.runtime import configure_device
from ebd_credit.state import load_checkpoint
from ebd_credit.transfer import backbone_from_snapshot, build_target

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("runner", ROOT / "scripts/run_transfer_screen.py")
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)
VALIDATION = dict(per_class=1000, seed="regime-check-validation-v1")
SEEDS, LAMBDAS = (43, 44, 45), [10. ** k for k in range(-6, 3)]
SITES = ("input", "preactivation", "output")
BACKBONES = {
    "bp_s1": ("runs/bp_backbone_cifar100_s1", "runs/ocf_relu_head_reference_20260917/A/cells/bp_s1_pc500_t{seed}/head_1e-4.json"),
    "bp_s2": ("runs/bp_backbone_cifar100_s2", "runs/ocf_relu_head_reference_20260917/A/cells/bp_s2_pc500_t{seed}/head_1e-4.json"),
    "bp_s3": ("runs/bp_backbone_cifar100_s3", "runs/ocf_relu_head_reference_20260917/A/cells/bp_s3_pc500_t{seed}/head_1e-4.json"),
    "ebd_s1": ("runs/ebd_backbone_cifar100_s1", "runs/ocf_regime_check_20260917/A/cells/ebd_s1_pc500_t{seed}/head_1e-4.json"),
    "ebd_s2": ("runs/ebd_backbone_cifar100_s2", "runs/ocf_regime_check_20260917/A/cells/ebd_s2_pc500_t{seed}/head_1e-4.json"),
    "ebd_s3": ("runs/ebd_backbone_cifar100_s3", "runs/ocf_regime_check_20260917/A/cells/ebd_s3_pc500_t{seed}/head_1e-4.json"),
    "leaky03_s1": ("runs/bp_leaky03_backbone_cifar100_s1", "runs/ocf_leaky_transfer_check_20260917/cells/leaky03_s1_pc500_t{seed}/head_1e-4.json"),
}
OPTIMIZATION_MARGIN, BOTTLENECK_MARGIN = 2., 6.9


@torch.no_grad()
def features(model, inputs, device, chunk=250):
    parts = {site: [] for site in SITES}
    for s in range(0, len(inputs), chunk):
        _, caches = model.forward_with_cache(inputs[s:s + chunk].to(device, torch.float64))
        parts["input"].append(caches[3].incoming.double())
        parts["preactivation"].append(caches[3].preactivation.double())
        parts["output"].append(caches[3].activity.double())
    return {site: torch.cat(value) for site, value in parts.items()}


@torch.no_grad()
def ridge_path(train, targets, evaluation, intercept):
    """Validation logits for each relative ridge strength, and the largest relative stationarity error of the solutions."""
    x, y, v = train, targets, evaluation
    if intercept:
        mx, my = x.mean(0), y.mean(0)
        x, y, v = x - mx, y - my, v - mx
    n = len(x)
    gram, cross = x.T @ x / n, x.T @ y / n
    values, vectors = torch.linalg.eigh(gram)
    scale, rotated = values.clamp_min(0).mean(), vectors.T @ cross
    outputs, error = [], 0.
    for lam in LAMBDAS:
        weight = vectors @ (rotated / (values.clamp_min(0) + lam * scale)[:, None])
        residual = gram @ weight + lam * scale * weight - cross
        error = max(error, (residual.norm() / cross.norm()).item())
        outputs.append(v @ weight + (my if intercept else 0))
    return outputs, error


def effective_rank(x):
    centered = x - x.mean(0)
    values = torch.linalg.eigvalsh(centered.T @ centered / len(x)).clamp_min(0)
    return (values.sum() ** 2 / values.square().sum()).item()


def stopped_head(path):
    record = json.loads(Path(path).read_text(encoding="utf-8"))
    epochs = [int(e) for e in record["curve"] if int(e) > 0]
    best = max(epochs, key=lambda e: (record["curve"][str(e)]["halves"]["stopping"]["accuracy"], -e))
    return 100 * record["curve"][str(best)]["halves"]["scoring"]["accuracy"], record


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--backbones", nargs="+", default=list(BACKBONES))
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(Path(__file__), args.output / "probe_fc3_access.py")
    device = configure_device("cuda", convolution_backend="native")
    torch.set_num_threads(2)
    protocol = json.loads((ROOT / "runs/ocf_stage3a/protocol.json").read_text(encoding="utf-8"))
    data = ProtectedCIFAR.official_train(ROOT / "data", "cifar10")
    split = runner.validation_split(data, VALIDATION)
    reference = json.loads((ROOT / "runs/ocf_regime_check_20260917/validation.json").read_text(encoding="utf-8"))
    if reference["stopping"] != split["stopping"].tolist() or reference["scoring"] != split["scoring"].tolist():
        raise AssertionError("Validation split differs from the regime check's")
    excluded = np.concatenate([split["stopping"], split["scoring"]])
    cut = len(split["stopping"])
    eval_x, eval_y = data.batch(excluded, partition="train", device="cpu", dtype=torch.float32)
    labels = eval_y.numpy()
    results = dict(note=__doc__, lambdas=LAMBDAS, backbones={})
    for name in args.backbones:
        start = time.time()
        run, head_template = BACKBONES[name]
        state = load_checkpoint(ROOT / run / "checkpoints" / "step_025000.pt")
        slope = EBDConfig.from_dict(state["config"]).cnn.negative_slope
        config = runner.target_config(dict(protocol, negative_slope=slope), "head", 1e-3)
        model = build_target(config, backbone_from_snapshot(state, negative_slope=slope), head_seed=0, device=device)
        evaluation = features(model, eval_x, device)
        entry = dict(run=run, negative_slope=slope, cells={})
        for seed in args.seeds:
            ids = runner.target_subset(data, 500, seed, excluded)
            head_accuracy, head_record = stopped_head(ROOT / head_template.format(seed=seed))
            anchor = json.loads((Path(ROOT / head_template.format(seed=seed)).parent / "anchor.json").read_text(encoding="utf-8"))
            if anchor["subset_ids"] != ids.tolist():
                raise AssertionError(f"{name} seed {seed}: subset differs from the head-only reference")
            inputs, targets = data.batch(ids, partition="train", device="cpu", dtype=torch.float32)
            train = features(model, inputs, device)
            onehot = torch.nn.functional.one_hot(targets.to(device), 10).double()
            cell = dict(sgd_head=head_accuracy, probes={}, effective_rank={}, stationarity_error=0.,
                        fc3_active_share_per_image=(train["preactivation"] > 0).double().mean().item(),
                        fc3_never_active_on_subset=1 - (train["preactivation"] > 0).any(0).double().mean().item())
            for site in SITES:
                cell["effective_rank"][site] = effective_rank(train[site])
                for intercept in (False, True):
                    outputs, error = ridge_path(train[site], onehot, evaluation[site], intercept)
                    cell["stationarity_error"] = max(cell["stationarity_error"], error)
                    rows = []
                    for lam, out in zip(LAMBDAS, outputs):
                        correct = out.argmax(1).cpu().numpy() == labels
                        rows.append(dict(lam=lam, stopping=100 * correct[:cut].mean(), scoring=100 * correct[cut:].mean()))
                    best = max(rows, key=lambda r: (r["stopping"], r["lam"]))
                    cell["probes"][f"{site}_{'intercept' if intercept else 'no_intercept'}"] = dict(selected=best, path=rows)
            entry["cells"][str(seed)] = cell
        del model, evaluation
        torch.cuda.empty_cache()
        entry["seconds"] = round(time.time() - start, 1)
        results["backbones"][name] = entry
        (args.output / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        mean = lambda key: float(np.mean([c["probes"][key]["selected"]["scoring"] for c in entry["cells"].values()]))
        entry["means"] = {key: mean(key) for key in next(iter(entry["cells"].values()))["probes"]}
        entry["means"]["sgd_head"] = float(np.mean([c["sgd_head"] for c in entry["cells"].values()]))
        print(f"\n{name} (slope {slope}), {entry['seconds']} s; largest ridge stationarity error "
              f"{max(c['stationarity_error'] for c in entry['cells'].values()):.1e}")
        print(f"  SGD head {entry['means']['sgd_head']:.2f}; fc3 active per image "
              f"{np.mean([c['fc3_active_share_per_image'] for c in entry['cells'].values()]):.3f}, never active on the subset "
              f"{np.mean([c['fc3_never_active_on_subset'] for c in entry['cells'].values()]):.3f}")
        for site in SITES:
            ranks = np.mean([c["effective_rank"][site] for c in entry["cells"].values()])
            print(f"  {site:14s} ridge no intercept {entry['means'][site + '_no_intercept']:.2f}, with intercept "
                  f"{entry['means'][site + '_intercept']:.2f}; effective rank {ranks:.1f}")
    results["readings"] = {}
    for name, entry in results["backbones"].items():
        m = entry["means"]
        results["readings"][name] = dict(optimization_gap=m["output_no_intercept"] - m["sgd_head"],
                                         optimization_limited=m["output_no_intercept"] - m["sgd_head"] >= OPTIMIZATION_MARGIN,
                                         activation_gap=max(m["input_intercept"], m["preactivation_intercept"]) - m["output_intercept"])
    relu = [n for n in ("bp_s1", "bp_s2", "bp_s3") if n in results["readings"]]
    if len(relu) == 3:
        results["fc3_activation_bottleneck"] = all(results["readings"][n]["activation_gap"] >= BOTTLENECK_MARGIN for n in relu)
    (args.output / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print("\nReadings: " + json.dumps(results["readings"], indent=1))
    if "fc3_activation_bottleneck" in results:
        print(f"fc3 activation bottleneck on all three ReLU BP backbones: {results['fc3_activation_bottleneck']}")


if __name__ == "__main__":
    main()
