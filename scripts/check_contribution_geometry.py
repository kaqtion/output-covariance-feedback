"""Run the declared synthetic geometry factorial and a fixed-teacher demonstration."""

import argparse
import json
import math
from pathlib import Path
import shutil

import numpy as np
import torch

from ebd_credit.contribution_feedback import RULES, covariance, estimate_feedback, vector_metrics
from ebd_credit.data import file_hash, json_hash
from ebd_credit.resnet_study import write_json

ROOT = Path(__file__).resolve().parents[1]


def optimization(spec, ridge):
    generator = torch.Generator().manual_seed(spec["seed"])
    d, k, rho = spec["width"], spec["outputs"], spec["correlation"]
    normal = lambda *shape: torch.randn(*shape, generator=generator, dtype=torch.float64)
    a, b, teacher = (normal(k, d) / math.sqrt(d) for _ in range(3))
    rotation = torch.linalg.qr(normal(d, d))[0]
    eig = torch.logspace(0, math.log10(spec["condition_number"]), d, dtype=torch.float64)
    eig *= d / eig.sum()
    initial = torch.diag(eig.sqrt())
    datasets = []
    for n in (spec["train_examples"], spec["evaluation_examples"]):
        v = normal(n, d)
        s = rho * v @ rotation.T + math.sqrt(1 - rho**2) * normal(n, d)
        datasets.append((v, s, v @ teacher.T))
    orders = [torch.randperm(spec["train_examples"], generator=generator) for _ in range(spec["epochs"])]
    results = {}
    for rule in RULES:
        weight, curve = initial.clone(), []
        for epoch in range(spec["epochs"] + 1):
            if epoch:
                v, s, target = datasets[0]
                for ids in orders[epoch - 1].split(spec["batch_size"]):
                    u = v[ids] @ weight.T
                    q = u @ a.T
                    z = q + s[ids] @ b.T
                    feedback = a if rule == "bp" else estimate_feedback(z, u, q, rule=rule, ridge_relative=ridge)[0]
                    delta = 2 * (z - target[ids]) / z.numel()
                    weight -= spec["learning_rate"] * (delta @ feedback).T @ v[ids]
            losses = []
            for v, s, target in datasets:
                losses.append(float(((v @ weight.T @ a.T + s @ b.T) - target).square().mean()))
            if not all(math.isfinite(value) for value in losses):
                results[rule] = dict(status="failed_nonfinite", curve=curve, epoch=epoch)
                break
            curve.append(dict(epoch=epoch, training_mse=losses[0], evaluation_mse=losses[1]))
        else:
            results[rule] = dict(status="completed", curve=curve)
    return results


def run(protocol, output):
    if protocol.get("schema") != 1 or min(protocol["sample_sizes"]) <= protocol["code_width"]:
        raise ValueError("Geometry requires the declared schema and full-rank-capable sample sizes")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "protocol.json", protocol)
    manifest = dict(status="running", protocol_sha256=json_hash(protocol), real_data_used=False,
                    assessment_used=False, files={})
    for relative in ("scripts/check_contribution_geometry.py", "src/ebd_credit/contribution_feedback.py"):
        destination = output / "source" / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / relative, destination)
        manifest["files"][relative] = file_hash(destination)
    write_json(output / "manifest.json", manifest)
    d, k = protocol["code_width"], protocol["outputs"]
    rows = []
    for seed in protocol["matrix_seeds"]:
        generator = torch.Generator().manual_seed(seed)
        normal = lambda *shape: torch.randn(*shape, generator=generator, dtype=torch.float64)
        a, b, teacher = (normal(k, d) / math.sqrt(d) for _ in range(3))
        rotation, basis = (torch.linalg.qr(normal(d, d))[0] for _ in range(2))
        # The Monte Carlo and minibatch samples are independent; conditions reuse the same draws.
        draws = {n: (normal(n, d), normal(n, d)) for n in protocol["sample_sizes"]}
        for condition in protocol["condition_numbers"]:
            eigenvalues = torch.logspace(0, math.log10(condition), d, dtype=torch.float64)
            eigenvalues *= d / eigenvalues.sum()
            root = (basis * eigenvalues.sqrt()) @ basis.T
            sigma = (basis * eigenvalues) @ basis.T
            inverse_root = (basis * eigenvalues.rsqrt()) @ basis.T
            for rho in protocol["correlations"]:
                cross_population = rho * b @ rotation @ root
                global_population = a @ sigma + cross_population
                for n, (latent, noise) in draws.items():
                    u = latent @ root.T
                    s = rho * latent @ rotation.T + math.sqrt(1 - rho**2) * noise
                    q, z = u @ a.T, u @ a.T + s @ b.T
                    empirical = covariance(u, u)
                    own, glob = covariance(q, u), covariance(z, u)
                    identity_error = float((own - a @ empirical).norm() / (a @ empirical).norm())
                    decomposition_error = float((glob - own - b @ covariance(s, u)).norm() / glob.norm())
                    exact, _ = estimate_feedback(z, u, q, rule="own_corrected", ridge_relative=0., ridge_floor=0.)
                    exact_error = float((exact - a).norm() / a.norm())
                    if max(identity_error, decomposition_error, exact_error) > protocol["identity_relative_tolerance"]:
                        raise AssertionError("An exact finite-batch geometry identity failed")
                    delta = 2 * (z - latent @ teacher.T) / z.numel()
                    reference_gradient = (delta @ a).T @ latent
                    estimates = {}
                    for rule in RULES[1:]:
                        matrix, stats = estimate_feedback(z, u, q, rule=rule, ridge_relative=protocol["ridge_relative"], diagnostics=True)
                        estimates[rule] = dict(operator=vector_metrics(matrix, a),
                                               parameter_gradient=vector_metrics((delta @ matrix).T @ latent, reference_gradient),
                                               ridge=stats["ridge"], numerical_rank=stats["numerical_rank"])
                    rows.append(dict(seed=seed, condition_number=condition, correlation=rho, samples=n,
                                     identity_relative_error=identity_error, decomposition_relative_error=decomposition_error,
                                     exact_recovery_relative_error=exact_error, estimates=estimates,
                                     empirical_global_population_relative_error=float((glob - global_population).norm() / global_population.norm()),
                                     population_raw_relative_error=float((global_population - a).norm() / a.norm()),
                                     population_corrected_cross_relative_norm=float((rho * b @ rotation @ inverse_root).norm() / a.norm()),
                                     population_cross_relative_norm=float(cross_population.norm() / a.norm())))
    supervised = optimization(protocol["optimization"], protocol["ridge_relative"])
    result = dict(status="passed", rows=rows, optimization=supervised, conditions=len(rows),
                  max_identity_relative_error=max(r["identity_relative_error"] for r in rows),
                  max_exact_recovery_relative_error=max(r["exact_recovery_relative_error"] for r in rows),
                  interpretation="The gate checks algebra, not generalization. Population errors have finite-sample noise. "
                                 "Correlated sibling inputs are intervention-independent; no real CIFAR examples were read.")
    write_json(output / "result.json", result)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(protocol["condition_numbers"]), figsize=(14, 4), squeeze=False)
    for ax, condition in zip(axes[0], protocol["condition_numbers"]):
        for rule in RULES[1:]:
            values = [np.mean([r["estimates"][rule]["operator"]["relative_error"] for r in rows
                               if r["condition_number"] == condition and r["correlation"] == rho and r["samples"] == max(protocol["sample_sizes"])])
                      for rho in protocol["correlations"]]
            ax.plot(protocol["correlations"], values, marker="o", label=rule)
        ax.set(title=f"Covariance condition number {condition}", xlabel="Sibling correlation", ylabel="Relative feedback error")
        ax.grid(alpha=.2)
    axes[0][-1].legend(fontsize=8)
    fig.tight_layout()
    for suffix in ("png", "svg"):
        fig.savefig(output / f"feedback_geometry.{suffix}", dpi=160)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 4))
    for rule, record in supervised.items():
        ax.plot([v["epoch"] for v in record["curve"]], [v["evaluation_mse"] for v in record["curve"]], label=rule)
    ax.set(xlabel="Epoch", ylabel="Fixed-teacher evaluation MSE", title="Secondary synthetic optimization check")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output / "synthetic_optimization.png", dpi=160)
    plt.close(fig)
    manifest.update(status="completed", result_sha256=file_hash(output / "result.json"))
    write_json(output / "manifest.json", manifest)
    print(json.dumps({k: result[k] for k in ("status", "conditions", "max_identity_relative_error", "max_exact_recovery_relative_error")}), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=ROOT / "configs/contribution/geometry.json")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    run(json.loads(args.protocol.read_text(encoding="utf-8")), args.output)


if __name__ == "__main__":
    main()
