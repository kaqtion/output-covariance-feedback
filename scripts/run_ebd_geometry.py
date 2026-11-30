"""Run a reproducible small smooth-network geometry validation, using CPU float64."""

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))

import torch

from ebd_credit.fields import synthetic_problem
from ebd_credit.geometry import (antisymmetric, block_norms, finite_difference_jacobian,
                                 frobenius_probe, jacobian)
from ebd_credit.reference import verify_reference


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def relative(a, b):
    return (torch.linalg.vector_norm(a-b)/(torch.linalg.vector_norm(b)+1e-15)).detach().item()


def run(output, *, source_scaling=False):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    started = time.perf_counter()
    source_paths = sorted((ROOT/"src"/"ebd_credit").glob("*.py")) + [Path(__file__).resolve(), ROOT/"tests/test_ebd_credit.py"]
    archived = []
    for path in source_paths:
        target = output/"source"/path.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
        archived.append({"path":path.relative_to(ROOT).as_posix(), "sha256":hashlib.sha256(target.read_bytes()).hexdigest()})
    manifest = {"status":"running", "started_utc":datetime.now(timezone.utc).isoformat(),
                "experiment":"conditional smooth EBD core geometry validation", "source":archived,
                "reference":verify_reference(), "source_scaling":source_scaling,
                "dtype":"float64", "device":"cpu", "torch":torch.__version__,
                "seeds":[7,11,19], "alphas":[0., .25, .5, .75, 1.], "widths":[2,3,2,2],
                "batch_size":5, "history_decay":.8, "finite_difference_step":1e-5,
                "training_steps":0, "assessment_evaluated":False, "official_test_evaluated":False}
    dump(output/"manifest.json", manifest)
    records, checks = [], []
    for seed in manifest["seeds"]:
        model, theta = synthetic_problem(seed, source_scaling=source_scaling)
        local, omitted = model.inner_decomposition(theta)
        j0, j1 = jacobian(model.local, theta), jacobian(model.exact, theta)
        jd = jacobian(lambda p: model.exact(p)-model.local(p), theta)
        a0, a1, ad = map(antisymmetric, (j0, j1, jd))
        ac = antisymmetric(jacobian(model.conservative, theta))
        task = model.forward(theta)[-1]
        task_gradient = torch.autograd.grad(task, theta)[0]
        check = {"seed":seed, "local_oracle_error":relative(model.local(theta), local),
                 "decomposition_error":relative(model.exact(theta), local+omitted),
                 "antisymmetric_decomposition_error":relative(a0, a1-ad),
                 "conservative_antisymmetric_norm":float(ac.norm()),
                 "squared_norm_identity_absolute_error":float(abs(a0.square().sum()-(a1.square().sum()+ad.square().sum()-2*(a1*ad).sum()))),
                 "exact_own_diagonal_block_max_norm":max(float(a1[b.index,b.index].norm()) for b in model.blocks),
                 "omitted_antisymmetric_norm":float(ad.norm()), "interference_inner_product":float((a1*ad).sum()),
                 "blocks_local":block_norms(a0, model.blocks), "blocks_exact":block_norms(a1, model.blocks),
                 "probes":{}}
        matrices = {"j_local":j0, "j_exact":j1, "j_omitted":jd, "a_conservative":ac}
        for alpha in manifest["alphas"]:
            field = lambda p: model.field(p, alpha)
            value = field(theta).detach()
            j = jacobian(field, theta)
            a = antisymmetric(j)
            fd = finite_difference_jacobian(field, theta)
            fd_error = relative(j, fd)
            if fd_error > 1e-7:
                raise AssertionError(f"Outer derivative verification failed: {seed}, {alpha}, {fd_error}")
            cosine = float(torch.dot(value, task_gradient)/(value.norm()*task_gradient.norm()))
            records.append({"seed":seed, "alpha":alpha, "field_norm":float(value.norm()),
                            "jacobian_norm":float(j.norm()), "antisymmetric_norm":float(a.norm()),
                            "antisymmetric_relative_norm":float(a.norm()/j.norm()),
                            "task_gradient_cosine":cosine, "finite_difference_relative_error":fd_error,
                            "affine_antisymmetric_error":relative(a, a1+(alpha-1)*ad)})
            if alpha in (0., 1.):
                probe = frobenius_probe(field, theta, draws=128, seed=1000+seed)
                probe["dense_squared_frobenius"] = float(a.square().sum())
                check["probes"][str(alpha)] = probe
        if max(check["local_oracle_error"], check["decomposition_error"], check["antisymmetric_decomposition_error"], check["conservative_antisymmetric_norm"]) > 1e-10:
            raise AssertionError("Core geometry check failed")
        checks.append(check)
        torch.save({"theta":theta.detach(), "x":model.x, "y":model.y, "histories":model.histories,
                    "widths":model.widths, "decay":model.decay, "source_scaling":source_scaling,
                    "matrices":matrices}, output/f"seed_{seed}.pt")
    with (output/"geometry.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    dump(output/"checks.json", checks)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figure, axes = plt.subplots(1, 2, figsize=(10, 3.5), constrained_layout=True)
    for seed in manifest["seeds"]:
        rows = [r for r in records if r["seed"] == seed]
        axes[0].plot([r["alpha"] for r in rows], [r["antisymmetric_norm"] for r in rows], marker="o", label=f"seed {seed}")
        axes[1].plot([r["alpha"] for r in rows], [r["task_gradient_cosine"] for r in rows], marker="o")
    axes[0].set(ylabel="Antisymmetric Jacobian norm", xlabel="Restoration fraction")
    axes[1].set(ylabel="Cosine with task gradient", xlabel="Restoration fraction")
    axes[0].legend()
    figure.suptitle("Synthetic smooth networks; fixed histories; no training")
    figure.savefig(output/"geometry.svg")
    plt.close(figure)
    manifest.update(status="complete", runtime_seconds=time.perf_counter()-started, records=len(records),
                    max_finite_difference_relative_error=max(r["finite_difference_relative_error"] for r in records),
                    max_conservative_antisymmetric_norm=max(c["conservative_antisymmetric_norm"] for c in checks))
    manifest["artifacts"] = {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(output.iterdir())
                             if p.is_file() and p.name != "manifest.json"}
    dump(output/"manifest.json", manifest)
    print(json.dumps({k:manifest[k] for k in ("status","records","runtime_seconds","max_finite_difference_relative_error","max_conservative_antisymmetric_norm")}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--source-scaling", action="store_true")
    options = parser.parse_args()
    run(options.output, source_scaling=options.source_scaling)
