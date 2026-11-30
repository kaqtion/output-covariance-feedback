"""Estimate the OCF stability study's failure tolerance from stage-2B development scores.

A stability-study cell fails when a recipe's scoring-half accuracy is below head-only's by more than a tolerance, which
must exceed what evaluation sampling alone produces. For each stage-2B BP-backbone cell and hidden-layer arm, this
script measures the standard error of the paired accuracy difference (arm minus head-only) on a class-stratified half
of 2,500 images, the size of the stability study's scoring half:
- analytically, from the within-class variance of per-example paired correctness;
- empirically, from random class-stratified halvings of the 5,000 development images.
The tolerance is twice the largest OCF-minus-head-only standard error over the cells where stage-2B OCF finished above
head-only, rounded up to 0.1 point. The script also reports how often the failure cap would rule out a recipe under
assumed true gains. It reads saved scores only and writes configs/transfer/ocf_stability_failure_tolerance.json once.
"""

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path

import numpy as np

from ebd_credit.data import ProtectedCIFAR, file_hash, private_seed

ROOT = Path(__file__).resolve().parents[1]
ARMS = ("ocf_locked", "bp_locked", "jacfb_preconditioned_locked")
HALF_PER_CLASS, STUDY_CELLS, MAX_FAILURES, SPLITS = 250, 27, 1, 2000
STAGE2B_COLLAPSE_GAIN, STAGE2B_FAILURE_RATE = -21.82, 1 / 9


def normal_cdf(x):
    return .5 * (1 + math.erf(x / math.sqrt(2)))


def ruled_out(p, cells=STUDY_CELLS, cap=MAX_FAILURES):
    """Probability of more than ``cap`` failures among independent cells with per-cell failure probability ``p``."""
    return 1 - sum(math.comb(cells, k) * p**k * (1 - p)**(cells - k) for k in range(cap + 1))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, default=ROOT / "runs/ocf_stage2b")
    parser.add_argument("--output", type=Path, default=ROOT / "configs/transfer/ocf_stability_failure_tolerance.json")
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"{args.output} exists; the tolerance is estimated once")
    if not json.loads((args.run / "audit.json").read_text(encoding="utf-8"))["passed"]:
        raise ValueError("The stage-2B audit did not pass")
    data = ProtectedCIFAR.official_train(args.data_root, "cifar10")
    labels = data.labels[data.splits["development"]]
    classes = [np.flatnonzero(labels == k) for k in range(10)]
    if any(len(members) != 2 * HALF_PER_CLASS for members in classes):
        raise ValueError("Expected 500 development images per class")
    generator = np.random.default_rng(private_seed("ocf-stability-failure-tolerance"))
    halves = np.zeros((SPLITS, len(labels)), dtype=bool)
    for r in range(SPLITS):
        for members in classes:
            halves[r, generator.permutation(members)[:HALF_PER_CLASS]] = True
    others = ~halves

    cells, inputs = [], {}
    for block in (1, 2, 3):
        for seed in (7, 8, 9):
            cell = f"bp_s{block}_pc500_t{seed}"
            correct = {}
            for arm in ("head_locked",) + ARMS:
                path = args.run / "cells" / cell / f"{arm}_scores.npz"
                inputs[path.relative_to(ROOT).as_posix()] = file_hash(path)
                with np.load(path, allow_pickle=False) as stored:
                    correct[arm] = (stored["scores"].argmax(1) == labels).astype(float)
            row = dict(cell=cell, head_accuracy=100 * correct["head_locked"].mean())
            for arm in ARMS:
                d = correct[arm] - correct["head_locked"]
                analytic = 100 * math.sqrt(sum(d[m].var(ddof=1) for m in classes) / (100 * HALF_PER_CLASS))
                gaps = (halves @ d - others @ d) / (10 * HALF_PER_CLASS)
                row[arm] = dict(accuracy=100 * correct[arm].mean(), gain=100 * d.mean(), discordant_fraction=float((d != 0).mean()),
                                analytic_se=analytic, empirical_se=float(100 * gaps.std(ddof=1) / math.sqrt(2)))
            cells.append(row)

    stable = [row for row in cells if row["ocf_locked"]["gain"] >= 0]
    largest = max(max(row["ocf_locked"]["analytic_se"], row["ocf_locked"]["empirical_se"]) for row in stable)
    tolerance = math.ceil(round(20 * largest, 9)) / 10
    summary = {}
    for arm in ARMS:
        rows = stable if arm == "ocf_locked" else cells
        summary[arm] = dict(cells=len(rows), analytic_se_mean=float(np.mean([r[arm]["analytic_se"] for r in rows])),
                            analytic_se_max=max(r[arm]["analytic_se"] for r in rows),
                            empirical_se_mean=float(np.mean([r[arm]["empirical_se"] for r in rows])),
                            empirical_se_max=max(r[arm]["empirical_se"] for r in rows),
                            discordant_fraction_mean=float(np.mean([r[arm]["discordant_fraction"] for r in rows])))
    scenarios = []
    for label, tol in (("draft: failure below zero", 0.), ("declared: failure below minus the tolerance", tolerance)):
        for gain in (0., 1., 2., 5.):
            for spread in (0., 1.):
                p = normal_cdf((-tol - gain) / math.sqrt(largest**2 + spread**2))
                scenarios.append(dict(rule=label, tolerance=tol, true_gain=gain, between_cell_sd=spread, per_cell_failure_probability=p,
                                      expected_failures=STUDY_CELLS * p, probability_ruled_out_by_cap=ruled_out(p)))
    result = dict(
        schema=1, created_utc=datetime.now(timezone.utc).isoformat(),
        purpose="failure tolerance for the OCF stability study, from stage-2B development scores",
        stage2b_run=args.run.relative_to(ROOT).as_posix(), stage2b_audit_sha256=file_hash(args.run / "audit.json"),
        development_split_sha256=data.split_sha256, inputs_sha256=inputs, half_per_class=HALF_PER_CLASS, random_splits=SPLITS,
        cells=cells, stable_ocf_cells=[row["cell"] for row in stable], summary=summary,
        largest_stable_ocf_paired_se_points=largest, failure_tolerance_points=tolerance,
        rule="twice the largest OCF-minus-head-only paired standard error (analytic or empirical) over stable stage-2B BP cells, "
             "for a class-stratified half of 2,500 images, rounded up to 0.1 point",
        operating_characteristics=scenarios,
        assumptions="per-cell normal errors with standard deviation sqrt(largest SE^2 + between-cell SD^2); cells treated as independent, "
                    "although the 27 cells share three backbones and one scoring half",
        stage2b_collapse_flagged_probability=normal_cdf((-STAGE2B_COLLAPSE_GAIN - tolerance) / largest),
        unchanged_recipe_within_cap_at_stage2b_failure_rate={"27 cells": 1 - ruled_out(STAGE2B_FAILURE_RATE),
                                                             "18 cells": 1 - ruled_out(STAGE2B_FAILURE_RATE, cells=18)})
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    print("| Cell | Head-only | OCF gain | OCF discordant | OCF SE analytic / empirical | BP SE | E[J]Sigma SE |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for row in cells:
        o = row["ocf_locked"]
        print(f"| {row['cell']} | {row['head_accuracy']:.2f} | {o['gain']:+.2f} | {o['discordant_fraction']:.3f} | {o['analytic_se']:.3f} / {o['empirical_se']:.3f} | "
              f"{row['bp_locked']['analytic_se']:.3f} | {row['jacfb_preconditioned_locked']['analytic_se']:.3f} |")
    print(f"\nLargest stable OCF paired SE: {largest:.3f} points -> failure tolerance {tolerance:.1f} points")
    print("| Rule | True gain | Between-cell SD | P(cell fails) | Expected failures | P(ruled out) |")
    print("| --- | ---: | ---: | ---: | ---: | ---: |")
    for s in scenarios:
        print(f"| {s['rule']} | {s['true_gain']:+.0f} | {s['between_cell_sd']:.0f} | {s['per_cell_failure_probability']:.4f} | "
              f"{s['expected_failures']:.2f} | {s['probability_ruled_out_by_cap']:.3f} |")
    print(f"Stage-2B collapse flagged with probability {result['stage2b_collapse_flagged_probability']:.6f}; unchanged recipe within the cap: "
          + ", ".join(f"{k} {v:.3f}" for k, v in result["unchanged_recipe_within_cap_at_stage2b_failure_rate"].items()))


if __name__ == "__main__":
    main()
