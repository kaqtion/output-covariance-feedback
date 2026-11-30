"""Declared stage-3A analysis: post-selection re-estimation of the OCF stability study's selected recipe.

The development partition is not an independent holdout here: it was not used to choose among the stability
candidates, but it was used for stage-2A selection and stage-2B replication. Only the assessment partition is an
independent holdout, and nothing here reads it.

Reads a completed, audited stage-3A screen evaluated on the development partition, prints Markdown tables and writes
<run>/analysis.json once. Every rule is read from the protocol's analysis block:
- Primary: the primary recipe at its final epoch minus head-only at its final epoch, paired by cell; supported if the
  mean reaches the declared minimum and the gain is positive in at least the declared number of cells.
- Reliability: cells where each listed OCF recipe falls below head-only by more than the development failure tolerance,
  per backbone, with whether the declared cap is met. The tolerance is recomputed from the hashed stability estimate:
  twice its largest stable paired standard error for 2,500 images, rescaled to 5,000 images, rounded up to 0.1 point.
- Secondary: the secondary recipe minus head-only; the primary minus the secondary recipe with a 95% t interval across
  cells, read against the declared margin; the comparator minus the primary recipe and minus head-only.
Per-backbone means, accuracy curves and final health measures are descriptive.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import NormalDist

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EVALUATION_ROLE = ("post-selection re-estimation on the development partition, not an independent holdout "
                   "(the partition was used for stage-2A selection and stage-2B replication)")


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def t_quantile(p, df):
    """Student t quantile from the Cornish-Fisher expansion; within about 1e-3 of the exact value for df >= 5."""
    z = NormalDist().inv_cdf(p)
    return (z + (z**3 + z) / (4 * df) + (5 * z**5 + 16 * z**3 + 3 * z) / (96 * df**2)
            + (3 * z**7 + 19 * z**5 + 17 * z**3 - 15 * z) / (384 * df**3))


def development_tolerance(largest_half_se):
    """Twice a 2,500-image paired standard error rescaled to 5,000 images, rounded up to 0.1 point."""
    return math.ceil(round(20 * largest_half_se / math.sqrt(2), 9)) / 10


def interpret(lower, upper, mean, margin):
    """Declared reading of the all-layer minus fc3-only recipe difference."""
    if upper < 0:
        return "fc3-only recipe ahead"
    if lower > 0:
        return "all-layer recipe ahead by at least the margin on average" if mean >= margin else "all-layer recipe ahead, by less than the margin"
    if upper < margin:
        return "no addition of the margin or more"
    return "inconclusive"


def backbone(cell):
    return cell.rsplit("_pc", 1)[0]


def paired(first, second, cells):
    """Paired differences in points with a 95% t interval, per-backbone means and per-cell values."""
    differences = np.array([first[c] - second[c] for c in cells])
    n, mean, sd = len(differences), float(differences.mean()), float(differences.std(ddof=1))
    half = t_quantile(.975, n - 1) * sd / math.sqrt(n)
    backbones = sorted({backbone(c) for c in cells})
    return dict(mean=mean, sd=sd, median=float(np.median(differences)), min=float(differences.min()), max=float(differences.max()), n=n,
                positive=int((differences > 0).sum()), interval95=[mean - half, mean + half],
                by_backbone={b: float(np.mean([first[c] - second[c] for c in cells if backbone(c) == b])) for b in backbones},
                by_cell={c: float(first[c] - second[c]) for c in cells})


def analyze(run, *, write=True):
    run = Path(run)
    path = run / "analysis.json"
    if write and path.exists():
        raise FileExistsError(f"{path} exists; the declared analysis runs once")
    protocol, manifest, audit = load(run / "protocol.json"), load(run / "manifest.json"), load(run / "audit.json")
    if (manifest["status"] != "completed" or not audit["passed"] or audit["failed_arms"] or "validation" in protocol
            or manifest["assessment_evaluated"] or manifest["official_test_evaluated"]):
        raise ValueError("Analysis needs a completed, audited development-partition screen with no failed arms")
    rule = protocol["analysis"]
    source = rule["failure_tolerance_source"]
    estimate = ROOT / source["path"]
    if hashlib.sha256(estimate.read_bytes()).hexdigest() != source["sha256"]:
        raise ValueError("The failure tolerance source does not match its hash")
    tolerance = development_tolerance(load(estimate)["largest_stable_ocf_paired_se_points"])
    if tolerance != rule["failure_tolerance_points"]:
        raise ValueError("The declared failure tolerance does not match its recomputation")

    final = {arm["name"]: arm.get("epochs", protocol["epochs"]) for arm in protocol["arms"]}
    reference, comparator = rule["reference"], rule["comparator"]
    primary_name, secondary_name = rule["primary"]["recipe"], rule["secondary_recipe"]
    names = [reference, comparator, primary_name, secondary_name]
    cells = [f"{spec['name']}_pc{per_class}_t{seed}" for spec in protocol["backbones"]
             for per_class in protocol["subset_per_class"] for seed in protocol["target_seeds"]]
    records = {(c, n): load(run / "cells" / c / f"{n}.json") for c in cells for n in names}
    accuracy = {n: {c: 100 * records[c, n]["curve"][str(final[n])]["accuracy"] for c in cells} for n in names}
    backbones = sorted({backbone(c) for c in cells})

    primary = paired(accuracy[primary_name], accuracy[reference], cells)
    primary["supported"] = bool(primary["mean"] >= rule["primary"]["min_mean_points"] and primary["positive"] >= rule["primary"]["min_positive_cells"])
    reliability = {}
    for name in rule["reliability"]["recipes"]:
        gains = paired(accuracy[name], accuracy[reference], cells)["by_cell"]
        failed = [c for c in cells if gains[c] < -tolerance]
        reliability[name] = dict(failures=len(failed), failed_cells={c: gains[c] for c in failed},
                                 failures_by_backbone={b: sum(backbone(c) == b for c in failed) for b in backbones},
                                 meets_cap=len(failed) <= rule["reliability"]["max_failures"])
    addition = paired(accuracy[primary_name], accuracy[secondary_name], cells)
    addition["reading"] = interpret(*addition["interval95"], addition["mean"], rule["convolutional_addition"]["margin_points"])
    secondary = dict(secondary_minus_reference=paired(accuracy[secondary_name], accuracy[reference], cells),
                     primary_minus_secondary=addition,
                     comparator_minus_primary=paired(accuracy[comparator], accuracy[primary_name], cells),
                     comparator_minus_reference=paired(accuracy[comparator], accuracy[reference], cells))
    curves = {n: {str(e): float(np.mean([100 * records[c, n]["curve"][str(e)]["accuracy"] for c in cells]))
                  for e in protocol["evaluation_epochs"] if e <= final[n]} for n in names}
    health = {}
    for n in names:
        if all("health" in records[c, n] for c in cells):
            entries = [records[c, n]["health"][str(final[n])] for c in cells]
            health[n] = dict(fc3_never_active=float(np.mean([h["never_active_units"]["fc3"] for h in entries])),
                             conv3_never_active=float(np.mean([h["never_active_units"]["conv3"] for h in entries])),
                             conv2_norm_ratio=float(np.mean([h["weights"]["conv2"]["norm_ratio"] for h in entries])),
                             fc3_norm_ratio=float(np.mean([h["weights"]["fc3"]["norm_ratio"] for h in entries])))
    result = dict(run=str(run), evaluation_role=EVALUATION_ROLE, rule=rule, cells=cells, failure_tolerance_points=tolerance,
                  mean_accuracy={n: float(np.mean(list(accuracy[n].values()))) for n in names},
                  primary=primary, reliability=reliability, secondary=secondary, mean_curves=curves, final_health=health,
                  stage3b_condition_met=primary["supported"])
    if write:
        path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", type=Path, nargs="?", default=ROOT / "runs/ocf_stage3a")
    parser.add_argument("--dry-run", action="store_true", help="print without writing analysis.json")
    args = parser.parse_args()
    result = analyze(args.run, write=not args.dry_run)
    rule, p = result["rule"], result["primary"]
    print(f"Evaluation role: {result['evaluation_role']}")
    print("Mean development accuracy: " + ", ".join(f"{n} {v:.2f}%" for n, v in result["mean_accuracy"].items()))
    print(f"\nPrimary ({rule['primary']['recipe']} - {rule['reference']}): {p['mean']:+.2f} points, 95% [{p['interval95'][0]:+.2f}, {p['interval95'][1]:+.2f}], "
          f"positive {p['positive']}/{p['n']}; supported={p['supported']}")
    print(f"Reliability (failure below -{result['failure_tolerance_points']:.1f} points):")
    for name, r in result["reliability"].items():
        print(f"- {name}: {r['failures']} failures (" + ", ".join(f"{b} {k}" for b, k in r["failures_by_backbone"].items())
              + f"); meets cap of {rule['reliability']['max_failures']}: {r['meets_cap']}")
    print("\n| Contrast | Mean | 95% interval | Positive | By backbone |")
    print("| --- | ---: | ---: | ---: | --- |")
    for label, entry in [("primary", p), *result["secondary"].items()]:
        print(f"| {label} | {entry['mean']:+.2f} | [{entry['interval95'][0]:+.2f}, {entry['interval95'][1]:+.2f}] | {entry['positive']}/{entry['n']} | "
              + ", ".join(f"{b} {v:+.2f}" for b, v in entry["by_backbone"].items()) + " |")
    print(f"All-layer versus fc3-only reading: {result['secondary']['primary_minus_secondary']['reading']}")
    print(f"Stage-3B condition met: {result['stage3b_condition_met']}")


if __name__ == "__main__":
    main()
