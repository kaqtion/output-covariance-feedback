"""Apply the declared OCF stability-study selection to a completed, audited validation-split screen.

Each candidate arm yields two recipes, scored on the validation scoring half and paired by cell against the reference
(head-only at its final epoch):
- fixed: the arm's final epoch;
- early-stopped: the declared stopping epoch with the highest stopping-half accuracy (earliest on ties).
A cell fails when a recipe's scoring-half accuracy is below the reference's by more than the declared failure tolerance,
which must match its hashed estimate. A recipe is eligible when its arm had no non-finite run, it has at most the
declared number of failures, and its mean gain reaches the declared minimum. The eligible recipe with the highest mean
gain is selected; recipes within the declared tie margin of it are ordered by fewer failures, then fixed before
early-stopped, then listed candidate order. Failures and mean gains are also reported per backbone, and health measures
descriptively. The selected recipe's gain is optimistic after screening several recipes on one scoring half, so it is
not carried forward. Writes <run>/selection.json once and refuses to overwrite it.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HEALTH = (("conv2", "norm_ratio"), ("conv3", "never_active"), ("fc3", "never_active"), ("fc3", "norm_ratio"))


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def summarize(values):
    values = np.asarray(list(values), dtype=float)
    return dict(mean=float(values.mean()), sd=float(values.std(ddof=1)) if len(values) > 1 else None, median=float(np.median(values)),
                p10=float(np.percentile(values, 10)), min=float(values.min()), max=float(values.max()), n=int(len(values)))


def half_accuracy(record, epoch, half):
    return record["curve"][str(epoch)]["halves"][half]["accuracy"]


def health_value(record, epoch, layer, metric):
    entry = record["health"][str(epoch)]
    return entry["never_active_units"][layer] if metric == "never_active" else entry["weights"][layer]["norm_ratio"]


def backbone(cell):
    return cell.rsplit("_pc", 1)[0]


def select(run, *, write=True):
    run = Path(run)
    path = run / "selection.json"
    if write and path.exists():
        raise FileExistsError(f"{path} exists; the declared selection runs once")
    protocol, manifest, audit = load(run / "protocol.json"), load(run / "manifest.json"), load(run / "audit.json")
    if manifest["status"] != "completed" or not audit["passed"] or manifest.get("evaluation_partition") != "validation":
        raise ValueError("Selection needs a completed, audited screen evaluated on a validation split")
    rule = protocol["selection"]
    tolerance, source = rule["failure_tolerance_points"], rule["failure_tolerance_source"]
    source_path = ROOT / source["path"]
    if hashlib.sha256(source_path.read_bytes()).hexdigest() != source["sha256"] or load(source_path)["failure_tolerance_points"] != tolerance:
        raise ValueError("The failure tolerance does not match its hashed estimate")
    final = {arm["name"]: arm.get("epochs", protocol["epochs"]) for arm in protocol["arms"]}
    names = [rule["reference"], *rule["candidates"]]
    if any(e not in protocol["evaluation_epochs"] or e > final[name] for name in rule["candidates"] for e in rule["stopping_epochs"]):
        raise ValueError("Stopping epochs must be evaluated epochs within every candidate's horizon")
    directories = [p for p in (run / "cells").iterdir() if p.is_dir()]
    cells = sorted(p.name for p in directories if all((p / f"{n}.json").exists() for n in names))
    if len(cells) != len(directories) or len(cells) != len(protocol["backbones"]) * len(protocol["subset_per_class"]) * len(protocol["target_seeds"]):
        raise ValueError("Every cell needs the reference and all candidate records")
    records = {(c, n): load(run / "cells" / c / f"{n}.json") for c in cells for n in names}
    if any(records[c, rule["reference"]]["status"] != "completed" for c in cells):
        raise ValueError("The reference arm failed in some cell")
    reference = {c: half_accuracy(records[c, rule["reference"]], final[rule["reference"]], "scoring") for c in cells}
    backbones = sorted({backbone(c) for c in cells})

    recipes = []
    for order, name in enumerate(rule["candidates"]):
        completed = all(records[c, name]["status"] == "completed" for c in cells)
        for early in (False, True):
            recipe = dict(arm=name, early_stopping=early, order=order, completed=completed, eligible=False,
                          ineligible_because=[] if completed else ["non-finite run"])
            if completed:
                epochs = {c: max(rule["stopping_epochs"], key=lambda e: (half_accuracy(records[c, name], e, "stopping"), -e)) if early else final[name]
                          for c in cells}
                gains = {c: 100 * (half_accuracy(records[c, name], epochs[c], "scoring") - reference[c]) for c in cells}
                failed = [c for c in cells if gains[c] < -tolerance]
                recipe.update(epochs=epochs, gains=gains, gain=summarize(gains.values()), failures=len(failed), failed_cells=failed,
                              failures_by_backbone={b: sum(backbone(c) == b for c in failed) for b in backbones},
                              mean_gain_by_backbone={b: float(np.mean([gains[c] for c in cells if backbone(c) == b])) for b in backbones})
                if len(failed) > rule["max_failures"]:
                    recipe["ineligible_because"].append("failures above the cap")
                if recipe["gain"]["mean"] < rule["min_mean_gain_points"]:
                    recipe["ineligible_because"].append("mean gain below the minimum")
                recipe["eligible"] = not recipe["ineligible_because"]
            recipes.append(recipe)
    eligible = [r for r in recipes if r["eligible"]]
    selected = None
    if eligible:
        best = max(r["gain"]["mean"] for r in eligible)
        winner = min((r for r in eligible if r["gain"]["mean"] >= best - rule["tie_points"]),
                     key=lambda r: (r["failures"], r["early_stopping"], r["order"]))
        selected = dict({k: winner[k] for k in ("arm", "early_stopping", "failures", "failures_by_backbone", "gain")},
                        gain_is_selection_biased=True, stage3_reestimation=rule.get("stage3_reestimation"))

    control, contrasts = rule["candidates"][0], {}
    for recipe in recipes:
        base = next(r for r in recipes if r["arm"] == control and r["early_stopping"] == recipe["early_stopping"])
        if recipe["arm"] != control and recipe["completed"] and base["completed"]:
            differences = [recipe["gains"][c] - base["gains"][c] for c in cells]
            label = f"{recipe['arm']}{' early-stopped' if recipe['early_stopping'] else ''} - {control}"
            contrasts[label] = dict(summarize(differences), positive=int(sum(d > 0 for d in differences)))

    health = {}
    for name in rule["candidates"]:
        if all(records[c, name]["status"] == "completed" for c in cells):
            fixed = next(r for r in recipes if r["arm"] == name and not r["early_stopping"])
            health[name] = {str(e): {f"{layer}_{metric}": summarize(health_value(records[c, name], e, layer, metric) for c in cells)
                                     for layer, metric in HEALTH}
                            for e in protocol["evaluation_epochs"] if e <= final[name]}
            health[name]["failed_cells_at_final_epoch"] = {c: {f"{layer}_{metric}": health_value(records[c, name], final[name], layer, metric)
                                                               for layer, metric in HEALTH} for c in fixed["failed_cells"]}

    result = dict(run=str(run), rule=rule, cells=cells, reference_scoring_accuracy=summarize(100 * v for v in reference.values()),
                  selected=selected, recipes=recipes, contrasts_with_control=contrasts, health=health)
    if write:
        path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", type=Path)
    parser.add_argument("--dry-run", action="store_true", help="print without writing selection.json")
    args = parser.parse_args()
    result = select(args.run, write=not args.dry_run)
    rule = result["rule"]
    print(f"Reference ({rule['reference']}) scoring-half accuracy: {result['reference_scoring_accuracy']['mean']:.2f}% | "
          f"failure: below reference by more than {rule['failure_tolerance_points']:.1f} points | minimum mean gain {rule['min_mean_gain_points']:+.1f}")
    print("| Recipe | Mean gain +/- sd | Median | 10th pct | Min | Failures | Failures by backbone | Eligible |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |")
    for r in result["recipes"]:
        label = f"{r['arm']}{' early-stopped' if r['early_stopping'] else ''}"
        if not r["completed"]:
            print(f"| {label} | | | | | | | no: non-finite run |")
            continue
        g = r["gain"]
        by_backbone = ", ".join(f"{b} {n}" for b, n in r["failures_by_backbone"].items())
        verdict = "yes" if r["eligible"] else "no: " + "; ".join(r["ineligible_because"])
        print(f"| {label} | {g['mean']:+.2f} +/- {g['sd'] or 0:.2f} | {g['median']:+.2f} | {g['p10']:+.2f} | {g['min']:+.2f} | "
              f"{r['failures']}/{g['n']} | {by_backbone} | {verdict} |")
    selected = result["selected"]
    print("Selected:", "none (no eligible recipe)" if selected is None else
          f"{selected['arm']}{' early-stopped' if selected['early_stopping'] else ''} (mean gain {selected['gain']['mean']:+.2f}, "
          f"selection-biased; re-estimated in stage 3)")
    print("| Arm, final epoch (mean over cells) | " + " | ".join(f"{layer} {metric}" for layer, metric in HEALTH) + " |")
    print("| --- |" + " ---: |" * len(HEALTH))
    for name, table in result["health"].items():
        last = str(max(int(e) for e in table if e.isdigit()))
        print(f"| {name} | " + " | ".join(f"{table[last][f'{layer}_{metric}']['mean']:.3f}" for layer, metric in HEALTH) + " |")


if __name__ == "__main__":
    main()
