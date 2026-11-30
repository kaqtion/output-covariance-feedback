"""Descriptive analyses for the OCF stability study, alongside its declared selection.

Reads a completed, audited validation-split screen and its selection.json, prints Markdown tables and writes
<run>/analysis.json. Nothing here changes the declared selection. It reports:
- per-cell scoring-half gains for fixed and early-stopped recipes, with early-stopping epochs;
- mean scoring-half accuracy by epoch for each arm;
- failed cells with their scoring-half curves and final health;
- health trajectories (never-active units, weight-norm ratios) for each arm;
- conv2 norm growth in failed versus other cells of the uncapped all-layer arms;
- norm-cap projection counts;
- trajectory alignment, skipping stored cosines outside [-1, 1].
"""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HEALTH_EPOCHS = (0, 2, 4, 10, 20)


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def scoring(record, epoch):
    return 100 * record["curve"][str(epoch)]["halves"]["scoring"]["accuracy"]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", type=Path, nargs="?", default=ROOT / "runs/ocf_stability")
    run = parser.parse_args().run
    protocol, audit, selection = load(run / "protocol.json"), load(run / "audit.json"), load(run / "selection.json")
    if not audit["passed"] or audit["failed_arms"]:
        raise ValueError("Analyze only an audited screen with no failed arms")
    rule = protocol["selection"]
    reference, candidates, tolerance = rule["reference"], rule["candidates"], rule["failure_tolerance_points"]
    final = {arm["name"]: arm.get("epochs", protocol["epochs"]) for arm in protocol["arms"]}
    cells, epochs = selection["cells"], protocol["evaluation_epochs"]
    records = {(c, n): load(run / "cells" / c / f"{n}.json") for c in cells for n in [reference, *candidates]}
    recipes = {(r["arm"], r["early_stopping"]): r for r in selection["recipes"]}
    result = {}

    print(f"## Per-cell scoring-half gains (points; * marks gain below -{tolerance}; early-stopping epoch in brackets)")
    print("| Cell | Head-only | " + " | ".join(f"{n} fixed | {n} early" for n in candidates) + " |")
    print("| --- | ---: |" + " ---: | ---: |" * len(candidates))
    per_cell = {}
    for c in cells:
        head = scoring(records[c, reference], final[reference])
        row, per_cell[c] = [], dict(head_only_scoring=head)
        for name in candidates:
            fixed, early = recipes[name, False]["gains"][c], recipes[name, True]["gains"][c]
            stop = recipes[name, True]["epochs"][c]
            per_cell[c][name] = dict(fixed=fixed, early_stopped=early, stopping_epoch=stop)
            row += [f"{fixed:+.2f}{'*' if fixed < -tolerance else ''}", f"{early:+.2f}{'*' if early < -tolerance else ''} ({stop})"]
        print(f"| {c} | {head:.2f} | " + " | ".join(row) + " |")
    result["per_cell"] = per_cell

    print("\n## Mean scoring-half accuracy by epoch")
    print("| Arm | " + " | ".join(f"e{e}" for e in epochs) + " |")
    print("| --- |" + " ---: |" * len(epochs))
    curves = {}
    for name in [reference, *candidates]:
        curves[name] = {e: float(np.mean([scoring(records[c, name], e) for c in cells])) for e in epochs if e <= final[name]}
        print(f"| {name} | " + " | ".join(f"{curves[name][e]:.2f}" if e in curves[name] else "-" for e in epochs) + " |")
    result["mean_scoring_curves"] = curves

    print("\n## Early-stopping epochs chosen (count of cells)")
    stopping = {name: dict(sorted(Counter(recipes[name, True]["epochs"].values()).items())) for name in candidates}
    for name, counts in stopping.items():
        print(f"- {name}: " + ", ".join(f"e{e} x{k}" for e, k in counts.items()))
    result["stopping_epochs"] = stopping

    print("\n## Failed cells (fixed and early-stopped recipes)")
    failures = {}
    for (name, early), recipe in recipes.items():
        for c in recipe["failed_cells"]:
            record, health = records[c, name], records[c, name]["health"][str(final[name])]
            entry = dict(gain=recipe["gains"][c], stopping_epoch=recipe["epochs"][c] if early else None,
                         scoring_curve={e: scoring(record, e) for e in epochs if e <= final[name]},
                         head_only_scoring=scoring(records[c, reference], final[reference]),
                         final_health=dict(conv2_norm_ratio=health["weights"]["conv2"]["norm_ratio"], fc3_norm_ratio=health["weights"]["fc3"]["norm_ratio"],
                                           conv3_never_active=health["never_active_units"]["conv3"], fc3_never_active=health["never_active_units"]["fc3"]))
            failures[f"{name}{' early-stopped' if early else ''} {c}"] = entry
            print(f"- {name}{' early-stopped' if early else ''}, {c}: gain {entry['gain']:+.2f}"
                  + (f" (stopped at e{entry['stopping_epoch']})" if early else "") + f"; head-only {entry['head_only_scoring']:.2f}; scoring curve "
                  + " ".join(f"e{e}:{v:.1f}" for e, v in entry["scoring_curve"].items())
                  + f"; final conv2 norm {entry['final_health']['conv2_norm_ratio']:.2f}, conv3 never-active {entry['final_health']['conv3_never_active']:.3f}, "
                  f"fc3 never-active {entry['final_health']['fc3_never_active']:.3f}")
    result["failed_cells"] = failures

    print("\n## Health (mean over cells; validation images)")
    print("| Arm | Measure | " + " | ".join(f"e{e}" for e in HEALTH_EPOCHS) + " |")
    print("| --- | --- |" + " ---: |" * len(HEALTH_EPOCHS))
    health = {}
    measures = {"fc3 never active": lambda h: h["never_active_units"]["fc3"], "conv3 never active": lambda h: h["never_active_units"]["conv3"],
                "conv2 norm ratio": lambda h: h["weights"]["conv2"]["norm_ratio"], "fc3 norm ratio": lambda h: h["weights"]["fc3"]["norm_ratio"]}
    for name in candidates:
        health[name] = {}
        for label, value in measures.items():
            health[name][label] = {e: float(np.mean([value(records[c, name]["health"][str(e)]) for c in cells])) for e in HEALTH_EPOCHS}
            print(f"| {name} | {label} | " + " | ".join(f"{health[name][label][e]:.3f}" for e in HEALTH_EPOCHS) + " |")
    result["health_means"] = health

    print("\n## Final conv2 norm ratio: failed versus other cells (fixed recipes, uncapped all-layer arms)")
    growth = {}
    for name in candidates:
        arm = next(a for a in protocol["arms"] if a["name"] == name)
        if "norm_cap" in arm or arm.get("frozen_layers"):
            continue
        failed = set(recipes[name, False]["failed_cells"])
        ratios = {c: records[c, name]["health"][str(final[name])]["weights"]["conv2"]["norm_ratio"] for c in cells}
        others = [v for c, v in ratios.items() if c not in failed]
        growth[name] = dict(failed={c: ratios[c] for c in failed}, others_mean=float(np.mean(others)), others_max=float(np.max(others)))
        print(f"- {name}: failed " + (", ".join(f"{c} {v:.2f}" for c, v in growth[name]["failed"].items()) or "none")
              + f"; others mean {growth[name]['others_mean']:.2f}, max {growth[name]['others_max']:.2f}")
    result["conv2_norm_growth"] = growth

    print("\n## Norm-cap projections")
    caps = {}
    for arm in protocol["arms"]:
        if "norm_cap" in arm:
            total = final[arm["name"]] * records[cells[0], arm["name"]]["steps_per_epoch"]
            counts = {c: records[c, arm["name"]]["norm_cap_projections"] for c in cells}
            for layer in arm["norm_cap"]:
                values = [counts[c][layer] for c in cells]
                caps[f"{arm['name']}/{layer}"] = dict(steps=total, mean=float(np.mean(values)), min=int(min(values)), max=int(max(values)),
                                                     mean_fraction_of_steps=float(np.mean(values)) / total)
                print(f"- {arm['name']} {layer}: projected on {np.mean(values):.0f} of {total} steps on average (min {min(values)}, max {max(values)})")
    result["norm_cap_projections"] = caps

    print("\n## Trajectory alignment (mean cosine with the task gradient)")
    alignment, skipped = {}, {}
    for name in candidates:
        table = {}
        for e in map(str, protocol["trajectory_alignment_epochs"]):
            entries = [records[c, name]["trajectory_alignment"].get(e) for c in cells]
            if not all(entries):
                continue
            table[e] = {}
            for layer in entries[0]:
                values = [x[layer] for x in entries]
                valid = [v for v in values if np.isfinite(v) and abs(v) <= 1 + 1e-6]
                table[e][layer] = float(np.mean(valid)) if valid else None
                if len(valid) < len(values):
                    skipped[f"{name}/e{e}/{layer}"] = len(values) - len(valid)
        alignment[name] = table
        print(f"- {name}: " + "; ".join(f"e{e} " + " ".join(f"{layer} {v:+.2f}" for layer, v in row.items() if v is not None) for e, row in table.items()))
    print(f"Skipped cosines outside [-1, 1]: {skipped or 'none'}")
    result.update(trajectory_alignment=alignment, skipped_cosines=skipped)
    (run / "analysis.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
