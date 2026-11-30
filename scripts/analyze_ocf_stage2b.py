"""Declared stage-2B analysis of a completed, audited transfer screen.

Implements the analysis fixed in docs/OCF_STAGE2_PROTOCOL.md and amended in docs/OCF_STAGE2B_AMENDMENT.md before launch.
Reads only the run's protocol, manifest, audit, alignment and arm records; prints Markdown tables and writes
<run>/analysis.json.

- Primary: locked OCF minus locked head-only on BP backbones, paired by cell; supported if the mean is at least
  +1.0 point and positive in at least 7 of 9 cells.
- Secondary, descriptive: OCF minus BP (no noninferiority endpoint, because the stage-2A gap was below -0.5 point);
  E[J]Sigma minus OCF; E[J] minus E[J]Sigma; OCF minus head-only on the random backbone; update-matched OCF at
  epoch 4 minus head-only at epoch 2 and minus BP at epoch 6; anchor and trajectory alignment.
- Interaction (EBD gate decision include): D_T = [L(BP->T) - L(BP->BP)] - [L(EBD->T) - L(EBD->BP)] for T in
  {native EBD, OCF}, with L the development MSE at locked epochs averaged over target seeds within a seed block.
  The accuracy version uses the penalty A(P->BP) - A(P->T); positive D means a larger penalty after BP pretraining.

Per-cell OCF trajectories, displacement and activity are descriptive; no stability threshold was declared. Medians
are descriptive additions. Mean cosines skip stored values outside [-1, 1] (numerical failures in diverged arms) and
report how many were skipped.
"""

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PRIMARY_RULE = "mean paired difference >= 1.0 point and positive in at least 7 of 9 cells"
TRAJECTORY_ARMS = ("ocf_locked", "jacfb_locked", "jacfb_preconditioned_locked")


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def summarize(values):
    values = np.asarray(list(values), dtype=float)
    return dict(mean=float(values.mean()), sd=float(values.std(ddof=1)) if len(values) > 1 else None,
                median=float(np.median(values)), min=float(values.min()), max=float(values.max()), n=int(len(values)))


def paired(label, first, second):
    """Paired differences in points between two {cell: accuracy} maps over the same cells."""
    assert first.keys() == second.keys()
    differences = {cell: 100 * (first[cell] - second[cell]) for cell in first}
    return dict(contrast=label, **summarize(differences.values()),
                positive=int(sum(d > 0 for d in differences.values())), by_cell=differences)


def text(entry, sign=True):
    mean = f"{entry['mean']:+.2f}" if sign else f"{entry['mean']:.2f}"
    return mean + ("" if entry["sd"] is None else f" +/- {entry['sd']:.2f}")


def mean_layers(entries):
    """Mean over cells of {key: {layer: value}} dictionaries."""
    return {key: {layer: float(np.mean([entry[key][layer] for entry in entries])) for layer in entries[0][key]}
            for key in entries[0]}


def mean_cosines(entries):
    """Mean over cells of {key: {layer: cosine}}, skipping values that are not finite or lie outside [-1, 1]."""
    table, skipped = {}, {}
    for key in entries[0]:
        table[key] = {}
        for layer in entries[0][key]:
            values = [entry[key][layer] for entry in entries]
            valid = [value for value in values if np.isfinite(value) and abs(value) <= 1 + 1e-6]
            table[key][layer] = float(np.mean(valid)) if valid else None
            if len(valid) < len(values):
                skipped[f"{key}/{layer}"] = len(values) - len(valid)
    return table, skipped


def print_layers(title, table):
    layers = list(next(iter(table.values())))
    print(f"\n| {title} | " + " | ".join(layers) + " |")
    print("| --- |" + " ---: |" * len(layers))
    for key, row in table.items():
        print(f"| {key} | " + " | ".join("-" if row[layer] is None else f"{row[layer]:+.3f}" for layer in layers) + " |")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", type=Path, nargs="?", default=ROOT / "runs/ocf_stage2b")
    run = parser.parse_args().run
    protocol, manifest, audit = load(run / "protocol.json"), load(run / "manifest.json"), load(run / "audit.json")
    if manifest["status"] != "completed" or not audit["passed"] or audit["failed_arms"]:
        raise ValueError("Analyze only a completed screen whose audit passed with no failed arms")
    assert protocol["primary"]["supported_if"] == PRIMARY_RULE and not protocol["noninferiority_endpoint_included"]
    assert protocol["gate_report"]["decision"] == "include"
    locked = {arm["name"]: arm.get("epochs", protocol["epochs"]) for arm in protocol["arms"]}
    checkpoint = {name: entry["stage2b_checkpoint_epoch"]
                  for name, entry in protocol["secondary_update_matched_checkpoints"]["arms"].items()}

    groups, blocks, curves, records, alignments = {}, [], {}, {}, {}
    for spec in protocol["backbones"]:
        group = "random" if spec["step"] == 0 else spec["method"]
        if group == "bp":
            blocks.append(spec["name"].split("_s")[1])
        for per_class in protocol["subset_per_class"]:
            for seed in protocol["target_seeds"]:
                cell = f"{spec['name']}_pc{per_class}_t{seed}"
                groups.setdefault(group, []).append(cell)
                if spec.get("alignment", True):
                    alignments[cell] = load(run / "cells" / cell / "alignment.json")
                for name in spec.get("arms", list(locked)):
                    records[cell, name] = load(run / "cells" / cell / f"{name}.json")
                    curves[cell, name] = {int(epoch): entry for epoch, entry in records[cell, name]["curve"].items()}

    def metric(name, cells, epoch=None, key="accuracy"):
        return {cell: curves[cell, name][locked[name] if epoch is None else epoch][key] for cell in cells}

    result = dict(run=str(run), locked_epochs=locked, update_matched_epochs=checkpoint, groups={})
    epochs = protocol["evaluation_epochs"]
    for group, cells in groups.items():
        names = [name for name in locked if (cells[0], name) in curves]
        head = metric("head_locked", cells)
        rows = {}
        print(f"\n## {group} backbones: development accuracy at locked epochs ({len(cells)} cells)")
        print("| Arm | Epoch | Accuracy mean +/- sd | Min | Max | MSE mean | Paired vs head-only (points) | Cells above |")
        print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for name in names:
            accuracy = metric(name, cells)
            rows[name] = dict(epoch=locked[name], accuracy=summarize(100 * v for v in accuracy.values()),
                              mse=summarize(metric(name, cells, key="mse").values()),
                              versus_head=None if name == "head_locked" else paired(f"{name} - head_locked", accuracy, head),
                              mean_curve={epoch: float(np.mean([100 * curves[cell, name][epoch]["accuracy"] for cell in cells]))
                                          for epoch in sorted(curves[cells[0], name])},
                              relative_displacement=mean_layers([{"d": records[c, name]["relative_displacement"]} for c in cells])["d"],
                              zero_fraction=mean_layers([{"z": records[c, name]["development_activity"]["zero_fraction"]} for c in cells])["z"],
                              mean_squared_output=summarize(records[c, name]["development_activity"]["mean_squared_output"] for c in cells))
            row = rows[name]
            versus = "- | -" if row["versus_head"] is None else f"{text(row['versus_head'])} | {row['versus_head']['positive']}/{len(cells)}"
            print(f"| {name} | {row['epoch']} | {text(row['accuracy'], sign=False)} | {row['accuracy']['min']:.2f} | "
                  f"{row['accuracy']['max']:.2f} | {row['mse']['mean']:.4f} | {versus} |")
        print("\n| Arm (mean accuracy by epoch) | " + " | ".join(f"e{e}" for e in epochs) + " |")
        print("| --- |" + " ---: |" * len(epochs))
        for name in names:
            curve = rows[name]["mean_curve"]
            print(f"| {name} | " + " | ".join(f"{curve[e]:.2f}" if e in curve else "-" for e in epochs) + " |")
        print("\n| Arm (mean over cells) | conv1 disp | conv2 disp | conv3 disp | fc3 disp | fc4 disp | conv2 zero | fc3 zero | mean sq. output |")
        print("| --- |" + " ---: |" * 8)
        for name in names:
            row = rows[name]
            displacement = row["relative_displacement"]
            print(f"| {name} | " + " | ".join(f"{displacement[layer]:.3f}" for layer in ("conv1", "conv2", "conv3", "fc3", "fc4")) +
                  f" | {row['zero_fraction']['conv2']:.3f} | {row['zero_fraction']['fc3']:.3f} | {row['mean_squared_output']['mean']:.4f} |")
        result["groups"][group] = dict(cells=cells, arms=rows)

    bp = groups["bp"]
    primary = paired("ocf_locked (epoch 20) - head_locked (epoch 10), BP backbones", metric("ocf_locked", bp), metric("head_locked", bp))
    primary["rule"] = PRIMARY_RULE
    primary["supported"] = bool(primary["mean"] >= 1.0 and primary["positive"] >= 7)
    primary["seed_block_means"] = {f"bp_s{block}": float(np.mean([primary["by_cell"][c] for c in bp if c.startswith(f"bp_s{block}_")]))
                                   for block in blocks}
    secondary = [
        paired("ocf_locked (20) - bp_locked (30), BP backbones; descriptive, no noninferiority endpoint",
               metric("ocf_locked", bp), metric("bp_locked", bp)),
        paired("jacfb_preconditioned_locked (10) - ocf_locked (20), BP backbones", metric("jacfb_preconditioned_locked", bp), metric("ocf_locked", bp)),
        paired("jacfb_locked (20) - jacfb_preconditioned_locked (10), BP backbones", metric("jacfb_locked", bp), metric("jacfb_preconditioned_locked", bp)),
        paired("ocf_locked (20) - head_locked (10), random backbone", metric("ocf_locked", groups["random"]), metric("head_locked", groups["random"])),
        paired(f"update-matched ocf_locked epoch {checkpoint['ocf_locked']} - head_locked epoch {checkpoint['head_locked']}, BP backbones",
               metric("ocf_locked", bp, checkpoint["ocf_locked"]), metric("head_locked", bp, checkpoint["head_locked"])),
        paired(f"update-matched ocf_locked epoch {checkpoint['ocf_locked']} - bp_locked epoch {checkpoint['bp_locked']}, BP backbones",
               metric("ocf_locked", bp, checkpoint["ocf_locked"]), metric("bp_locked", bp, checkpoint["bp_locked"])),
    ]
    descriptive = [
        paired("bp_locked (30) - head_locked (10), random backbone", metric("bp_locked", groups["random"]), metric("head_locked", groups["random"])),
        paired("ocf_locked (20) - head_locked (10), EBD backbones", metric("ocf_locked", groups["ebd"]), metric("head_locked", groups["ebd"])),
        paired("ocf_locked (20) - bp_locked (30), EBD backbones", metric("ocf_locked", groups["ebd"]), metric("bp_locked", groups["ebd"])),
    ]
    print("\n## Primary and declared secondary contrasts (points, paired by cell)")
    print("| Contrast | Mean +/- sd | Median | Min | Max | Positive | Per cell |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | --- |")
    for entry in [primary] + secondary + descriptive:
        print(f"| {entry['contrast']} | {text(entry)} | {entry['median']:+.2f} | {entry['min']:+.2f} | {entry['max']:+.2f} | "
              f"{entry['positive']}/{entry['n']} | " + " ".join(f"{v:+.2f}" for v in entry["by_cell"].values()) + " |")
    print(f"\nPrimary supported: {primary['supported']} (rule: {PRIMARY_RULE}); seed-block means "
          + ", ".join(f"{k} {v:+.2f}" for k, v in primary["seed_block_means"].items()))

    interaction = {}
    print("\n## Source-rule interaction D (per seed block; MSE, and accuracy penalty in points)")
    print("| Target rule | Block | L(BP->T) | L(BP->BP) | L(EBD->T) | L(EBD->BP) | D (MSE) | Penalty after BP | Penalty after EBD | D (accuracy) |")
    print("| --- | --- |" + " ---: |" * 8)
    for target in ("ebd_native_lr3e-5", "ocf_locked"):
        entries = {}
        for block in blocks:
            mse, accuracy = {}, {}
            for source in ("bp", "ebd"):
                cells = [c for c in groups[source] if c.startswith(f"{source}_s{block}_")]
                for name in (target, "bp_locked"):
                    mse[source, name] = float(np.mean(list(metric(name, cells, key="mse").values())))
                    accuracy[source, name] = float(np.mean([100 * v for v in metric(name, cells).values()]))
            penalty_bp, penalty_ebd = accuracy["bp", "bp_locked"] - accuracy["bp", target], accuracy["ebd", "bp_locked"] - accuracy["ebd", target]
            entry = dict(mse={f"{s}->{n}": v for (s, n), v in mse.items()}, accuracy={f"{s}->{n}": v for (s, n), v in accuracy.items()},
                         D_mse=(mse["bp", target] - mse["bp", "bp_locked"]) - (mse["ebd", target] - mse["ebd", "bp_locked"]),
                         accuracy_penalty_after_bp=penalty_bp, accuracy_penalty_after_ebd=penalty_ebd, D_accuracy_points=penalty_bp - penalty_ebd)
            entries[f"s{block}"] = entry
            print(f"| {target} | s{block} | {mse['bp', target]:.4f} | {mse['bp', 'bp_locked']:.4f} | {mse['ebd', target]:.4f} | "
                  f"{mse['ebd', 'bp_locked']:.4f} | {entry['D_mse']:+.4f} | {penalty_bp:+.2f} | {penalty_ebd:+.2f} | {entry['D_accuracy_points']:+.2f} |")
        interaction[target] = dict(by_seed_block=entries, D_mse=summarize(e["D_mse"] for e in entries.values()),
                                   D_accuracy_points=summarize(e["D_accuracy_points"] for e in entries.values()))
        print(f"| {target} | mean | | | | | {interaction[target]['D_mse']['mean']:+.4f} | | | {interaction[target]['D_accuracy_points']['mean']:+.2f} |")

    anchor_alignment, trajectory, skipped = {}, {}, {}
    for group in ("bp", "ebd"):
        cells = [c for c in groups[group] if c in alignments]
        cosine, skipped[f"{group}/anchor"] = mean_cosines([alignments[c]["cosine_with_task_gradient"] for c in cells])
        anchor_alignment[group] = dict(cosine_with_task_gradient=cosine,
                                       feedback_similarity=mean_layers([alignments[c]["feedback_similarity"] for c in cells]))
        print_layers(f"{group} anchor: mean cosine with task gradient", anchor_alignment[group]["cosine_with_task_gradient"])
        print_layers(f"{group} anchor: mean feedback similarity", anchor_alignment[group]["feedback_similarity"])
        trajectory[group] = {}
        for name in TRAJECTORY_ARMS:
            trajectory[group][name], skipped[f"{group}/{name}"] = mean_cosines([records[c, name]["trajectory_alignment"] for c in groups[group]])
        print_layers(f"{group} trajectory alignment (arm@epoch)",
                     {f"{name}@e{epoch}": row for name, table in trajectory[group].items() for epoch, row in table.items()})
    skipped = {key: value for key, value in skipped.items() if value}
    print(f"\nSkipped cosines outside [-1, 1]: {skipped or 'none'}")

    stability = {}
    print("\n## OCF per cell (descriptive; no stability threshold was declared)")
    print("| Cell | " + " | ".join(f"e{e}" for e in epochs if e <= locked["ocf_locked"]) +
          " | Head e10 | OCF - head | Peak - locked | conv2 disp | fc3 zero | mean sq. output | conv2 traj e10 | conv3 traj e10 |")
    print("| --- |" + " ---: |" * (len([e for e in epochs if e <= locked["ocf_locked"]]) + 8))
    for group in ("bp", "ebd", "random"):
        for cell in groups[group]:
            record = records[cell, "ocf_locked"]
            curve = {epoch: 100 * entry["accuracy"] for epoch, entry in curves[cell, "ocf_locked"].items()}
            peak = max(curve, key=curve.get)
            head_accuracy = 100 * curves[cell, "head_locked"][locked["head_locked"]]["accuracy"]
            late = record["trajectory_alignment"].get(str(10), {})
            stability[cell] = dict(curve=curve, peak_epoch=peak, peak_accuracy=curve[peak], drop_from_peak=curve[peak] - curve[locked["ocf_locked"]],
                                   minus_head=curve[locked["ocf_locked"]] - head_accuracy, relative_displacement=record["relative_displacement"],
                                   zero_fraction=record["development_activity"]["zero_fraction"],
                                   mean_squared_output=record["development_activity"]["mean_squared_output"],
                                   trajectory_alignment=record["trajectory_alignment"])
            entry = stability[cell]
            print(f"| {cell} | " + " | ".join(f"{curve[e]:.2f}" for e in epochs if e <= locked["ocf_locked"]) +
                  f" | {head_accuracy:.2f} | {entry['minus_head']:+.2f} | {entry['drop_from_peak']:.2f} | {entry['relative_displacement']['conv2']:.2f} | "
                  f"{entry['zero_fraction']['fc3']:.3f} | {entry['mean_squared_output']:.4f} | "
                  f"{late.get('conv2', float('nan')):+.2f} | {late.get('conv3', float('nan')):+.2f} |")

    result.update(primary=primary, secondary=secondary, descriptive=descriptive, interaction=interaction,
                  anchor_alignment=anchor_alignment, trajectory_alignment=trajectory, skipped_cosines=skipped, ocf_per_cell=stability,
                  audit=dict(passed=audit["passed"], arm_records=audit["arm_records"], failed_arms=audit["failed_arms"]))
    (run / "analysis.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
