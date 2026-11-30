"""Apply the declared stage-2A selection rules and the functional EBD-source gate, then write the locked stage-2B protocol."""

import argparse
import copy
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def completed_protocol(run):
    if load(run / "manifest.json")["status"] != "completed":
        raise ValueError(f"{run} did not complete")
    return load(run / "protocol.json")


def cells(run, family):
    return sorted(p for p in (run / "cells").iterdir()
                  if p.is_dir() and load(p / "anchor.json")["backbone"].rsplit("_s", 1)[0] == family)


def accuracy(cell, arm, epoch):
    record = load(cell / f"{arm}.json")
    if record["status"] != "completed" or str(epoch) not in record["curve"]:
        raise ValueError(f"{cell.name}/{arm} lacks a completed epoch-{epoch} evaluation")
    return 100 * record["curve"][str(epoch)]["accuracy"]


def select(run, protocol, family):
    """Highest mean accuracy over BP cells; within 0.10 point prefer lower rate, earlier epoch, listed order."""
    rules, arms, bp_cells = protocol["selection"], {a["name"]: a for a in protocol["arms"]}, cells(run, "bp")
    candidates = []
    for order, name in enumerate(rules["families"][family]):
        for epoch in rules["epochs_considered"]:
            values = [accuracy(c, name, epoch) for c in bp_cells]
            candidates.append(dict(arm=name, epoch=epoch, mean_accuracy=float(np.mean(values)), learning_rate=arms[name]["learning_rate"],
                                   order=order, cells=len(values)))
    best = max(c["mean_accuracy"] for c in candidates)
    chosen = min((c for c in candidates if best - c["mean_accuracy"] <= 0.10 + 1e-9),
                 key=lambda c: (c["learning_rate"], c["epoch"], c["order"]))
    return chosen, candidates


def evaluate_gate(run, thresholds):
    protocol, table = completed_protocol(run), {}
    for cell in (run / "cells").iterdir():
        anchor = load(cell / "anchor.json")
        family, seed = anchor["backbone"].rsplit("_s", 1)
        activity = anchor["development_activity"]
        table[(family, seed, anchor["target_seed"])] = dict(accuracy=accuracy(cell, "head_only", protocol["epochs"]),
                                                            all_zero_conv2=activity["all_zero_examples"]["conv2"],
                                                            zero_fraction_conv2=activity["zero_fraction"]["conv2"])
    keys = sorted((s, t) for f, s, t in table if f == "random")
    utility = {f: [table[(f, s, t)]["accuracy"] - table[("random", s, t)]["accuracy"] for s, t in keys] for f in ("ebd", "bp")}
    healthy = [table[("ebd", s, t)]["all_zero_conv2"] <= thresholds["max_all_zero_conv2_examples"]
               and table[("ebd", s, t)]["zero_fraction_conv2"] <= table[("random", s, t)]["zero_fraction_conv2"] + thresholds["max_conv2_zero_fraction_increase"]
               for s, t in keys]
    mean_ebd, mean_bp = float(np.mean(utility["ebd"])), float(np.mean(utility["bp"]))
    g1 = mean_ebd >= thresholds["min_mean_utility_points"] and sum(u > 0 for u in utility["ebd"]) >= thresholds["min_positive_cells"]
    g2 = mean_bp > 0 and mean_ebd >= thresholds["min_utility_ratio_to_bp"] * mean_bp
    g3 = all(healthy)
    decision = "include" if g1 and g2 and g3 else "include_weak_source" if g1 and g3 else "exclude"
    sources = {p.stem: load(p)["source_development"]["accuracy"] for p in (run / "backbones").glob("*.json")}
    return dict(decision=decision, utility_criterion=g1, relative_criterion=g2, health_criterion=g3,
                mean_ebd_utility_points=mean_ebd, mean_bp_utility_points=mean_bp, ebd_utility_by_cell=utility["ebd"],
                bp_utility_by_cell=utility["bp"], healthy_cells=int(sum(healthy)), cells=len(keys),
                source_cifar100_development_accuracy_reported_only=sources, thresholds=thresholds)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage2a", type=Path, default=ROOT / "runs/ocf_stage2a")
    parser.add_argument("--gate", type=Path, default=ROOT / "runs/ocf_stage2_gate")
    parser.add_argument("--design", type=Path, default=ROOT / "configs/transfer/ocf_stage2b_design.json")
    parser.add_argument("--output", type=Path, default=ROOT / "configs/transfer/ocf_stage2b.json")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite locked protocol {args.output}")
    stage2a, design = completed_protocol(args.stage2a), load(args.design)
    arms_2a = {a["name"]: a for a in stage2a["arms"]}
    locked, report = [], {}
    for family in design["locked_families"]:
        chosen, candidates = select(args.stage2a, stage2a, family)
        arm = copy.deepcopy(arms_2a[chosen["arm"]])
        arm.update(name=f"{family}_locked", epochs=chosen["epoch"])
        locked.append(arm)
        report[family] = dict(selected=chosen, candidates=candidates)
    locked += [copy.deepcopy(c) for c in stage2a["selection"]["failure_controls"]]
    bp_cells = cells(args.stage2a, "bp")
    ocf, bp = report["ocf"]["selected"], report["bp"]["selected"]
    gap = [accuracy(c, ocf["arm"], ocf["epoch"]) - accuracy(c, bp["arm"], bp["epoch"]) for c in bp_cells]
    noninferiority = float(np.mean(gap)) >= design["noninferiority"]["min_selected_ocf_minus_bp_points"]
    gate = evaluate_gate(args.gate, design["gate"])
    horizon = max(a["epochs"] for a in locked)
    names = {a["name"] for a in locked}
    random_arms = [f"{family}_locked" for family in design["random_backbone_families"] if f"{family}_locked" in names]
    backbones = list(design["backbones"]["bp"]) + (list(design["backbones"]["ebd"]) if gate["decision"] != "exclude" else [])
    backbones += [dict(spec, arms=random_arms, alignment=False) for spec in design["backbones"]["random"]]
    protocol = {key: copy.deepcopy(value) for key, value in design.items()
                if key not in ("backbones", "locked_families", "random_backbone_families", "evaluation_epochs_base", "trajectory_alignment_epochs_base", "noninferiority")}
    protocol.update(backbones=backbones, epochs=horizon, arms=locked,
                    evaluation_epochs=sorted({0, horizon} | {e for e in design["evaluation_epochs_base"] if e <= horizon} | {a["epochs"] for a in locked}),
                    trajectory_alignment_epochs=[e for e in design["trajectory_alignment_epochs_base"] if e <= horizon],
                    selection_report=report, selected_ocf_minus_bp_points=float(np.mean(gap)), noninferiority_endpoint_included=noninferiority,
                    noninferiority_margin_points=design["noninferiority"]["margin_points"], gate_report=gate,
                    status="locked mechanically from stage 2A and the gate screen before any stage-2B run")
    args.output.write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(dict(locked={a["name"]: (a["rule"], a["learning_rate"], a["epochs"]) for a in locked}, gate=gate["decision"],
                          selected_ocf_minus_bp_points=round(float(np.mean(gap)), 2), noninferiority_endpoint_included=noninferiority), indent=2))


if __name__ == "__main__":
    main()
