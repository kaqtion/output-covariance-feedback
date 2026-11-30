"""Declared analysis of stage 3B: the single comparison on the protected CIFAR-10 assessment partition.

Claims tested (docs/OCF_CLAIMS_AND_THEORY.md; claim 1 is not retested):
- Claim 2, fc3-only OCF and fc3-only BP are practically equivalent once each is tuned. H2: fc3-only OCF minus fc3-only
  BP is equivalent within the declared margin if its 90% t interval lies strictly inside (-margin, +margin), the two
  one-sided tests at 5%.
- Claim 3, the equivalence does not extend to the convolutional layers. H3a: full BP minus fc3-only BP, supported if its
  95% t interval lies above zero. H3b: that BP layer effect minus OCF's (all-layer OCF minus fc3-only OCF), supported if
  its 95% t interval lies above zero. Claim 3 is supported when H3a and H3b both are. H3c is a reading, not a condition:
  all-layer OCF minus fc3-only OCF against the benefit margin.
Scores are assessment accuracy in points for the model each run retained at its stopped epoch: the declared stopping
epoch with the highest validation accuracy, earliest on ties. The script recomputes that epoch from the stored validation
curve and refuses a mismatch. A run with no finite model at any stopping epoch scores the declared chance accuracy.
Contrasts are paired by cell and reported with per-backbone means. Descriptive only: gains over head-only, full BP minus
all-layer OCF, failures (assessment accuracy more than the declared tolerance below head-only in the same cell), stopped
epochs and health at the stopped epoch. Writes <run>/analysis.json once.
"""

import argparse
import importlib.util
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def module(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


STAGE3A, FOLLOWUP = module("analyze_ocf_stage3a"), module("analyze_fc3_bp_followup")
ROLES = ("head", "fc3_bp", "fc3_ocf", "full_bp", "full_ocf")
LABELS = dict(head="head-only", fc3_bp="fc3-only BP", fc3_ocf="fc3-only OCF", full_bp="full BP", full_ocf="all-layer OCF")
HEALTH = ("fc3_never_active", "fc3_norm_ratio", "conv2_norm_ratio")


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def stopped_epoch(record, epochs):
    """The stopping epoch with the highest validation accuracy (earliest on ties), or None without a finite model."""
    finite = [e for e in epochs if str(e) in record["curve"] and math.isfinite(record["curve"][str(e)]["accuracy"])]
    return max(finite, key=lambda e: (record["curve"][str(e)]["accuracy"], -e)) if finite else None


def with_intervals(first, second, cells):
    """Paired differences in points with 95% and 90% t intervals."""
    result = STAGE3A.paired(first, second, cells)
    half = STAGE3A.t_quantile(.95, result["n"] - 1) * result["sd"] / math.sqrt(result["n"])
    result["interval90"] = [result["mean"] - half, result["mean"] + half]
    return result


def direction(result, first, second):
    lower, upper = result["interval95"]
    return f"{first} ahead" if lower > 0 else f"{second} ahead" if upper < 0 else "no difference shown"


def equivalence_reading(result, margin, first, second):
    """Equivalent if the 90% interval lies inside the margin; otherwise the direction of the 95% interval, if any."""
    lower, upper = result["interval90"]
    if -margin < lower and upper < margin:
        return f"equivalent within {margin:g} points"
    shown = direction(result, first, second)
    return "equivalence not shown" if shown == "no difference shown" else shown


def analyze(run, *, write=True):
    run = Path(run)
    path = run / "analysis.json"
    if write and path.exists():
        raise FileExistsError(f"{path} exists; the declared analysis runs once")
    protocol, manifest, audit = load(run / "protocol.json"), load(run / "manifest.json"), load(run / "audit.json")
    if (manifest["status"] != "completed" or manifest.get("assessment_evaluated") is not True or manifest.get("official_test_evaluated") is not False
            or manifest.get("development_evaluated") is not False or audit.get("passed") is not True or audit.get("assessment_unlock_verified") is not True):
        raise ValueError(f"{run} is not a completed, audited stage-3B run with a verified assessment unlock")
    rule = protocol["analysis"]
    arms, names = {arm["name"]: arm for arm in protocol["arms"]}, rule["arms"]
    if set(names) != set(ROLES) or any(names[role] not in arms for role in ROLES) or len(set(names.values())) != len(ROLES):
        raise ValueError("The analysis must map each declared role to its own protocol arm")
    cells = [f"{spec['name']}_pc{per_class}_t{seed}" for spec in protocol["backbones"]
             for per_class in protocol["subset_per_class"] for seed in protocol["target_seeds"]]
    if audit.get("assessment_evaluations") != len(cells) * len(ROLES):
        raise ValueError("The audit must count exactly one assessment evaluation per run")
    chance, tolerance, first = rule["chance_accuracy_points"], rule["failure_tolerance_points"], rule["first_stopping_epoch"]
    scores, stops, health = ({role: {} for role in ROLES} for _ in range(3))
    horizons = {role: arms[names[role]].get("epochs", protocol["epochs"]) for role in ROLES}
    for role in ROLES:
        epochs = [e for e in protocol["evaluation_epochs"] if first <= e <= horizons[role]]
        for c in cells:
            record = load(run / "cells" / c / f"{names[role]}.json")
            epoch, final = stopped_epoch(record, epochs), record.get("final_assessment")
            if epoch != record.get("stopped_epoch") or (epoch is None) != (final is None):
                raise ValueError(f"Stopped epoch or assessment record for {c} {names[role]} does not follow the declared rule")
            scores[role][c], stops[role][c] = (chance if final is None else 100 * final["accuracy"]), epoch
            entry = record.get("health", {}).get(str(epoch)) if epoch is not None else None
            if entry is not None:
                health[role][c] = dict(fc3_never_active=entry["never_active_units"]["fc3"], fc3_norm_ratio=entry["weights"]["fc3"]["norm_ratio"],
                                       conv2_norm_ratio=entry["weights"]["conv2"]["norm_ratio"])

    h2 = with_intervals(scores["fc3_ocf"], scores["fc3_bp"], cells)
    h2.update(reading=equivalence_reading(h2, rule["equivalence_margin_points"], LABELS["fc3_ocf"], LABELS["fc3_bp"]),
              direction95=direction(h2, LABELS["fc3_ocf"], LABELS["fc3_bp"]))
    h3a = with_intervals(scores["full_bp"], scores["fc3_bp"], cells)
    h3a["supported"] = h3a["interval95"][0] > 0
    bp_layer = {c: scores["full_bp"][c] - scores["fc3_bp"][c] for c in cells}
    ocf_layer = {c: scores["full_ocf"][c] - scores["fc3_ocf"][c] for c in cells}
    h3b = with_intervals(bp_layer, ocf_layer, cells)
    h3b["supported"] = h3b["interval95"][0] > 0
    h3c = with_intervals(scores["full_ocf"], scores["fc3_ocf"], cells)
    h3c["reading"] = FOLLOWUP.reading(*h3c["interval95"], h3c["mean"], rule["benefit_margin_points"], LABELS["full_ocf"], LABELS["fc3_ocf"])

    mean = lambda values: float(np.mean(list(values)))
    finite_stops = {role: [e for e in stops[role].values() if e is not None] for role in ROLES}
    result = dict(
        run=str(run), status=rule["status"], evaluation_role=rule["evaluation_role"], rule=rule, cells=cells,
        claims=dict(claim2_supported=h2["reading"].startswith("equivalent"), claim3_supported=h3a["supported"] and h3b["supported"]),
        h2_fc3_equivalence=h2, h3a_bp_layer_effect=h3a, h3b_layer_effect_difference=h3b, h3c_ocf_layer_effect=h3c,
        mean_assessment_accuracy={role: mean(scores[role].values()) for role in ROLES},
        gains_over_head={role: with_intervals(scores[role], scores["head"], cells) for role in ROLES if role != "head"},
        full_bp_minus_all_layer_ocf=with_intervals(scores["full_bp"], scores["full_ocf"], cells),
        failures={role: [c for c in cells if scores[role][c] < scores["head"][c] - tolerance] for role in ROLES if role != "head"},
        runs_without_finite_model={role: [c for c in cells if stops[role][c] is None] for role in ROLES},
        stopped_epochs={role: dict(by_cell=stops[role], mean=mean(finite_stops[role]) if finite_stops[role] else None,
                                   at_horizon=sum(e == horizons[role] for e in finite_stops[role]), horizon=horizons[role]) for role in ROLES},
        health_at_stop={role: {key: mean(h[key] for h in health[role].values()) for key in HEALTH} if len(health[role]) == len(cells) else None
                        for role in ROLES},
        scores=scores)
    if write:
        path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def row(label, entry, outcome=""):
    return (f"| {label} | {entry['mean']:+.2f} | [{entry['interval95'][0]:+.2f}, {entry['interval95'][1]:+.2f}] | "
            f"[{entry['interval90'][0]:+.2f}, {entry['interval90'][1]:+.2f}] | {entry['positive']}/{entry['n']} | "
            + ", ".join(f"{b} {v:+.2f}" for b, v in entry["by_backbone"].items()) + f" | {outcome} |")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", type=Path, nargs="?", default=ROOT / "runs/ocf_stage3b")
    parser.add_argument("--dry-run", action="store_true", help="print without writing analysis.json")
    args = parser.parse_args()
    result = analyze(args.run, write=not args.dry_run)
    verdict = lambda flag: "supported" if flag else "not supported"
    print(f"Status: {result['status']}\nEvaluation role: {result['evaluation_role']}")
    print("Mean assessment accuracy: " + ", ".join(f"{LABELS[r]} {v:.2f}%" for r, v in result["mean_assessment_accuracy"].items()))
    print("\n| Hypothesis (assessment accuracy, points, paired by cell) | Mean | 95% interval | 90% interval | Positive | By backbone | Outcome |")
    print("| --- | ---: | ---: | ---: | ---: | --- | --- |")
    print(row("H2: fc3-only OCF - fc3-only BP", result["h2_fc3_equivalence"], result["h2_fc3_equivalence"]["reading"]))
    print(row("H3a: full BP - fc3-only BP", result["h3a_bp_layer_effect"], verdict(result["h3a_bp_layer_effect"]["supported"])))
    print(row("H3b: BP layer effect - OCF layer effect", result["h3b_layer_effect_difference"], verdict(result["h3b_layer_effect_difference"]["supported"])))
    print(row("H3c (reading): all-layer OCF - fc3-only OCF", result["h3c_ocf_layer_effect"], result["h3c_ocf_layer_effect"]["reading"]))
    print(f"\nClaim 2 (equivalence at fc3): {verdict(result['claims']['claim2_supported'])}")
    print(f"Claim 3 (no extension to the convolutional layers): {verdict(result['claims']['claim3_supported'])}")
    print("\n| Descriptive | Mean | 95% interval | 90% interval | Positive | By backbone | Failures |")
    print("| --- | ---: | ---: | ---: | ---: | --- | --- |")
    for role, entry in result["gains_over_head"].items():
        print(row(f"{LABELS[role]} - head-only", entry, f"{len(result['failures'][role])}/{entry['n']}"))
    print(row("full BP - all-layer OCF", result["full_bp_minus_all_layer_ocf"]))
    for role in ROLES:
        s, h = result["stopped_epochs"][role], result["health_at_stop"][role]
        print(f"{LABELS[role]}: mean stopped epoch {s['mean'] if s['mean'] is None else round(s['mean'], 1)}, at horizon {s['at_horizon']}, "
              f"no finite model {len(result['runs_without_finite_model'][role])}"
              + ("" if h is None else ", " + ", ".join(f"{k} {v:.3f}" for k, v in h.items())))


if __name__ == "__main__":
    main()
