"""Post-hoc follow-up to stage 3A: does BP's advantage over OCF also come from fc3?

The question arose after stage-3A results were seen, so this is an exploratory follow-up, not a confirmation. Its
contrasts and readings were fixed in the configuration before the fc3-only BP arm was run. Both runs evaluate on the
development partition, which earlier stages also used; nothing here reads the assessment partition.

The follow-up run rebuilds every reference cell (subsets and anchors verified identical by hash) and trains only fc3-only
BP: the locked BP recipe with the convolutions frozen. Declared contrasts, paired by cell on development accuracy:
- Layer effect within BP (matched rule, schedule and horizon): full BP minus fc3-only BP, both at BP's final epoch.
- Rule effect at fc3 (matched layers, schedule and horizon): fc3-only BP minus fc3-only OCF, both at fc3-only OCF's
  final epoch.
- Decomposition of the reference gap: full BP minus cosine OCF equals the layer effect plus fc3-only BP (final epoch)
  minus cosine OCF, cell by cell.
- fc3-only BP minus head-only, and the share of full BP's gain over head-only that fc3-only BP reaches.
Each difference gets a 95% t interval across cells and a reading against the declared margin. Writes
<run>/analysis.json once.
"""

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("analyze_ocf_stage3a", ROOT / "scripts/analyze_ocf_stage3a.py")
STAGE3A = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(STAGE3A)
CELL_KEYS = ("backbones", "subset_per_class", "target_seeds", "batch_size", "head_warmup", "weight_decay", "readout_covariance_coefficient")


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def reading(lower, upper, mean, margin, first, second):
    """Declared reading of first minus second."""
    if upper < 0:
        return f"{second} ahead"
    if lower > 0:
        return f"{first} ahead by at least the margin on average" if mean >= margin else f"{first} ahead, by less than the margin"
    if upper < margin:
        return f"no advantage for {first} of the margin or more"
    return "inconclusive"


def answer(layer_reading):
    """Declared answer to whether BP's gain comes from fc3, from the layer-effect reading."""
    if layer_reading in ("no advantage for full BP of the margin or more", "fc3-only BP ahead"):
        return "BP's gain also comes from fc3: adapting the convolutions adds less than the margin for BP too"
    if layer_reading == "full BP ahead by at least the margin on average":
        return "BP gains at least the margin from adapting the convolutions, which OCF does not capture"
    if layer_reading == "full BP ahead, by less than the margin":
        return "BP gains something from adapting the convolutions, but less than the margin"
    return "inconclusive"


def checked_run(root):
    protocol, manifest, audit = load(root / "protocol.json"), load(root / "manifest.json"), load(root / "audit.json")
    if (manifest["status"] != "completed" or not audit["passed"] or audit["failed_arms"] or "validation" in protocol
            or manifest["assessment_evaluated"] or manifest["official_test_evaluated"]):
        raise ValueError(f"{root} is not a completed, audited development-partition screen with no failed arms")
    return protocol, {arm["name"]: arm for arm in protocol["arms"]}


def analyze(run, *, write=True):
    run = Path(run)
    path = run / "analysis.json"
    if write and path.exists():
        raise FileExistsError(f"{path} exists; the declared analysis runs once")
    protocol, arms = checked_run(run)
    rule = protocol["analysis"]
    reference = ROOT / rule["reference_run"]
    reference_protocol, reference_arms = checked_run(reference)
    if hashlib.sha256((reference / "analysis.json").read_bytes()).hexdigest() != rule["reference_analysis_sha256"]:
        raise ValueError("The reference analysis does not match its hash")
    if any(protocol[key] != reference_protocol[key] for key in CELL_KEYS):
        raise ValueError("The follow-up must rebuild the reference cells exactly")
    names, fc3_bp = rule["reference_arms"], rule["fc3_bp_arm"]
    bp_arm, new_arm = reference_arms[names["bp"]], arms[fc3_bp]
    if (new_arm["rule"], new_arm["learning_rate"], new_arm["epochs"], new_arm.get("lr_schedule", "constant")) != \
            (bp_arm["rule"], bp_arm["learning_rate"], bp_arm["epochs"], bp_arm.get("lr_schedule", "constant")) \
            or set(new_arm.get("frozen_layers", [])) != {"conv1", "conv2", "conv3"} or bp_arm.get("frozen_layers"):
        raise ValueError("fc3-only BP must be the reference BP recipe with only the convolutions frozen")
    cells = [f"{spec['name']}_pc{per_class}_t{seed}" for spec in protocol["backbones"]
             for per_class in protocol["subset_per_class"] for seed in protocol["target_seeds"]]
    for c in cells:
        mine, theirs = load(run / "cells" / c / "anchor.json"), load(reference / "cells" / c / "anchor.json")
        if mine["anchor_sha256"] != theirs["anchor_sha256"] or mine["subset_ids"] != theirs["subset_ids"]:
            raise ValueError(f"Anchor or subset for {c} differs from the reference run")

    def accuracy(root, name, epoch):
        return {c: 100 * load(root / "cells" / c / f"{name}.json")["curve"][str(epoch)]["accuracy"] for c in cells}

    final = lambda arm: arm.get("epochs", reference_protocol["epochs"])
    bp_epoch, matched = final(bp_arm), final(reference_arms[names["ocf_fc3"]])
    head = accuracy(reference, names["head"], final(reference_arms[names["head"]]))
    bp = accuracy(reference, names["bp"], bp_epoch)
    cosine = accuracy(reference, names["ocf_cosine"], final(reference_arms[names["ocf_cosine"]]))
    ocf_fc3 = accuracy(reference, names["ocf_fc3"], matched)
    bp_fc3, bp_fc3_matched = accuracy(run, fc3_bp, bp_epoch), accuracy(run, fc3_bp, matched)
    margin, paired = rule["margin_points"], STAGE3A.paired

    layer = paired(bp, bp_fc3, cells)
    layer["reading"] = reading(*layer["interval95"], layer["mean"], margin, "full BP", "fc3-only BP")
    rule_at_fc3 = paired(bp_fc3_matched, ocf_fc3, cells)
    rule_at_fc3["reading"] = reading(*rule_at_fc3["interval95"], rule_at_fc3["mean"], margin, "fc3-only BP", "fc3-only OCF")
    gap, remainder = paired(bp, cosine, cells), paired(bp_fc3, cosine, cells)
    remainder["reading"] = reading(*remainder["interval95"], remainder["mean"], margin, "fc3-only BP", "cosine OCF")
    fc3_bp_gain, bp_gain = paired(bp_fc3, head, cells), paired(bp, head, cells)
    records = [load(run / "cells" / c / f"{fc3_bp}.json") for c in cells]
    result = dict(
        run=str(run), reference_run=rule["reference_run"], status=rule["status"], evaluation_role=rule["evaluation_role"], rule=rule, cells=cells,
        epochs=dict(bp=bp_epoch, matched=matched),
        mean_accuracy=dict(head_only=float(np.mean(list(head.values()))), full_bp=float(np.mean(list(bp.values()))),
                           fc3_only_bp=float(np.mean(list(bp_fc3.values()))), fc3_only_bp_at_matched_epoch=float(np.mean(list(bp_fc3_matched.values()))),
                           cosine_ocf=float(np.mean(list(cosine.values()))), fc3_only_ocf=float(np.mean(list(ocf_fc3.values())))),
        layer_effect_within_bp=layer, rule_effect_at_fc3=rule_at_fc3,
        gap_decomposition=dict(full_bp_minus_cosine_ocf=gap, layer_effect=layer["mean"], fc3_only_bp_minus_cosine_ocf=remainder,
                               largest_identity_error=max(abs(gap["by_cell"][c] - layer["by_cell"][c] - remainder["by_cell"][c]) for c in cells)),
        fc3_only_bp_minus_head=fc3_bp_gain, share_of_full_bp_gain=fc3_bp_gain["mean"] / bp_gain["mean"],
        answer=answer(layer["reading"]),
        fc3_only_bp_curve={str(e): float(np.mean([100 * r["curve"][str(e)]["accuracy"] for r in records]))
                           for e in protocol["evaluation_epochs"] if e <= bp_epoch},
        fc3_only_bp_final_health=({key: float(np.mean([pick(r["health"][str(bp_epoch)]) for r in records])) for key, pick in (
            ("fc3_never_active", lambda h: h["never_active_units"]["fc3"]), ("fc3_norm_ratio", lambda h: h["weights"]["fc3"]["norm_ratio"]),
            ("conv2_norm_ratio", lambda h: h["weights"]["conv2"]["norm_ratio"]))} if all("health" in r for r in records) else None))
    if write:
        path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", type=Path, nargs="?", default=ROOT / "runs/ocf_fc3_bp_followup")
    parser.add_argument("--dry-run", action="store_true", help="print without writing analysis.json")
    args = parser.parse_args()
    result = analyze(args.run, write=not args.dry_run)
    print(f"Status: {result['status']}\nEvaluation role: {result['evaluation_role']}")
    print("Mean development accuracy: " + ", ".join(f"{k} {v:.2f}%" for k, v in result["mean_accuracy"].items()))
    print("\n| Contrast | Mean | 95% interval | Positive | By backbone | Reading |")
    print("| --- | ---: | ---: | ---: | --- | --- |")
    rows = [("full BP - fc3-only BP (layer effect)", result["layer_effect_within_bp"]),
            ("fc3-only BP - fc3-only OCF, matched epoch (rule effect)", result["rule_effect_at_fc3"]),
            ("full BP - cosine OCF (stage-3A gap)", result["gap_decomposition"]["full_bp_minus_cosine_ocf"]),
            ("fc3-only BP - cosine OCF", result["gap_decomposition"]["fc3_only_bp_minus_cosine_ocf"]),
            ("fc3-only BP - head-only", result["fc3_only_bp_minus_head"])]
    for label, entry in rows:
        print(f"| {label} | {entry['mean']:+.2f} | [{entry['interval95'][0]:+.2f}, {entry['interval95'][1]:+.2f}] | {entry['positive']}/{entry['n']} | "
              + ", ".join(f"{b} {v:+.2f}" for b, v in entry["by_backbone"].items()) + f" | {entry.get('reading', '')} |")
    print(f"\nShare of full BP's gain over head-only reached by fc3-only BP: {result['share_of_full_bp_gain']:.3f}")
    print(f"Decomposition identity error (largest cell): {result['gap_decomposition']['largest_identity_error']:.2e}")
    print(f"Answer: {result['answer']}")
    print("fc3-only BP mean curve: " + " ".join(f"e{e}:{v:.2f}" for e, v in result["fc3_only_bp_curve"].items()))
    if result["fc3_only_bp_final_health"]:
        print("fc3-only BP final health: " + ", ".join(f"{k} {v:.3f}" for k, v in result["fc3_only_bp_final_health"].items()))


if __name__ == "__main__":
    main()
