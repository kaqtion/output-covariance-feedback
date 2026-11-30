"""Summary of the controlled convolutional-feedback check (17 September 2026).

Both arms train fc3 with BP and the readout with its exact gradient; only conv1-conv3 differ: OCF's covariance feedback
against the mean Jacobian refreshed every epoch. Reads the run folders written by scripts/run_transfer_screen.py, picks
each rule's learning rate by mean stopping-half accuracy at its stopped epoch, and reports the paired difference on the
scoring half together with training loss, alignment and displacement. The interpretation table is the one recorded in
the protocols before the runs.
"""

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUNS = ("runs/ocf_conv_feedback_check_leaky_20260917", "runs/ocf_conv_feedback_check_ebd_20260917")
RULES = ("ocf", "meanj")
RATES = ("1e-4", "3e-5")
BLOCKS = ("conv2", "conv3")


def stopped(curve):
    epochs = [int(e) for e in curve if int(e) > 0]
    best = max(epochs, key=lambda e: (curve[str(e)]["halves"]["stopping"]["accuracy"], -e))
    return best, 100 * curve[str(best)]["halves"]["stopping"]["accuracy"], 100 * curve[str(best)]["halves"]["scoring"]["accuracy"]


def load(run):
    cells = {}
    root = ROOT / run / "cells"
    if not root.exists():
        return cells
    for directory in sorted(root.iterdir()):
        records = {}
        for rule in RULES:
            for rate in RATES:
                path = directory / f"{rule}_conv_bp_fc3_{rate}.json"
                if path.exists():
                    records[rule, rate] = json.loads(path.read_text(encoding="utf-8"))
        if records:
            cells[directory.name] = records
    return cells


def row(record):
    epoch, stopping, scoring = stopped(record["curve"])
    training = record["training_curve"][str(epoch)]
    horizon = record["training_curve"][str(record["epochs"])]
    diagnostics = record["step_diagnostics"]
    late = [str(e) for e in sorted(int(e) for e in diagnostics)][-5:]
    health = record["health"][str(epoch)]["weights"]
    return dict(epoch=epoch, stopping=stopping, scoring=scoring, train_accuracy=100 * training["accuracy"], train_mse=training["mse"],
                horizon_train_mse=horizon["mse"], horizon_train_accuracy=100 * horizon["accuracy"],
                alignment={b: float(np.mean([diagnostics[e]["rule_bp_cosine"][b] for e in late])) for b in BLOCKS},
                descent={b: float(np.mean([diagnostics[e]["step_descent_cosine"][b] for e in late])) for b in BLOCKS},
                step_norm={b: float(np.mean([diagnostics[e]["step_relative_norm"][b] for e in late])) for b in BLOCKS},
                displacement={b: health[b]["relative_displacement"] for b in BLOCKS},
                drift={b: [record["trajectory_alignment"][e][b] for e in sorted(record["trajectory_alignment"], key=int)] for b in BLOCKS})


def report(name, cells):
    print(f"\n## {name}: {len(cells)} cell(s)\n")
    if not cells:
        return
    rows = {key: {cell: row(records[key]) for cell, records in cells.items() if key in records} for key in [(r, t) for r in RULES for t in RATES]}
    rows = {key: value for key, value in rows.items() if len(value) == len(cells)}
    print("| Arm | Stopped epoch | Stopping half | Scoring half | Train accuracy at stop | Train MSE at stop | Train MSE at epoch 40 | conv2/conv3 alignment (last 5 checks) | conv2/conv3 step-descent cosine | conv2/conv3 displacement |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |")
    for (rule, rate), value in rows.items():
        mean = lambda field, block=None: float(np.mean([v[field] if block is None else v[field][block] for v in value.values()]))
        print(f"| {rule} {rate} | {mean('epoch'):.0f} | {mean('stopping'):.2f} | {mean('scoring'):.2f} | {mean('train_accuracy'):.1f} | "
              f"{mean('train_mse'):.4f} | {mean('horizon_train_mse'):.4f} | " +
              " / ".join(f"{mean('alignment', b):+.2f}" for b in BLOCKS) + " | " +
              " / ".join(f"{mean('descent', b):+.2f}" for b in BLOCKS) + " | " +
              " / ".join(f"{mean('displacement', b):.2f}" for b in BLOCKS) + " |")
    if any(not [t for t in RATES if (rule, t) in rows] for rule in RULES):
        print("\n(Run still in progress: contrasts are printed once both rules have a rate finished in every cell.)")
        return
    selected = {rule: max([t for t in RATES if (rule, t) in rows], key=lambda t: np.mean([v["stopping"] for v in rows[rule, t].values()])) for rule in RULES}
    print(f"\nSelected by mean stopping-half accuracy: OCF {selected['ocf']}, mean Jacobian {selected['meanj']}")
    cells_order = sorted(cells)
    for field, label in (("scoring", "validation, scoring half"), ("stopping", "validation, stopping half"),
                         ("train_mse", "training MSE at stop (lower is better)"), ("horizon_train_mse", "training MSE at epoch 40")):
        difference = [rows["meanj", selected["meanj"]][c][field] - rows["ocf", selected["ocf"]][c][field] for c in cells_order]
        print(f"  mean Jacobian - OCF, {label}: {np.mean(difference):+.3f} " + "(" + ", ".join(f"{d:+.2f}" for d in difference) + ")")
    drift = {b: np.mean([rows["meanj", selected["meanj"]][c]["drift"][b] for c in cells_order], axis=0) for b in BLOCKS}
    print("  mean-Jacobian trajectory alignment by epoch (0,1,2,5,10,20,30,40): " +
          "; ".join(f"{b} " + " ".join(f"{v:+.2f}" for v in drift[b]) for b in BLOCKS))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", nargs="+", default=list(RUNS))
    args = parser.parse_args()
    for run in args.runs:
        report(Path(run).name, load(run))
    print("\nInterpretation fixed before the runs: better training loss and better validation for the oracle -> convolutional feedback fidelity has\n"
          "practical value; better training loss but worse validation -> fidelity helps optimization while OCF's trajectory may generalize better\n"
          "(prioritize regularized BP controls); aligned throughout but similar outcomes -> feedback accuracy alone does not explain performance;\n"
          "alignment lost between refreshes -> fix tracking before concluding anything about feedback quality.")


if __name__ == "__main__":
    main()
