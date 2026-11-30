"""E3: accuracy of the E2b-selected checkpoints under common corruptions of the scoring half.

Reads ``e2b_summary.json`` (from ``summarize_e2b.py``), corrupts each run's scoring-half training-partition images
in place (``ebd_credit.corruptions``: 5 types x 5 severities), and evaluates every selected checkpoint. Nothing is
selected here. Readings follow docs/E3_ROBUSTNESS_PROTOCOL_20261123.md.
"""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ebd_credit.cnn import EBDCNN  # noqa: E402
from ebd_credit.config import EBDConfig  # noqa: E402
from ebd_credit.corruptions import PARAMETERS, SEVERITIES, corrupt, normalize  # noqa: E402
from ebd_credit.data import target_training_data  # noqa: E402
from ebd_credit.runtime import configure_device  # noqa: E402
from ebd_credit.state import load_checkpoint  # noqa: E402

DEFAULT_METHODS = ("Linear probe", "BP (reference)", "OCF", "DFA", "KP", "Local losses")


@torch.no_grad()
def accuracy(model, x, labels, device, batch=250):
    correct, dtype = 0, model.config.parameter_dtype
    for s in range(0, len(x), batch):
        correct += (model(x[s:s + batch].to(device, dtype)).argmax(1).cpu() == labels[s:s + batch]).sum().item()
    return correct / len(x)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--methods", nargs="*", default=list(DEFAULT_METHODS))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    device = configure_device(args.device)  # the runner's numerics: IEEE float32 (no TF32), native convolutions
    summary = json.loads(args.summary.read_text(encoding="utf-8"))
    results, datasets = {}, {}
    for backbone, methods in summary["selections"].items():
        # merged summaries list "run_a + run_b"; summarize_e2b.merge_cells guarantees they share target and validation.json
        run = Path(summary["backbones"][backbone]["run"].split(" + ")[0])
        run = run if run.is_absolute() else ROOT / run
        target = json.loads((run / "protocol.json").read_text(encoding="utf-8"))["target_dataset"]
        if target not in datasets:
            datasets[target] = target_training_data(args.data_root, target)
        data = datasets[target]
        ids = data.check_indices(np.asarray(json.loads((run / "validation.json").read_text(encoding="utf-8"))["scoring"]), "train")
        images, labels = data.images[ids], torch.from_numpy(data.labels[ids])
        models = {}
        for method in args.methods:
            if method not in methods:
                continue
            path = Path(methods[method]["checkpoint"])
            state = load_checkpoint(path if path.is_absolute() else ROOT / path)
            model = EBDCNN(EBDConfig.from_dict(state["config"]), device=device)
            model.load_state_dict({k: v.to(device) for k, v in state["model"].items()})
            models[method] = model.eval()
        clean = normalize(torch.from_numpy(images).permute(0, 3, 1, 2).float() / 255, data.mean, data.std)
        table = {m: dict(clean=accuracy(model, clean, labels, device), corrupted={}) for m, model in models.items()}
        for method, row in table.items():
            if round(abs(row["clean"] - methods[method]["scoring"]) * len(labels)) > 2:
                raise AssertionError(f"{backbone} {method}: clean accuracy {row['clean']} != selected scoring {methods[method]['scoring']}")
        for kind in PARAMETERS:
            for severity in SEVERITIES:
                x = normalize(corrupt(images, kind, severity, seed=0), data.mean, data.std)
                for method, model in models.items():
                    table[method]["corrupted"][f"{kind}_{severity}"] = accuracy(model, x, labels, device)
        for row in table.values():
            values = list(row["corrupted"].values())
            row["mean_corrupted"] = float(np.mean(values))
            row["drop_points"] = 100 * (row["clean"] - row["mean_corrupted"])
            row["by_kind"] = {kind: float(np.mean([row["corrupted"][f"{kind}_{s}"] for s in SEVERITIES])) for kind in PARAMETERS}
        results[backbone] = table
        print(backbone, {m: round(100 * r["mean_corrupted"], 2) for m, r in table.items()}, flush=True)
    readings = {}
    for backbone, table in results.items():
        if "OCF" in table and "BP (reference)" in table:
            gap = table["BP (reference)"]["drop_points"] - table["OCF"]["drop_points"]
            readings[backbone] = dict(bp_drop_minus_ocf_drop=gap, reading="OCF more robust" if round(gap, 6) > .5 else
                                      "OCF less robust" if round(gap, 6) < -.5 else "no difference")
    more = sum(r["reading"] == "OCF more robust" for r in readings.values())
    c7 = dict(backbones=len(readings), ocf_more_robust=more, supported=bool(readings) and more >= .75 * len(readings))
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "e3_corruptions.json").write_text(json.dumps(dict(protocol="docs/E3_ROBUSTNESS_PROTOCOL_20261123.md",
                                                                     parameters=PARAMETERS, results=results, readings=readings, c7=c7),
                                                                indent=2) + "\n", encoding="utf-8")
    lines = ["# E3 corruption robustness (scoring half; selected E2b checkpoints)", "",
             "Brightness is an additive shift, not CIFAR-10-C's HSV shift.", ""]
    for backbone, table in results.items():
        lines += [f"## {backbone}", "", "| Method | Clean | Mean corrupted | Drop (pts) | " + " | ".join(PARAMETERS) + " |",
                  "| --- | ---: | ---: | ---: |" + " ---: |" * len(PARAMETERS)]
        for method, row in table.items():
            lines.append(f"| {method} | {100 * row['clean']:.2f} | {100 * row['mean_corrupted']:.2f} | {row['drop_points']:.2f} | "
                         + " | ".join(f"{100 * row['by_kind'][k]:.2f}" for k in PARAMETERS) + " |")
        if backbone in readings:
            lines.append(f"\nBP drop − OCF drop: {readings[backbone]['bp_drop_minus_ocf_drop']:+.2f} ({readings[backbone]['reading']})")
        lines.append("")
    lines.append(f"## C7 reading: {'SUPPORTED' if c7['supported'] else 'NOT SUPPORTED'} "
                 f"(OCF more robust on {c7['ocf_more_robust']}/{c7['backbones']} backbones)")
    (args.output / "e3_corruptions.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
