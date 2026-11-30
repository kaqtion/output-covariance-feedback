"""Apply the E2b selection rule and readings (docs/E2B_PROTOCOL_20261123.md) to completed runs.

Per backbone and method: the arm and evaluated epoch (>= 2) with the highest stopping-half accuracy (ties: earliest
epoch, then smaller rate). OCF is the best of its all-layer and fc3-only arms. Reported values are scoring-half
values. The five metrics come from the saved selected checkpoint re-evaluated on the scoring half; that
re-evaluation must reproduce the logged scoring accuracy, or the summary stops. Writes ``e2b_summary.json`` and
``e2b_summary.md`` into ``--output``.
"""

import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ebd_credit.classification import classification_metrics  # noqa: E402
from ebd_credit.cnn import EBDCNN  # noqa: E402
from ebd_credit.config import EBDConfig  # noqa: E402
from ebd_credit.data import target_training_data  # noqa: E402
from ebd_credit.runtime import configure_device  # noqa: E402
from ebd_credit.state import load_checkpoint  # noqa: E402

METHODS = {"Linear probe": ("head_",), "BP (reference)": ("bp_conv_",), "OCF": ("ocf_all_", "ocf_fc3_"), "OCF all layers": ("ocf_all_",),
           "OCF fc3 only": ("ocf_fc3_",), "BP fc3 only": ("bp_fc3_",), "DFA": ("dfa_all_",), "KP": ("dkp_all_",), "Local losses": ("local_all_",)}
COMPARATORS = ("DFA", "KP", "Local losses")
T_975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776}


def select(records, prefixes):
    """(record, epoch, stopping, scoring, rate) of the declared selection, or None if no completed arm exists."""
    best = None
    for record in records:
        arm = record["arm"]
        if not arm["name"].startswith(prefixes) or record["status"] != "completed":
            continue
        rate = max(arm.get("layer_learning_rates", {}).values(), default=arm["learning_rate"])
        for epoch, entry in record["curve"].items():
            epoch = int(epoch)
            if epoch < 2:
                continue
            key = (entry["halves"]["stopping"]["accuracy"], -epoch, -rate)
            if best is None or key > best[0]:
                best = (key, record, epoch, entry["halves"]["stopping"]["accuracy"], entry["halves"]["scoring"]["accuracy"], rate)
    return None if best is None else best[1:]


@torch.no_grad()
def checkpoint_metrics(record, epoch, x, y, device):
    """Five metrics and displacement of the arm's saved selected checkpoint on the scoring half."""
    selected = record["checkpoints"]["selected"]
    if selected["epoch"] != epoch:
        raise AssertionError(f"{record['arm']['name']}: saved selection epoch {selected['epoch']} differs from {epoch}")
    state = load_checkpoint(ROOT / selected["path"]) if not Path(selected["path"]).is_absolute() else load_checkpoint(selected["path"])
    initial = load_checkpoint(Path(selected["path"]).with_name("initial.pt") if Path(selected["path"]).is_absolute()
                              else ROOT / Path(selected["path"]).with_name("initial.pt"))
    model = EBDCNN(EBDConfig.from_dict(state["config"]), device=device)
    model.load_state_dict({k: v.to(device) for k, v in state["model"].items()})
    model.eval()
    dtype = model.config.parameter_dtype  # same device, dtype and batch size as the runner's evaluation
    scores = torch.cat([model(x[s:s + 250].to(device, dtype)).double().cpu() for s in range(0, len(x), 250)]).numpy()
    metrics = classification_metrics(scores, y.numpy())
    displacement = {name: ((state["model"][f"{name}.weight"] - initial["model"][f"{name}.weight"]).norm()
                           / initial["model"][f"{name}.weight"].norm()).item() for name in ("conv1", "conv2", "conv3", "fc3")}
    return {k: metrics[k] for k in ("accuracy", "macro_precision", "macro_recall", "macro_f1", "macro_auc")}, displacement


def merge_cells(runs):
    """Cell name -> its arms' records pooled over every run containing that cell (e.g. a run and its grid extension).

    Runs merge only with the same target, the identical validation split and the identical anchor; an arm may appear
    in only one run."""
    cells = {}
    for run in runs:
        target = json.loads((run / "protocol.json").read_text(encoding="utf-8"))["target_dataset"]
        validation = json.loads((run / "validation.json").read_text(encoding="utf-8"))
        for cell in sorted((run / "cells").iterdir()):
            records = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(cell.glob("*.json")) if p.stem not in ("anchor", "alignment")]
            anchor = json.loads((cell / "anchor.json").read_text(encoding="utf-8"))
            entry = cells.setdefault(cell.name, dict(target=target, validation=validation, anchor=anchor, runs=[], records=[]))
            if (entry["target"], entry["validation"], entry["anchor"]["validation_halves"]) != (target, validation, anchor["validation_halves"]):
                raise AssertionError(f"{cell.name}: runs differ in target, validation split or anchor; refusing to merge")
            duplicated = {r["arm"]["name"] for r in entry["records"]} & {r["arm"]["name"] for r in records}
            if duplicated:
                raise AssertionError(f"{cell.name}: arms {sorted(duplicated)} appear in more than one run")
            entry["runs"].append(run)
            entry["records"] += records
    return cells


def reading(delta):
    delta = round(delta, 6)  # accuracies are exact multiples of 1/n; keep |Δ| = 0.5 a tie despite float error
    return "win" if delta > .5 else "loss" if delta < -.5 else "tie"


def t_interval(values):
    n = len(values)
    mean = float(np.mean(values))
    if n < 2:
        return mean, None
    half = T_975[n - 1] * float(np.std(values, ddof=1)) / math.sqrt(n)
    return mean, [mean - half, mean + half]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--device", default="cuda", help="use the device the runs trained on")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    device = configure_device(args.device)  # the runner's numerics: IEEE float32 (no TF32), native convolutions
    loaded, backbones, rows = {}, {}, {}
    cells = merge_cells(args.runs)
    for name, cell in cells.items():
        target, run, records, anchor = cell["target"], cell["runs"][0], cell["records"], cell["anchor"]
        if target not in loaded:
            loaded[target] = target_training_data(args.data_root, target)
        x, y = loaded[target].batch(np.asarray(cell["validation"]["scoring"]), partition="train", dtype=torch.float32)
        backbone = anchor["backbone"]
        if backbone in rows:
            raise AssertionError(f"{backbone}: several cells (subset sizes or target seeds); summarize them separately")
        source = json.loads((run / "backbones" / f"{backbone}.json").read_text(encoding="utf-8"))
        backbones[backbone] = dict(run=" + ".join(r.as_posix() for r in cell["runs"]), cell=name,
                                   source_development_accuracy=source["source_development"]["accuracy"],
                                   anchor_scoring=anchor["validation_halves"]["scoring"]["accuracy"],
                                   failed_arms=[r["arm"]["name"] for r in records if r["status"] != "completed"])
        rows[backbone] = {}
        for method, prefixes in METHODS.items():
            chosen = select(records, prefixes)
            if chosen is None:
                continue
            record, epoch, stopping, scoring, rate = chosen
            metrics, displacement = checkpoint_metrics(record, epoch, x, y, device)
            flips = round(abs(metrics["accuracy"] - scoring) * len(y))
            if flips > 2:
                raise AssertionError(f"{backbone} {method}: checkpoint accuracy {metrics['accuracy']} != logged {scoring}")
            grid = sorted({max(r["arm"].get("layer_learning_rates", {}).values(), default=r["arm"]["learning_rate"])
                           for r in records if r["arm"]["name"].startswith(prefixes)})
            rows[backbone][method] = dict(arm=record["arm"]["name"], checkpoint=record["checkpoints"]["selected"]["path"],
                                          target_dataset=target, rate=rate, epoch=epoch, stopping=stopping, scoring=scoring,
                                          grid_edge=len(grid) > 1 and rate in (grid[0], grid[-1]), metrics=metrics,
                                          reevaluation_prediction_differences=flips,
                                          displacement=displacement)
    readings = {}
    for backbone, methods in rows.items():
        if "OCF" not in methods:
            continue
        readings[backbone] = {}
        for other in COMPARATORS + ("BP (reference)", "Linear probe"):
            if other in methods:
                delta = 100 * (methods["OCF"]["scoring"] - methods[other]["scoring"])
                readings[backbone][other] = dict(delta_points=delta, reading=reading(delta))
    strong = sorted(b for b in readings if b.startswith("bp_strong_s"))
    pooled = {}
    for other in COMPARATORS + ("BP (reference)",):
        values = [readings[b][other]["delta_points"] for b in strong if other in readings[b]]
        if values:
            mean, interval = t_interval(values)
            pooled[other] = dict(backbones=strong, mean_delta_points=mean, t95=interval)
    broadcast = [c for c in ("DFA", "KP") if any(c in r for r in readings.values())]
    c3 = None
    if readings and broadcast:
        no_loss = all(readings[b][c]["reading"] != "loss" for b in readings for c in broadcast if c in readings[b])
        wins = sum(all(readings[b][c]["reading"] == "win" for c in broadcast if c in readings[b]) for b in readings)
        c3 = dict(compared_with=broadcast, no_loss_on_any_backbone=no_loss, backbones_won=wins, backbones=len(readings),
                  supported=no_loss and wins >= len(readings) / 2)
    summary = dict(protocol="docs/E2B_PROTOCOL_20261123.md", backbones=backbones, selections=rows, readings=readings,
                   strong_relu_pooled=pooled, c3_reading=c3)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "e2b_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    lines = ["# E2b summary (scoring half, selection on stopping half)", ""]
    for backbone, methods in rows.items():
        info = backbones[backbone]
        lines += [f"## {backbone} (CIFAR-100 source {100 * info['source_development_accuracy']:.1f}%, anchor {100 * info['anchor_scoring']:.2f})",
                  "", "| Method | Arm | Epoch | Acc | Macro P | Macro R | Macro F1 | Macro AUC | conv2 disp. | Edge |",
                  "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :-: |"]
        for method, row in methods.items():
            m = row["metrics"]
            lines.append(f"| {method} | {row['arm']} | {row['epoch']} | {100 * m['accuracy']:.2f} | {100 * m['macro_precision']:.2f} | "
                         f"{100 * m['macro_recall']:.2f} | {100 * m['macro_f1']:.2f} | {100 * m['macro_auc']:.2f} | "
                         f"{row['displacement']['conv2']:.3f} | {'edge' if row['grid_edge'] else ''} |")
        if info["failed_arms"]:
            lines.append(f"\nFailed arms: {', '.join(info['failed_arms'])}")
        if backbone in readings:
            lines.append("\nOCF minus: " + "; ".join(f"{k} {v['delta_points']:+.2f} ({v['reading']})" for k, v in readings[backbone].items()))
        lines.append("")
    if pooled:
        lines += ["## Strong ReLU backbones pooled (mean Δ, t95 across source seeds)", ""]
        lines += [f"- OCF − {k}: {v['mean_delta_points']:+.2f}" + (f" [{v['t95'][0]:+.2f}, {v['t95'][1]:+.2f}]" if v["t95"] else "")
                  for k, v in pooled.items()]
        lines.append("")
    if c3:
        lines += [f"## C3 reading: {'SUPPORTED' if c3['supported'] else 'NOT SUPPORTED'} "
                  f"(vs {', '.join(c3['compared_with'])}; no loss on any backbone: {c3['no_loss_on_any_backbone']}; "
                  f"won {c3['backbones_won']}/{c3['backbones']})"]
    (args.output / "e2b_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
