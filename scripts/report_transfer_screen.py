"""Summarize a transfer screen: final development accuracy per arm, paired contrasts with head-only, alignment."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--baseline", default="head_only")
    args = parser.parse_args()
    protocol = load(args.run / "protocol.json")
    # Arms may stop at their own locked epoch (stage 2B); otherwise every arm runs the protocol's epochs.
    final = {arm["name"]: str(arm.get("epochs", protocol["epochs"])) for arm in protocol["arms"]}
    order = list(final)
    accuracy = defaultdict(dict)  # (group, arm) -> cell -> accuracy or None
    anchors, alignments = defaultdict(list), defaultdict(list)
    for cell_dir in sorted(p for p in (args.run / "cells").iterdir() if p.is_dir()):
        if not (cell_dir / "anchor.json").exists():
            continue
        anchor = load(cell_dir / "anchor.json")
        group = anchor["backbone"].rsplit("_s", 1)[0]
        anchors[group].append((anchor.get("development") or anchor["validation"])["accuracy"])
        if (cell_dir / "alignment.json").exists():
            alignments[group].append(load(cell_dir / "alignment.json")["cosine_with_task_gradient"])
        for path in cell_dir.glob("*.json"):
            if path.stem in ("anchor", "alignment"):
                continue
            record = load(path)
            ok = record["status"] == "completed"
            accuracy[(group, record["arm"]["name"])][cell_dir.name] = record["curve"][final[record["arm"]["name"]]]["accuracy"] if ok else None
    summary = dict(run=str(args.run), final_epochs={name: int(epoch) for name, epoch in final.items()}, groups={})
    for group in sorted(anchors):
        print(f"\n## {group} backbones - {len(anchors[group])} cells, head-warmup anchor {100 * np.mean(anchors[group]):.2f}%")
        print("| Arm | Epoch | Cells | Failed | Final accuracy mean +/- sd | Paired delta vs baseline (points) | Cells above baseline |")
        print("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
        base = accuracy.get((group, args.baseline), {})
        rows = {}
        for name in order:
            cells = accuracy.get((group, name))
            if not cells:
                continue
            values = [v for v in cells.values() if v is not None]
            deltas = [100 * (cells[c] - base[c]) for c in cells if cells[c] is not None and base.get(c) is not None]
            rows[name] = dict(cells=len(cells), failed=len(cells) - len(values),
                              mean=float(np.mean(values)) if values else None, sd=float(np.std(values, ddof=1)) if len(values) > 1 else None,
                              paired_delta_mean=float(np.mean(deltas)) if deltas else None,
                              paired_delta_sd=float(np.std(deltas, ddof=1)) if len(deltas) > 1 else None,
                              above_baseline=int(sum(d > 0 for d in deltas)), paired_cells=len(deltas))
            r = rows[name]
            mean = "-" if r["mean"] is None else f"{100 * r['mean']:.2f} +/- {100 * (r['sd'] or 0):.2f}"
            delta = "-" if r["paired_delta_mean"] is None else f"{r['paired_delta_mean']:+.2f} +/- {(r['paired_delta_sd'] or 0):.2f}"
            print(f"| {name} | {final[name]} | {r['cells']} | {r['failed']} | {mean} | {delta} | {r['above_baseline']}/{r['paired_cells']} |")
        entry = dict(anchor_accuracy_mean=float(np.mean(anchors[group])), arms=rows)
        if alignments[group]:
            signals = alignments[group][0].keys()
            layers = next(iter(alignments[group][0].values())).keys()
            entry["mean_cosine_with_task_gradient"] = {s: {l: float(np.mean([a[s][l] for a in alignments[group]])) for l in layers} for s in signals}
            print("\n| Signal (mean cosine with task gradient) | " + " | ".join(layers) + " |")
            print("| --- |" + " ---: |" * len(layers))
            for s in signals:
                print(f"| {s} | " + " | ".join(f"{entry['mean_cosine_with_task_gradient'][s][l]:+.3f}" for l in layers) + " |")
        summary["groups"][group] = entry
    backbones = {p.stem: load(p) for p in sorted((args.run / "backbones").glob("*.json"))} if (args.run / "backbones").exists() else {}
    summary["backbones"] = {k: v["source_development"] for k, v in backbones.items()}
    if backbones:
        print("\n| Backbone | CIFAR-100 development accuracy |\n| --- | ---: |")
        for k, v in backbones.items():
            print(f"| {k} | {100 * v['source_development']['accuracy']:.2f}% |")
    (args.run / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
