"""Read-only live view of a transfer screen: current cell and arm, estimated epoch, progress and logged metrics.

Safe to run while a screen is active. It never opens manifest.json (the runner replaces that file in place),
ignores *.part and score files, and reads only files the runner writes once (protocol, anchor, alignment and
arm records) plus the runner's stdout log. It imports neither torch nor project code and runs no evaluation.
The runner keeps a running arm's per-epoch metrics in memory until the arm finishes, so the epoch shown for the
running arm is an estimate from elapsed time.
"""

import argparse
from datetime import datetime
import json
from pathlib import Path
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def read_json(path):
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def mtime(path):
    return path.stat().st_mtime


def duration(seconds):
    seconds = max(0, int(seconds))
    return f"{seconds // 3600}h{seconds % 3600 // 60:02d}m" if seconds >= 3600 else f"{seconds // 60}m{seconds % 60:02d}s"


def reference_rates(reference):
    """Median training seconds per update by rule in a completed screen; used only before this run has timings."""
    rates = {}
    if reference is None or not (reference / "cells").exists():
        return rates
    for path in (reference / "cells").glob("*/*.json"):
        if path.stem in ("anchor", "alignment"):
            continue
        record = read_json(path)
        updates = record.get("steps_per_epoch", 0) * record.get("epochs_completed", 0)
        if record.get("status") == "completed" and updates:
            key = (record["arm"]["rule"], bool(record["arm"].get("precondition", False)))
            rates.setdefault(key, []).append(record["train_seconds"] / updates)
    return {key: statistics.median(values) for key, values in rates.items()}


def curve_text(record):
    curve = record.get("curve", {})
    return "  ".join(f"e{epoch}:{100 * curve[epoch]['accuracy']:.2f}" for epoch in sorted(curve, key=int))


def render(run, log, rates, recent_count):
    now = time.time()
    print(f"{run.name} | {datetime.now():%Y-%m-%d %H:%M:%S} | read-only view")
    if not (run / "protocol.json").exists():
        print("Waiting for the runner to create protocol.json ...")
        return
    protocol = read_json(run / "protocol.json")
    arms = {arm["name"]: arm for arm in protocol["arms"]}
    order = [arm["name"] for arm in protocol["arms"]]
    plan = []
    for spec in protocol["backbones"]:
        listed = [name for name in order if name in spec.get("arms", order)]
        for per_class in protocol["subset_per_class"]:
            for seed in protocol["target_seeds"]:
                cell = f"{spec['name']}_pc{per_class}_t{seed}"
                cell_dir = run / "cells" / cell
                artifacts = sorted(cell_dir.glob("*.json"), key=mtime) if cell_dir.exists() else []
                plan.append(dict(cell=cell, dir=cell_dir, steps=per_class * 10 // protocol["batch_size"], arms=listed,
                                 alignment=spec.get("alignment", True), artifacts=artifacts,
                                 done=[name for name in listed if (cell_dir / f"{name}.json").exists()]))
    observed, completions = {}, []
    for item in plan:
        for previous, path in zip(item["artifacts"], item["artifacts"][1:]):
            if path.stem in arms:
                observed.setdefault(path.stem, []).append(mtime(path) - mtime(previous))
        completions += [(mtime(path), item["cell"], path) for path in item["artifacts"] if path.stem in arms]

    def expected(name, steps):
        if observed.get(name):
            return statistics.median(observed[name]), "timed in this run"
        arm = arms[name]
        rate = rates.get((arm["rule"], bool(arm.get("precondition", False))))
        if rate is None:
            return None, "no timing yet"
        epochs = arm.get("epochs", protocol["epochs"])
        evaluations = 1 + sum(1 for epoch in protocol["evaluation_epochs"] if 0 < epoch <= epochs)
        return rate * steps * epochs + 5 * evaluations, "estimated from reference run"

    total = sum(len(item["arms"]) for item in plan)
    done = sum(len(item["done"]) for item in plan)
    cells_done = sum(len(item["done"]) == len(item["arms"]) for item in plan)
    print(f"Progress: {done}/{total} arm runs ({100 * done / total:.1f}%) | cells complete {cells_done}/{len(plan)}")
    current = next((item for item in plan if len(item["done"]) < len(item["arms"])), None)
    running_elapsed = 0.
    if current is None:
        print("All planned arm records are present; check the log for the runner's exit.")
    else:
        index = plan.index(current) + 1
        previous_items = [item for item in plan[:index - 1] if item["artifacts"]]
        started = (mtime(current["artifacts"][-1]) if current["artifacts"]
                   else mtime(previous_items[-1]["artifacts"][-1]) if previous_items else None)
        since = f"{duration(now - started)} since last write" if started else "starting"
        print(f"Current cell: {current['cell']} ({index}/{len(plan)}) | {current['steps']} updates per epoch | {since}")
        anchor_path = current["dir"] / "anchor.json"
        anchor = read_json(anchor_path) if anchor_path.exists() else None
        anchor_accuracy = None if anchor is None else 100 * (anchor.get("development") or anchor["validation"])["accuracy"]
        if anchor is None:
            print("  Stage: building the target state (backbone copy, head warmup)")
        elif current["alignment"] and not (current["dir"] / "alignment.json").exists():
            print(f"  Stage: anchor alignment diagnostics | anchor accuracy {anchor_accuracy:.2f}%")
        else:
            name = next(n for n in current["arms"] if n not in current["done"])
            arm, epochs = arms[name], arms[name].get("epochs", protocol["epochs"])
            running_elapsed = now - started
            estimate, source = expected(name, current["steps"])
            epoch_text = (f"~epoch {min(epochs, int(running_elapsed / estimate * epochs))}/{epochs} ({source}, expected {duration(estimate)})"
                          if estimate else f"epoch ?/{epochs} ({source})")
            print(f"  Anchor accuracy {anchor_accuracy:.2f}%")
            print(f"  Running arm: {name} [{arm['rule']}, lr {arm['learning_rate']:g}] ({current['done'].__len__() + 1}/{len(current['arms'])}) | "
                  f"running {duration(running_elapsed)} | {epoch_text}")
        for name in current["done"]:
            record = read_json(current["dir"] / f"{name}.json")
            print(f"  done {name:28s} {record['status']:9s} {curve_text(record)}")
    remaining, unknown = 0., 0
    for item in plan:
        for name in item["arms"]:
            if name not in item["done"]:
                estimate, _ = expected(name, item["steps"])
                if estimate is None:
                    unknown += 1
                else:
                    remaining += estimate
    remaining = max(0., remaining - running_elapsed)
    print(f"Estimated remaining: ~{duration(remaining)}" + (f" plus {unknown} arm(s) without timing" if unknown else "") +
          " (arm time only; excludes per-cell setup)")
    if completions:
        print(f"\nLast {min(recent_count, len(completions))} completed arm records:")
        for stamp, cell, path in sorted(completions)[-recent_count:]:
            record = read_json(path)
            print(f"  {datetime.fromtimestamp(stamp):%H:%M} {cell:20s} {path.stem:28s} {record['status']:9s} {curve_text(record)}")
    try:
        gpu = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=5).stdout.strip()
        if gpu:
            print(f"\nGPU utilization, memory used, total: {gpu}")
    except (OSError, subprocess.SubprocessError):
        pass
    if log is not None and log.exists():
        with open(log, encoding="utf-8", errors="replace") as handle:
            tail = [line.rstrip() for line in handle.readlines()[-3:]]
        print("\nLog tail:")
        for line in tail:
            print(f"  {line[:200]}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", type=Path)
    parser.add_argument("--log", type=Path, help="runner stdout/stderr log to tail")
    parser.add_argument("--watch", type=float, default=0, help="refresh interval in seconds; 0 prints once")
    parser.add_argument("--reference", type=Path, default=ROOT / "runs/ocf_stage2a", help="completed screen used for early timing estimates")
    parser.add_argument("--recent", type=int, default=8)
    args = parser.parse_args()
    rates = reference_rates(args.reference if args.reference.exists() else None)
    while True:
        if args.watch:
            sys.stdout.write("\033[2J\033[H")
        render(args.run, args.log, rates, args.recent)
        sys.stdout.flush()
        if not args.watch:
            break
        try:
            time.sleep(args.watch)
        except KeyboardInterrupt:
            break


if __name__ == "__main__":
    main()
