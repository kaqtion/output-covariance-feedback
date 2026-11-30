"""T2 readings (docs/FOLLOWUP_PROTOCOL_20261124.md): pool two target seeds' summaries from ``summarize_e2b.py``.

Per backbone and comparator X: Δ = OCF − X (scoring-half accuracy points) in each seed, its two-seed mean, the
win/tie/loss reading of the mean (±0.5) and whether the seeds agree in sign. The control (OCF fc3 only − BP fc3 only)
is treated the same way. Strong ReLU backbones: mean of the per-source-seed two-seed means, with a 95% t interval
(df = 2). C3 and C8 use the E2b rules on the two-seed means. Writes ``pooled.json`` and ``pooled.md``.
"""

import argparse
import json
import math
from pathlib import Path
import statistics
import sys

COMPARATORS = ("DFA", "Local losses", "BP (reference)", "Linear probe")
CONTROL = ("OCF fc3 only", "BP fc3 only")
T_975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776}
STRONG_RELU = ("bp_strong_s1", "bp_strong_s2", "bp_strong_s3")


def reading(delta):
    delta = round(delta, 6)  # accuracies are exact multiples of 1/n; keep |Δ| = 0.5 a tie despite float error
    return "win" if delta > .5 else "loss" if delta < -.5 else "tie"


def deltas(summary):
    """backbone -> {comparison: Δ points} from one summary's selections."""
    out = {}
    for backbone, methods in summary["selections"].items():
        if "OCF" not in methods:
            continue
        row = {x: 100 * (methods["OCF"]["scoring"] - methods[x]["scoring"]) for x in COMPARATORS if x in methods}
        if all(m in methods for m in CONTROL):
            row["Control: OCF fc3 − BP fc3"] = 100 * (methods[CONTROL[0]]["scoring"] - methods[CONTROL[1]]["scoring"])
        out[backbone] = row
    return out


def pool(first, second):
    a, b = deltas(first), deltas(second)
    if set(a) != set(b):
        raise AssertionError(f"Backbones differ between seeds: {sorted(set(a) ^ set(b))}")
    table = {}
    for backbone in a:
        if set(a[backbone]) != set(b[backbone]):
            raise AssertionError(f"{backbone}: comparisons differ between seeds")
        table[backbone] = {x: dict(seeds=[a[backbone][x], b[backbone][x]], mean=(a[backbone][x] + b[backbone][x]) / 2,
                                   reading=reading((a[backbone][x] + b[backbone][x]) / 2),
                                   signs_agree=(a[backbone][x] > 0) == (b[backbone][x] > 0)) for x in a[backbone]}
    strong = [s for s in STRONG_RELU if s in table]
    pooled = {}
    for x in table[strong[0]] if strong else ():
        values = [table[s][x]["mean"] for s in strong]
        mean = statistics.mean(values)
        half = T_975[len(values) - 1] * statistics.stdev(values) / math.sqrt(len(values)) if len(values) > 1 else None
        pooled[x] = dict(backbones=strong, mean=mean, t95=None if half is None else [mean - half, mean + half])
    dfa = [table[k]["DFA"]["reading"] for k in table if "DFA" in table[k]]
    c3 = dict(no_loss=all(r != "loss" for r in dfa), wins=dfa.count("win"), backbones=len(dfa),
              supported=bool(dfa) and all(r != "loss" for r in dfa) and dfa.count("win") >= len(dfa) / 2)
    strong_all = [k for k in table if k.startswith("bp_strong")]
    local_losses_on_strong = sum(table[k]["Local losses"]["reading"] == "loss" for k in strong_all if "Local losses" in table[k])
    c8 = {k: table[k]["BP (reference)"]["reading"] for k in table if "BP (reference)" in table[k]}
    return dict(per_backbone=table, strong_relu_pooled=pooled, c3=c3,
                local_beats_ocf_on_strong=dict(losses=local_losses_on_strong, strong_backbones=len(strong_all),
                                               applies=local_losses_on_strong > len(strong_all) / 2),
                c8=c8)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=Path, help="seed-54 e2b_summary.json (grid-extended)")
    parser.add_argument("second", type=Path, help="seed-43 e2b_summary.json")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    result = pool(*(json.loads(p.read_text(encoding="utf-8")) for p in (args.first, args.second)))
    result["inputs"] = [args.first.as_posix(), args.second.as_posix()]
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "pooled.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    lines = ["# Two-target-seed readings (OCF − X, scoring-half points; seeds 54 and 43)", "",
             "| Backbone | Comparison | Seed 54 | Seed 43 | Mean | Reading | Signs agree |", "| --- | --- | ---: | ---: | ---: | --- | :-: |"]
    for backbone, row in result["per_backbone"].items():
        for x, v in row.items():
            lines.append(f"| {backbone} | {x} | {v['seeds'][0]:+.2f} | {v['seeds'][1]:+.2f} | {v['mean']:+.2f} | {v['reading']} | "
                         f"{'yes' if v['signs_agree'] else 'no'} |")
    lines += ["", "## Strong ReLU pooled (mean of two-seed means, t95 across source seeds)", ""]
    lines += [f"- OCF − {x.replace('Control: OCF fc3 − BP fc3', 'BP fc3 (OCF fc3)')}: {v['mean']:+.2f}"
              + (f" [{v['t95'][0]:+.2f}, {v['t95'][1]:+.2f}]" if v["t95"] else "") for x, v in result["strong_relu_pooled"].items()]
    c3, local = result["c3"], result["local_beats_ocf_on_strong"]
    lines += ["", f"## C3 (vs DFA): {'SUPPORTED' if c3['supported'] else 'NOT SUPPORTED'} "
                  f"(won {c3['wins']}/{c3['backbones']}, no loss: {c3['no_loss']})",
              f"## Local losses beat OCF on strong backbones: {'yes' if local['applies'] else 'no'} "
              f"({local['losses']}/{local['strong_backbones']} losses)",
              "## C8 (OCF vs BP): " + ", ".join(f"{k} {v}" for k, v in result["c8"].items())]
    (args.output / "pooled.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
