"""P0 gate: does any anchor predictor rank the convolutional outcomes already measured?

Outcome variable, fixed from previously published results before this script was written. It is the
convolutional contribution, how much each rule gains from adapting conv1-conv3 rather than fc3 alone:

    delta_conv(backbone) = (OCF's gain from the convolutions) - (BP's gain from the convolutions)

    EBD s1/s2/s3   +1.71   docs/OCF_REGIME_CHECK_20260917.md, check C (OCF +5.47, BP +3.76)
    BP  s1/s2/s3   -1.39   docs/OCF_FC3_BP_FOLLOWUP_RESULTS.md (BP +1.44, OCF +0.05)
    leaky03 s1     -1.53   docs/OCF_COMPATIBILITY_DIAGNOSTICS_20260917.md (OCF -1.35, BP +0.18)

Only the EBD group is positive, and the two negative groups are close to each other, so a useful
predictor has to place the three EBD backbones on one side of the other four. These outcomes come
from different protocols and horizons and are group-level for BP and leaky, which is why P1
re-measures them uniformly; they are good enough to eliminate a predictor, not to fit one.

Declared criterion, fixed before the predictor values were read:

  A predictor SEPARATES at a block if all three EBD values fall strictly on one side of all four
  non-EBD values at that block. A predictor SURVIVES if it separates at conv2 and at conv3, the two
  blocks the outcome is about.

With three against four, perfect separation alone would arise by chance with probability 2/35 for a
single predictor, and several predictors are screened here, so surviving means "not yet eliminated",
never "established". Failing is the informative direction: it eliminates that predictor.
"""

import argparse
import json
from itertools import combinations
from pathlib import Path

OUTCOME = {"ebd_s1": 1.71, "ebd_s2": 1.71, "ebd_s3": 1.71,
           "bp_s1": -1.39, "bp_s2": -1.39, "bp_s3": -1.39, "leaky03_s1": -1.53}
POSITIVE = {name for name, value in OUTCOME.items() if value > 0}
BLOCKS = ("conv1", "conv2", "conv3", "fc3")
REQUIRED = ("conv2", "conv3")
PREDICTORS = ("ocf_vs_mean_jacobian", "ocf_vs_preconditioned", "stein_residual", "preconditioning_rotation",
              "cross_path_mass", "spectrum.effective_rank", "spectrum.stable_rank",
              "spectrum.condition_number", "spectrum.top_eigenvalue_share")


def value(block, key):
    if key.startswith("spectrum."):
        return block["spectrum"][key.split(".", 1)[1]]
    return block[key]


def separates(values):
    """True when the positive-outcome backbones lie strictly on one side of the rest."""
    hot = [v for name, v in values.items() if name in POSITIVE]
    cold = [v for name, v in values.items() if name not in POSITIVE]
    if not hot or not cold:
        return False
    return min(hot) > max(cold) or max(hot) < min(cold)


def spearman(pairs):
    xs, ys = [p[0] for p in pairs], [p[1] for p in pairs]
    rank = lambda v: [sorted(v).index(x) + (sum(1 for y in v if y == x) - 1) / 2 for x in v]
    rx, ry = rank(xs), rank(ys)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** .5
    return num / den if den else 0.


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    results = json.loads((args.run / "results.json").read_text(encoding="utf-8"))
    backbones = results["backbones"]
    missing = set(OUTCOME) - set(backbones)
    if missing:
        raise SystemExit(f"Predictor pass is missing backbones with declared outcomes: {sorted(missing)}")

    report = dict(outcome=OUTCOME, criterion=__doc__, predictors={})
    order = sorted(backbones, key=lambda n: -OUTCOME[n])
    for key in PREDICTORS:
        entry = dict(blocks={}, separates_at=[], survives=False)
        for block in BLOCKS:
            values = {name: value(backbones[name]["blocks"][block], key) for name in OUTCOME}
            ok = separates(values)
            entry["blocks"][block] = dict(values=values, separates=ok,
                                          spearman=spearman([(values[n], OUTCOME[n]) for n in OUTCOME]))
            if ok:
                entry["separates_at"].append(block)
        entry["survives"] = all(b in entry["separates_at"] for b in REQUIRED)
        report["predictors"][key] = entry

    width = max(len(k) for k in PREDICTORS) + 2
    print(f"Outcome delta_conv: " + "  ".join(f"{n}={OUTCOME[n]:+.2f}" for n in order))
    for block in BLOCKS:
        mark = " (required)" if block in REQUIRED else ""
        print(f"\n--- {block}{mark} ---")
        print(" " * width + "".join(f"{n:>12}" for n in order) + "   sep   rho")
        for key in PREDICTORS:
            e = report["predictors"][key]["blocks"][block]
            row = "".join(f"{e['values'][n]:>12.4g}" for n in order)
            print(f"{key:<{width}}{row}   {'YES' if e['separates'] else ' . '}  {e['spearman']:+.2f}")
    survivors = [k for k in PREDICTORS if report["predictors"][k]["survives"]]
    print("\nSurvives at conv2 and conv3: " + (", ".join(survivors) if survivors else "NONE — P0 gate fails"))
    out = args.run / "ranking.json"
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
