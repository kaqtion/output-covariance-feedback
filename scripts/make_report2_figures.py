"""Figures and aggregate numbers for the final report (report2/), computed from the locked follow-up summaries.

Inputs (all written before the 25 Nov lock; nothing here selects anything):
  runs/g_e2b_summary_20261124, runs/t43_e2b_summary_20261124   CIFAR-10, target seeds 54 (extended grid) and 43
  runs/g_s_summary_20261124,   runs/t43_s_summary_20261124     SVHN, seeds 54 and 43
  runs/d2000_summary_20261124                                   2,000 images per class, seed 54
  runs/assessment_20261125/assessment_results.json              held-out read under lock_20261125
  runs/e3_g_corruptions_20261124/e3_corruptions.json            corruption robustness
Writes report2/figures/*.pdf and report2/numbers.json.
"""

import json
from pathlib import Path
import statistics

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "report2"
FIG = OUT / "figures"
METHODS = ("Linear probe", "BP (reference)", "OCF", "DFA", "Local losses")
SHORT = {"Linear probe": "Linear probe", "BP (reference)": "BP", "OCF": "OCF", "DFA": "DFA", "Local losses": "Local losses",
         "BP fc3 only": "BP fc3-only", "OCF fc3 only": "OCF fc3-only", "OCF all layers": "OCF all-layer"}
# Reference palette (dataviz skill, light mode), fixed order; markers give a second, non-colour cue.
COLOR = {"OCF": "#2a78d6", "BP (reference)": "#eb6834", "Local losses": "#1baf7a", "DFA": "#eda100", "Linear probe": "#52514e"}
MARKER = {"OCF": "o", "BP (reference)": "s", "Local losses": "^", "DFA": "v", "Linear probe": "D"}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
CIFAR_ORDER = ("bp_tiny_s1", "ebd_s1", "bp_s1", "bp_leaky01_s1", "bp_strong_s1", "bp_strong_s2", "bp_strong_s3", "bp_strong_leaky01_s1")
SVHN_ORDER = ("bp_tiny_s1", "bp_s1", "bp_leaky01_s1", "bp_strong_s1", "bp_strong_leaky01_s1")
LABEL = {"bp_tiny_s1": "BP-tiny", "ebd_s1": "EBD", "bp_s1": "BP", "bp_leaky01_s1": "BP-leaky", "bp_strong_s1": "Strong-1",
         "bp_strong_s2": "Strong-2", "bp_strong_s3": "Strong-3", "bp_strong_leaky01_s1": "Strong-leaky"}

plt.rcParams.update({"font.family": "serif", "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "axes.linewidth": 0.6,
                     "pdf.fonttype": 42, "lines.linewidth": 1.4})


def load(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def summary(name):
    return load(f"runs/{name}/e2b_summary.json")


def style(ax, grid_axis="x"):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)


def arm_record(row):
    """The arm's JSON record next to its selected checkpoint: runs/<run>/cells/<cell>/<arm>.json."""
    ckpt = Path(row["checkpoint"])
    return load((ckpt.parent.parent.parent / f"{row['arm']}.json").as_posix())


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    s = {k: summary(v) for k, v in dict(c54="g_e2b_summary_20261124", c43="t43_e2b_summary_20261124", s54="g_s_summary_20261124",
                                        s43="t43_s_summary_20261124", d2000="d2000_summary_20261124").items()}
    numbers = {}

    # ---- backbone source accuracies
    numbers["source_accuracy"] = {b: 100 * s["c54"]["backbones"][b]["source_development_accuracy"] for b in CIFAR_ORDER}

    # ---- five metrics, mean over backbones x seeds (scoring half)
    def five(keys, order):
        out = {}
        for m in METHODS + ("BP fc3 only",):
            rows = [s[k]["selections"][b][m] for k in keys for b in order if m in s[k]["selections"][b]]
            if rows:
                out[m] = {met: 100 * statistics.mean(r["metrics"][met] for r in rows)
                          for met in ("accuracy", "macro_precision", "macro_recall", "macro_f1", "macro_auc")} | {"n": len(rows)}
        return out
    numbers["five_metrics"] = {"cifar10": five(("c54", "c43"), CIFAR_ORDER), "svhn": five(("s54", "s43"), SVHN_ORDER),
                               "cifar10_strong": five(("c54", "c43"), CIFAR_ORDER[4:])}

    # ---- per-backbone two-seed mean accuracy (scoring), all methods
    def table(keys, order):
        return {b: {m: statistics.mean(100 * s[k]["selections"][b][m]["scoring"] for k in keys)
                    for m in METHODS + ("BP fc3 only", "OCF fc3 only", "OCF all layers") if m in s[keys[0]]["selections"][b]}
                for b in order}
    numbers["accuracy_cifar10"] = table(("c54", "c43"), CIFAR_ORDER)
    numbers["accuracy_svhn"] = table(("s54", "s43"), SVHN_ORDER)
    numbers["ocf_variant"] = {k: {b: s[k]["selections"][b]["OCF"]["arm"] for b in s[k]["selections"]} for k in ("c54", "c43", "s54", "s43", "d2000")}

    # ---- held-out five metrics (assessment partition), mean over backbones x seeds
    held = load("runs/assessment_20261125/assessment_results.json")["results"]
    def held_five(summaries, method):
        rows = [r["assessment"] for r in held if r["summary"].split("/")[1] in summaries and r["method"] == method]
        return {met: 100 * statistics.mean(r[met] for r in rows) for met in ("accuracy", "macro_precision", "macro_recall", "macro_f1", "macro_auc")} | {"n": len(rows)}
    numbers["held_out_five"] = {t: {m: held_five(names, m) for m in METHODS}
                                for t, names in dict(cifar10=("g_e2b_summary_20261124", "t43_e2b_summary_20261124"),
                                                     svhn=("g_s_summary_20261124", "t43_s_summary_20261124")).items()}

    # ---- compute cost: CIFAR-10 seed-43 runs (every arm, run sequentially on one GPU)
    cost = {}
    for run in ("t43_e2b_weak_relu_20261124", "t43_e2b_strong_relu_20261124", "t43_e2b_weak_leaky01_20261124", "t43_e2b_strong_leaky01_20261124"):
        for path in (ROOT / "runs" / run / "cells").glob("*/*.json"):
            if path.name == "anchor.json":
                continue
            rec = json.loads(path.read_text(encoding="utf-8"))
            if rec.get("status") != "completed" or not rec.get("train_seconds"):
                continue
            arm = rec["arm"]
            scope = "fc3" if arm.get("frozen_layers") else "all"
            key = f"{arm['rule']}_{scope}"
            cost.setdefault(key, dict(sec_per_epoch=[], peak_mib=[], feedback_sec=[]))
            cost[key]["sec_per_epoch"].append(rec["train_seconds"] / rec["epochs_completed"])
            cost[key]["peak_mib"].append(rec["peak_allocated_mib"])
            fb = rec.get("feedback_seconds") or {}
            if isinstance(fb, dict) and fb:
                cost[key]["feedback_sec"].append(sum(v for v in fb.values() if isinstance(v, (int, float))))
    numbers["cost"] = {k: dict(arms=len(v["sec_per_epoch"]), median_sec_per_epoch=statistics.median(v["sec_per_epoch"]),
                               median_peak_mib=statistics.median(v["peak_mib"]),
                               median_feedback_sec=statistics.median(v["feedback_sec"]) if v["feedback_sec"] else None)
                       for k, v in sorted(cost.items())}

    # ---- displacement at selection (seed 54)
    numbers["displacement"] = {t: {b: {m: s[k]["selections"][b][m]["displacement"] for m in ("BP (reference)", "OCF all layers", "DFA", "Local losses")}
                                   for b in order}
                               for t, k, order in (("cifar10", "c54", CIFAR_ORDER), ("svhn", "s54", SVHN_ORDER))}

    # ---- E3
    e3 = load("runs/e3_g_corruptions_20261124/e3_corruptions.json")
    numbers["e3"] = {b: dict(bp_drop=e3["results"][b]["BP (reference)"]["drop_points"], ocf_drop=e3["results"][b]["OCF"]["drop_points"],
                             gap=v["bp_drop_minus_ocf_drop"], reading=v["reading"],
                             mean_corrupted={m: 100 * e3["results"][b][m]["mean_corrupted"] for m in e3["results"][b]})
                     for b, v in e3["readings"].items()}
    numbers["e3_c7"] = e3["c7"]

    # ---- pooled readings
    numbers["pooled"] = {"cifar10": load("runs/t2_pooled_cifar10_20261124/pooled.json"), "svhn": load("runs/t2_pooled_svhn_20261124/pooled.json")}
    (OUT / "numbers.json").write_text(json.dumps(numbers, indent=2) + "\n", encoding="utf-8")

    # ================= Figure: OCF − X two-seed differences (forest-style dot plot) =================
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.45), gridspec_kw=dict(width_ratios=[8, 5.6], wspace=0.32))
    for ax, (target, order) in zip(axes, (("cifar10", CIFAR_ORDER), ("svhn", SVHN_ORDER))):
        per = numbers["pooled"][target]["per_backbone"]
        comps = [("BP (reference)", "BP (reference)", -0.17), ("Local losses", "Local losses", 0.17)]
        ax.axvspan(-0.5, 0.5, color="#f1f0ec", zorder=0)
        ax.axvline(0, color=MUTED, linewidth=0.6)
        for comp, key, off in comps:
            for i, b in enumerate(order):
                y = len(order) - 1 - i + off
                seeds, mean = per[b][key]["seeds"], per[b][key]["mean"]
                ax.plot(seeds, [y, y], color=COLOR[comp], linewidth=1.0, alpha=0.55, zorder=2)
                ax.scatter(seeds, [y, y], s=7, color=COLOR[comp], alpha=0.55, linewidths=0, zorder=3)
                ax.scatter([mean], [y], s=26, marker=MARKER[comp], color=COLOR[comp], edgecolors="white", linewidths=0.6, zorder=4,
                           label=f"OCF − {SHORT[comp]}" if i == 0 else None)
        ax.set_yticks(range(len(order)), [LABEL[b] for b in reversed(order)])
        ax.set_title("CIFAR-100 → CIFAR-10" if target == "cifar10" else "CIFAR-100 → SVHN", color=INK)
        ax.set_xlabel("OCF − comparator (accuracy points)")
        style(ax)
        if target == "cifar10":
            ax.set_xlim(-7, 3)
            ax.axhline(3.5, color=GRID, linewidth=0.8)
        else:
            ax.set_xlim(-11.5, 1.5)
    axes[0].legend(loc="lower left", frameon=False, handletextpad=0.2)
    fig.savefig(FIG / "fig_deltas.pdf", bbox_inches="tight")
    plt.close(fig)

    # ================= Figure: data scale (slope chart) =================
    fig, axes = plt.subplots(1, 2, figsize=(3.5, 2.25), sharey=False, gridspec_kw=dict(wspace=0.35))
    for ax, b in zip(axes, ("bp_tiny_s1", "bp_strong_s1")):
        lo, hi = s["c54"]["selections"][b], s["d2000"]["selections"][b]
        for m in METHODS:
            a, c = 100 * lo[m]["scoring"], 100 * hi[m]["scoring"]
            ax.plot([0, 1], [a, c], color=COLOR[m], marker=MARKER[m], markersize=4, markeredgecolor="white", markeredgewidth=0.5,
                    label=SHORT[m])
        ax.set_xticks([0, 1], ["500", "2,000"])
        ax.set_xlim(-0.2, 1.2)
        ax.set_xlabel("images per class")
        ax.set_title(LABEL[b], color=INK)
        style(ax, "y")
    axes[0].set_ylabel("scoring-half accuracy (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.2), columnspacing=0.8)
    fig.savefig(FIG / "fig_scale.pdf", bbox_inches="tight")
    plt.close(fig)

    # ================= Figure: learning curves of the selected arms =================
    panels = (("c54", "bp_tiny_s1", "CIFAR-10, BP-tiny"), ("c54", "bp_strong_s1", "CIFAR-10, Strong-1"), ("s54", "bp_strong_s1", "SVHN, Strong-1"))
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.0), gridspec_kw=dict(wspace=0.28))
    for ax, (k, b, title) in zip(axes, panels):
        sel = s[k]["selections"][b]
        for m in METHODS:
            rec = arm_record(sel[m])
            epochs = sorted(int(e) for e in rec["curve"])
            acc = [100 * rec["curve"][str(e)]["halves"]["scoring"]["accuracy"] for e in epochs]
            ax.plot(epochs, acc, color=COLOR[m], label=SHORT[m])
            ax.scatter([sel[m]["epoch"]], [100 * sel[m]["scoring"]], s=16, marker=MARKER[m], color=COLOR[m], edgecolors="white",
                       linewidths=0.5, zorder=4)
        ax.set_title(title, color=INK)
        ax.set_xlabel("epoch")
        style(ax, "y")
    axes[0].set_ylabel("scoring-half accuracy (%)")
    handles, labels = [], []
    for ax in axes:
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l not in labels:
                handles.append(h)
                labels.append(l)
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.2))
    fig.savefig(FIG / "fig_curves.pdf", bbox_inches="tight")
    plt.close(fig)

    # ================= Figure: relative weight displacement per layer =================
    layers = ("conv1", "conv2", "conv3", "fc3")
    disp_methods = (("BP (reference)", "BP"), ("OCF all layers", "OCF (all-layer)"), ("Local losses", "Local losses"), ("DFA", "DFA"))
    dcolor = {"BP (reference)": COLOR["BP (reference)"], "OCF all layers": COLOR["OCF"], "Local losses": COLOR["Local losses"], "DFA": COLOR["DFA"]}
    dmark = {"BP (reference)": "s", "OCF all layers": "o", "Local losses": "^", "DFA": "v"}
    fig, axes = plt.subplots(1, 2, figsize=(3.5, 2.1), sharey=True, gridspec_kw=dict(wspace=0.12))
    for ax, (t, b, title) in zip(axes, (("cifar10", "bp_tiny_s1", "CIFAR-10, BP-tiny"), ("svhn", "bp_strong_s1", "SVHN, Strong-1"))):
        d = numbers["displacement"][t][b]
        for j, (m, name) in enumerate(disp_methods):
            xs = [i + (j - 1.5) * 0.17 for i in range(len(layers))]
            ys = [max(d[m][layer], 1e-3) for layer in layers]
            ax.scatter(xs, ys, s=18, marker=dmark[m], color=dcolor[m], edgecolors="white", linewidths=0.5, label=name, zorder=3)
        ax.set_yscale("log")
        ax.set_xticks(range(len(layers)), ["Conv1", "Conv2", "Conv3", "FC3"])
        ax.set_title(title, color=INK)
        style(ax, "y")
    axes[0].set_ylabel(r"relative displacement $D_k$")
    axes[0].legend(loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(1.05, -0.13), columnspacing=0.8, handletextpad=0.1)
    fig.savefig(FIG / "fig_displacement.pdf", bbox_inches="tight")
    plt.close(fig)
    print(json.dumps({k: numbers[k] for k in ("five_metrics", "held_out_five", "cost")}, indent=1))


if __name__ == "__main__":
    main()
