"""Live demo: fine-tune a pretrained CNN on CIFAR-10 with OCF and DFA, printing accuracy after every epoch.

This runs the project's own runner (scripts/run_transfer_screen.py) unchanged, on the paper's selected settings for the
BP-tiny backbone and target seed 54; the wrapper only prints progress and draws a live plot. Training is deterministic,
so at the end each live curve is compared with the run recorded for the paper.

    .venv-gpu/Scripts/python.exe demo/live_finetune.py                 # OCF and DFA, 30 epochs (about 4 minutes on the RTX 5070)
    .venv-gpu/Scripts/python.exe demo/live_finetune.py --with-bp       # also backprop, for comparison
    .venv-gpu/Scripts/python.exe demo/live_finetune.py --no-plot       # terminal output only

Only the training partition is used (fine-tuning images plus the stopping and scoring halves); the protected
assessment partition and the official test set are never loaded.
"""

import argparse
from datetime import datetime
import importlib.util
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
spec = importlib.util.spec_from_file_location("run_transfer_screen", ROOT / "scripts" / "run_transfer_screen.py")
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)

BACKBONE = "bp_tiny_s1"
CELL = f"{BACKBONE}_pc500_t54"
# (label, arm name, protocol the arm was selected from, run holding the recorded curve)
ARMS = {"OCF": ("ocf_all_3e-05", "e2b_weak_relu.json", "runs/e2b_weak_relu_20261123"),
        "DFA": ("dfa_all_1e-06", "g_e2b_weak_relu.json", "runs/g_e2b_weak_relu_20261124"),
        "BP": ("bp_conv_0.0003", "e2b_weak_relu.json", "runs/e2b_weak_relu_20261123")}
RULE_LABEL = {"ocf": "OCF", "dfa": "DFA", "bp": "BP"}
COLOR = {"OCF": "#2a78d6", "DFA": "#eda100", "BP": "#eb6834", "probe": "#52514e"}


def build_protocol(labels, epochs):
    base = json.loads((ROOT / "configs/transfer/e2b_weak_relu.json").read_text(encoding="utf-8"))
    arms = []
    for label in labels:
        name, source, _ = ARMS[label]
        arm = next(a for a in json.loads((ROOT / "configs/transfer" / source).read_text(encoding="utf-8"))["arms"] if a["name"] == name)
        arms.append(dict(arm, epochs=epochs))
    backbone = next(b for b in base["backbones"] if b["name"] == BACKBONE)
    return dict(base, name="live_demo", purpose="Live classroom demo; not part of any study", arms=arms,
                backbones=[dict(backbone, alignment=False)], epochs=epochs, evaluation_epochs=list(range(epochs + 1)),
                health_diagnostics=False, training_evaluation=False, save_checkpoints=False)


class Live:
    """Prints one line per evaluated epoch and, if possible, updates a matplotlib window."""

    def __init__(self, plot):
        self.label, self.epoch, self.curves, self.probe = None, 0, {}, None
        self.plt = self.ax = None
        if plot:
            try:
                import matplotlib.pyplot as plt
                plt.ion()
                fig, ax = plt.subplots(figsize=(9, 5.5))
                ax.set(xlabel="epoch", ylabel="scoring-half accuracy (%)", title="Fine-tuning BP-tiny on CIFAR-10 (live)")
                ax.grid(alpha=.3)
                fig.tight_layout()
                plt.show(block=False)
                self.plt, self.ax = plt, ax
            except Exception as exc:  # no display: keep going in the terminal
                print(f"(live plot unavailable: {exc})")

    def redraw(self):
        if self.ax is None:
            return
        for line in list(self.ax.lines):
            line.remove()
        if self.probe is not None:
            self.ax.axhline(self.probe, color=COLOR["probe"], linestyle="--", linewidth=1.2, label="start (warmed readout)")
        for label, points in self.curves.items():
            xs, ys = zip(*points)
            self.ax.plot(xs, ys, color=COLOR[label], linewidth=2.2, marker="o", markersize=3, label=label)
        self.ax.set_ylim(0, 65)
        self.ax.legend(loc="lower left")
        self.plt.pause(0.01)

    def entry(self, metrics, scores, labels, halves):
        result = original_entry(metrics, scores, labels, halves)
        accuracy = 100 * result["halves"]["scoring"]["accuracy"]
        if self.label is None:
            self.probe = accuracy
            print(f"  warmed readout (linear probe start): {accuracy:5.2f}%", flush=True)
        else:
            bar = "#" * round(accuracy / 2)
            print(f"  {self.label:<3}  epoch {self.epoch:>2}   accuracy {accuracy:5.2f}%   {bar}", flush=True)
            self.curves.setdefault(self.label, []).append((self.epoch, accuracy))
            self.epoch += 1
        self.redraw()
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--with-bp", action="store_true", help="also fine-tune with backpropagation")
    parser.add_argument("--no-plot", action="store_true")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    labels = ["OCF", "DFA"] + (["BP"] if args.with_bp else [])
    out_dir = ROOT / "demo" / "live_runs" / datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    protocol_path = out_dir.with_suffix(".protocol.json")
    protocol_path.write_text(json.dumps(build_protocol(labels, args.epochs), indent=2), encoding="utf-8")

    live = Live(plot=not args.no_plot)
    global original_entry
    original_entry = runner.evaluation_entry
    runner.evaluation_entry = live.entry
    original_warm, original_run = runner.warm_head, runner.run_arm

    def warm(*a, **k):
        print("Training a fresh readout on the frozen backbone (linear probe warm-up, 30 epochs)...", flush=True)
        return original_warm(*a, **k)

    def run(arm, *a, **k):
        label = RULE_LABEL[arm["rule"]]
        how = {"OCF": "error broadcast through F_k = Cov(y_hat, h_k); first computing F_k from 5,000 training images",
               "DFA": "error broadcast through fixed random matrices B_k",
               "BP": "standard backpropagation"}[label]
        print(f"\n=== {label}: {how} ===", flush=True)
        live.label, live.epoch, start = label, 0, time.time()
        record = original_run(arm, *a, **k)
        live.label = None
        print(f"=== {label} finished in {time.time() - start:.0f} s ===", flush=True)
        return record

    runner.warm_head, runner.run_arm = warm, run
    print(f"Backbone: BP-tiny, pretrained on CIFAR-100 (source accuracy 14.9%)\n"
          f"Target:   CIFAR-10, 500 training images per class, scored on 5,000 held-apart training images\n"
          f"Methods:  {', '.join(labels)}; {args.epochs} epochs each; settings selected in the paper\n", flush=True)
    sys.argv = ["run_transfer_screen.py", "--protocol", str(protocol_path), "--output", str(out_dir), "--device", args.device]
    runner.main()

    print("\nSummary (scoring-half accuracy, %):")
    print(f"  {'method':<6}{'start':>8}{'final':>8}{'best':>8}   recorded run at the same epoch")
    for label in labels:
        points = live.curves.get(label, [])
        if not points:
            continue
        final_epoch, final = points[-1]
        name, _, run_dir = ARMS[label]
        recorded = json.loads((ROOT / run_dir / "cells" / CELL / f"{name}.json").read_text(encoding="utf-8"))["curve"].get(str(final_epoch))
        same = f"{100 * recorded['halves']['scoring']['accuracy']:.2f}" if recorded else "n/a"
        print(f"  {label:<6}{points[0][1]:8.2f}{final:8.2f}{max(y for _, y in points):8.2f}   {same}")
    print(f"\nRun records: {out_dir.relative_to(ROOT).as_posix()}")
    if live.plt is not None:
        live.plt.ioff()
        live.plt.show()


if __name__ == "__main__":
    main()
