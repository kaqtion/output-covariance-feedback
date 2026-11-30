"""Write the G, D and T2 configs declared in docs/FOLLOWUP_PROTOCOL_20261124.md.

G  (``g_*``):   the 7 grid-extension arms on every E2b/S backbone, target seed 54 (+ ``bp_fc3_0.001`` on strong CIFAR-10).
D  (``d2000_*``): all 25 arms on bp_tiny_s1 and bp_strong_s1, CIFAR-10, 2,000 images per class, seed 54.
T2 (``t43_*``):  all 25 arms on every E2b/S backbone, target seed 43 (+ the three ``bp_fc3`` arms on strong CIFAR-10).
Every other setting is copied from the E2b configs (float32_stats64, no KP).
"""

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_transfer_screen import validate  # noqa: E402

E2B = ("e2b_weak_relu", "e2b_strong_relu", "e2b_weak_leaky01", "e2b_strong_leaky01", "s_svhn_relu", "s_svhn_leaky01")
STRONG_CIFAR = ("e2b_strong_relu", "e2b_strong_leaky01")
FROZEN = ["conv1", "conv2", "conv3"]


def arm(row):
    return dict(row, epochs=40, weight_decay=0.0)


EXTENSION = [arm(dict(name="bp_conv_3e-05", rule="bp", learning_rate=1e-4, layer_learning_rates=dict(conv1=3e-5, conv2=3e-5, conv3=3e-5))),
             arm(dict(name="bp_conv_0.003", rule="bp", learning_rate=1e-4, layer_learning_rates=dict(conv1=3e-3, conv2=3e-3, conv3=3e-3))),
             arm(dict(name="ocf_all_3e-06", rule="ocf", learning_rate=3e-6)),
             arm(dict(name="ocf_fc3_3e-05", rule="ocf", learning_rate=3e-5, frozen_layers=FROZEN)),
             arm(dict(name="ocf_fc3_0.001", rule="ocf", learning_rate=1e-3, frozen_layers=FROZEN)),
             arm(dict(name="dfa_all_1e-06", rule="dfa", learning_rate=1e-6)),
             arm(dict(name="local_all_0.001", rule="local", learning_rate=1e-3))]
BP_FC3 = {rate: arm(dict(name=f"bp_fc3_{label}", rule="bp", learning_rate=rate, frozen_layers=FROZEN))
          for rate, label in ((1e-4, "1e-4"), (3e-4, "3e-4"), (1e-3, "0.001"))}


def write(name, protocol, arms, purpose, **changes):
    protocol = dict(protocol, name=f"{name}_20261124", arms=arms, purpose=purpose, **changes)
    validate(protocol)
    names = [a["name"] for a in arms]
    assert len(names) == len(set(names)), name
    (ROOT / "configs/transfer" / f"{name}.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
    print(f"configs/transfer/{name}.json", len(arms), "arms x", len(protocol["backbones"]), "backbones")


def main():
    declared = "declared 24 Nov 2026 in docs/FOLLOWUP_PROTOCOL_20261124.md; stopping-half selection, scoring selects nothing."
    for group in E2B:
        base = json.loads((ROOT / "configs/transfer" / f"{group}.json").read_text(encoding="utf-8"))
        assert base["target_seeds"] == [54] and base["subset_per_class"] == [500] and base["precision"] == "float32_stats64"
        original = base["arms"]
        strong = group in STRONG_CIFAR
        write(f"g_{group}", base, EXTENSION + ([BP_FC3[1e-3]] if strong else []), "G grid extension, " + declared)
        write(f"t43_{group}", base, original + EXTENSION + (list(BP_FC3.values()) if strong else []),
              "T2 second target seed, " + declared, target_seeds=[43])
        if group in ("e2b_weak_relu", "e2b_strong_relu"):
            keep = {"e2b_weak_relu": "bp_tiny_s1", "e2b_strong_relu": "bp_strong_s1"}[group]
            write(f"d2000_{group}", base, original + EXTENSION, "D data scale (2,000 per class), " + declared,
                  subset_per_class=[2000], backbones=[b for b in base["backbones"] if b["name"] == keep])


if __name__ == "__main__":
    main()
