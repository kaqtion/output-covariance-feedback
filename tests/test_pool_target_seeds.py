import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("pool_target_seeds", ROOT / "scripts" / "pool_target_seeds.py")
pool_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pool_module)


def summary(values):
    """values: backbone -> {method: scoring accuracy}."""
    return {"selections": {b: {m: {"scoring": s} for m, s in methods.items()} for b, methods in values.items()}}


def methods(ocf, dfa, local, bp, probe, ocf_fc3=None, bp_fc3=None):
    row = {"OCF": ocf, "DFA": dfa, "Local losses": local, "BP (reference)": bp, "Linear probe": probe}
    if ocf_fc3 is not None:
        row.update({"OCF fc3 only": ocf_fc3, "BP fc3 only": bp_fc3})
    return row


def test_two_seed_means_readings_and_strong_interval():
    first = summary({f"bp_strong_s{i}": methods(.70, .65, .70, .70, .68, .70, .70) for i in (1, 2, 3)} | {"bp_tiny_s1": methods(.52, .44, .55, .51, .44)})
    second = summary({f"bp_strong_s{i}": methods(.71, .66, .69, .72, .69, .71, .72) for i in (1, 2, 3)} | {"bp_tiny_s1": methods(.53, .45, .56, .51, .45)})
    result = pool_module.pool(first, second)
    tiny = result["per_backbone"]["bp_tiny_s1"]
    assert tiny["DFA"]["mean"] == pytest.approx(8.0) and tiny["DFA"]["reading"] == "win" and tiny["DFA"]["signs_agree"]
    assert tiny["Local losses"]["reading"] == "loss"
    strong = result["per_backbone"]["bp_strong_s1"]
    assert strong["BP (reference)"]["seeds"] == pytest.approx([0.0, -1.0]) and strong["BP (reference)"]["reading"] == "tie"
    assert strong["Control: OCF fc3 − BP fc3"]["mean"] == pytest.approx(-0.5)
    pooled = result["strong_relu_pooled"]["DFA"]
    assert pooled["mean"] == pytest.approx(5.0) and pooled["t95"] == pytest.approx([5.0, 5.0])
    assert result["c3"]["supported"] and result["c3"]["wins"] == 4
    assert not result["local_beats_ocf_on_strong"]["applies"]


def test_mismatched_backbones_are_refused():
    with pytest.raises(AssertionError):
        pool_module.pool(summary({"a": methods(.5, .4, .5, .5, .4)}), summary({"b": methods(.5, .4, .5, .5, .4)}))
