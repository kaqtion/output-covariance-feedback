from copy import deepcopy
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from ebd_credit.contribution_study import capacity_gate, merged_batches, select_epoch, select_recipe, validate, report
from ebd_credit.state import load_checkpoint, tree_hash

ROOT = Path(__file__).resolve().parents[1]


def row(stopping, scoring, training):
    return dict(stopping=dict(accuracy=stopping), scoring=dict(accuracy=scoring), training=dict(task_loss=training))


def test_zero_epoch_and_recipe_selection_and_gate_ignore_scoring():
    curve = {"0": row(.5, .1, .1), "2": row(.5, .9, .08)}
    assert select_epoch(curve) == "0"
    first = dict(status="completed", arm=dict(name="a", learning_rate=.0001), selected_epoch=2,
                 curve={"2": row(.8, .1, .04)})
    second = dict(status="completed", arm=dict(name="b", learning_rate=.001), selected_epoch=2,
                  curve={"2": row(.7, .99, .01)})
    assert select_recipe([first, second]) == first
    anchor = row(.5, .4, .1)
    controls = {"frozen": dict(stopping_accuracy=.75)}
    result = capacity_gate([first, second], anchor, controls)
    assert result["passed"]
    changed = deepcopy(first)
    changed["curve"]["2"]["scoring"]["accuracy"] = 0.
    assert capacity_gate([changed, second], anchor, controls) == result
    controls["frozen"]["stopping_accuracy"] = .81
    assert not capacity_gate([first], anchor, controls)["passed"]
    assert not capacity_gate([dict(status="failed_nonfinite")], anchor, controls)["passed"]


def test_merge_tail_uses_every_example_once_and_is_paired():
    batches = merged_batches(5000, 64, seed=43, epoch=1)
    assert len(batches[-1]) == 72 and len(batches) == 78
    assert torch.equal(torch.cat(batches).sort().values, torch.arange(5000))
    repeated = merged_batches(5000, 64, seed=43, epoch=1)
    assert all(torch.equal(a, b) for a, b in zip(batches, repeated))


def test_protocol_rejects_implicit_algorithm_changes():
    protocol = json.loads((ROOT / "configs/contribution/isolated_screen.json").read_text())
    validate(protocol)
    for key, value in (("coupling", .1), ("batch_norm", "train"), ("phase", "joint"),
                       ("batch_size", 32), ("rules", ["bp", "own_raw"]), ("weight_decay", .01)):
        with pytest.raises(ValueError):
            validate(dict(protocol, **{key: value}))


def test_end_to_end_smoke_and_frozen_state_and_predictions(tmp_path):
    spec = importlib.util.spec_from_file_location("contribution_runner", ROOT / "scripts/run_contribution_study.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    result = module.smoke(tmp_path / "smoke", "cpu")
    run = tmp_path / "smoke/study"
    assert len(result["selected_metrics"]) == 5 and not result["failures"]
    manifest = json.loads((run / "manifest.json").read_text())
    assert manifest["assessment_used"] is False and manifest["official_test_used"] is False
    cache = json.loads((run / "cache_provenance.json").read_text())
    sets = [set(r["sample_ids"]) for r in cache["splits"].values()]
    assert all(not a & b for i, a in enumerate(sets) for b in sets[i+1:])
    initial_hashes = []
    for name in manifest["arms"]:
        path = run / "arms" / name
        record = json.loads((path / "result.json").read_text())
        initial = load_checkpoint(path / "checkpoints/initial.pt")
        selected = load_checkpoint(path / "checkpoints/selected.pt")
        initial_hashes.append(tree_hash(initial["model"]))
        for key, value in initial["model"].items():
            if key.startswith(("backbone.", "base_head.", "readouts.")):
                assert torch.equal(value, selected["model"][key])
        saved = np.load(path / "predictions.npz")
        cut = int(saved["stopping_count"])
        score = float(np.mean(saved["selected"][cut:].argmax(1) == saved["labels"][cut:]))
        assert score == record["curve"][str(record["selected_epoch"])]["scoring"]["accuracy"]
    assert len(set(initial_hashes)) == 1
    assert report(run) == result
