import importlib.util
from pathlib import Path

import pytest
import torch

from ebd_credit.cnn import EBDCNN
from ebd_credit.state import load_checkpoint
from test_ebd_data import synthetic_data

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("run_transfer_screen", ROOT / "scripts/run_transfer_screen.py")
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)
SETTINGS = dict(epochs=2, evaluation_epochs=[0, 1, 2], batch_size=4, hidden_coefficient=.1, ocf_decay=.99, weight_decay=1e-5,
                readout_covariance_coefficient=2e-9, restore_correlation_decay=.99, activity_examples=4, health_diagnostics=True)


def run(arm, **changes):
    data = synthetic_data()
    settings = dict(SETTINGS, **changes)
    torch.manual_seed(41)
    anchor_state = {k: v.clone() for k, v in EBDCNN(runner.target_config(settings, arm["rule"], arm["learning_rate"])).state_dict().items()}
    ids = data.splits["train"]
    inputs, labels = data.batch(ids, partition="train", dtype=torch.float32)
    x, y = data.batch(data.splits["development"], partition="development", dtype=torch.float32)
    evaluation = dict(x=x, y=y, labels=y.numpy(), halves=dict(stopping=slice(0, 2), scoring=slice(2, None)), partition="validation")
    return runner.run_arm(arm, settings, anchor_state, data, ids, inputs, labels, evaluation, torch.device("cpu"), 3, Path("."))


def test_arm_weight_decay_reaches_every_parameter_group_and_is_validated():
    config = runner.target_config(SETTINGS, "bp", 1e-4)
    model = EBDCNN(config)
    assert all(g["weight_decay"] == 1e-5 for g in runner.make_optimizer(model, dict(learning_rate=1e-4), config).param_groups)
    assert all(g["weight_decay"] == 0 for g in runner.make_optimizer(model, dict(learning_rate=1e-4, weight_decay=0.), config).param_groups)
    groups = runner.make_optimizer(model, dict(learning_rate=1e-4, weight_decay=0., hidden_weight_decay=1e-3), config).param_groups
    assert [g["weight_decay"] for g in groups] == [1e-3, 0.]
    protocol = dict(target_dataset="cifar10", epochs=2, evaluation_epochs=[0, 2], backbones=[dict(name="b")], ocf_decay=.99,
                    arms=[dict(name="bp", rule="bp", learning_rate=1e-4, weight_decay=-1.)])
    with pytest.raises(ValueError, match="weight_decay"):
        runner.validate(protocol)
    protocol["arms"][0]["weight_decay"] = 0.
    runner.validate(dict(protocol, step_diagnostics_every=5, training_evaluation=True))
    with pytest.raises(ValueError, match="step_diagnostics_every"):
        runner.validate(dict(protocol, step_diagnostics_every=0))
    with pytest.raises(ValueError, match="training_evaluation"):
        runner.validate(dict(protocol, training_evaluation="yes"))


def test_step_diagnostics_leave_training_unchanged_and_bp_matches_itself(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    arm = dict(name="bp", rule="bp", learning_rate=1e-3, weight_decay=0.)
    plain = run(arm)
    diagnosed = run(arm, step_diagnostics_every=1, training_evaluation=True)
    assert plain["curve"] == diagnosed["curve"] and plain["health"] == diagnosed["health"]
    assert "step_diagnostics" not in plain and "training_curve" not in plain
    for epoch in ("1", "2"):
        row = diagnosed["step_diagnostics"][epoch]
        assert row["checks"] == 3 and row["training_batch_mse"] > 0
        assert all(v == pytest.approx(1, abs=1e-10) for v in row["rule_bp_cosine"].values())
        assert all(-1 <= v <= 1 for v in row["step_descent_cosine"].values()) and all(v > 0 for v in row["step_relative_norm"].values())
    assert set(diagnosed["training_curve"]) == {"0", "1", "2"}


def test_optional_checkpoints_do_not_change_legacy_training(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    arm = dict(name="bp", rule="bp", learning_rate=1e-3, weight_decay=0.)
    plain = run(arm)
    saved = run(arm, save_checkpoints=True)
    assert plain["curve"] == saved["curve"] and plain["health"] == saved["health"]
    best = min((1, 2), key=lambda e: (-saved["curve"][str(e)]["halves"]["stopping"]["accuracy"], e))
    assert saved["checkpoints"]["selected"]["epoch"] == best
    for role in ("initial", "selected", "final"):
        snapshot = load_checkpoint(saved["checkpoints"][role]["path"])
        assert snapshot["family"] == "ebd_cnn" and snapshot["kind"] == "analysis_only"


def test_layer_learning_rates_and_anchor_penalty_restrain_the_named_layers(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config = runner.target_config(SETTINGS, "bp", 1e-4)
    groups = runner.make_optimizer(EBDCNN(config), dict(learning_rate=1e-4, layer_learning_rates={"conv1": 1e-6, "conv2": 1e-6, "conv3": 1e-6}), config).param_groups
    assert [g["lr"] for g in groups] == [1e-6, 1e-6, 1e-6, 1e-4, 1e-4] and all(g["weight_decay"] == 1e-5 for g in groups)
    protocol = dict(target_dataset="cifar10", epochs=2, evaluation_epochs=[0, 2], backbones=[dict(name="b")], ocf_decay=.99,
                    arms=[dict(name="bp", rule="bp", learning_rate=1e-4, layer_learning_rates={"conv1": 0.})])
    with pytest.raises(ValueError, match="layer_learning_rates"):
        runner.validate(protocol)
    protocol["arms"][0] = dict(name="bp", rule="bp", learning_rate=1e-4, anchor_penalty=dict(layers=["conv1"], strength=0.))
    with pytest.raises(ValueError, match="anchor_penalty"):
        runner.validate(protocol)
    slow = run(dict(name="bp_slow_convs", rule="bp", learning_rate=1e-3, weight_decay=0., layer_learning_rates={f"conv{i}": 1e-9 for i in (1, 2, 3)}))
    free = run(dict(name="bp", rule="bp", learning_rate=1e-3, weight_decay=0.))
    assert slow["relative_displacement"]["conv2"] < free["relative_displacement"]["conv2"] / 100
    assert slow["relative_displacement"]["fc3"] == pytest.approx(free["relative_displacement"]["fc3"], rel=.5)
    held = run(dict(name="bp_anchored", rule="bp", learning_rate=1e-3, weight_decay=0.,
                    anchor_penalty=dict(layers=["conv1", "conv2", "conv3"], strength=1e4)))
    assert held["relative_displacement"]["conv2"] < free["relative_displacement"]["conv2"]
    assert set(held["anchor_penalty_value"]) == {"1", "2"} and held["anchor_penalty_value"]["2"] > 0


def test_mean_jacobian_convolutions_with_bp_fc3_refresh_and_report(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    arm = dict(name="meanj", rule="jacfb", learning_rate=1e-3, bp_layers=["fc3"], precondition=False, refresh_epochs=1, weight_decay=0.)
    record = run(arm, step_diagnostics_every=1, training_evaluation=True, trajectory_alignment_epochs=[0, 1, 2], alignment_batches=1, alignment_batch_size=4)
    assert record["status"] == "completed"
    assert record["feedback_seconds"]["refreshes"] == 1 and record["feedback_seconds"]["calibration"] > 0
    for epoch in ("1", "2"):
        row = record["step_diagnostics"][epoch]
        assert row["rule_bp_cosine"]["fc3"] == pytest.approx(1, abs=1e-10)
        assert all(-1 <= row["rule_bp_cosine"][name] <= 1 for name in ("conv1", "conv2", "conv3"))
    assert set(record["trajectory_alignment"]) == {"0", "1", "2"}
