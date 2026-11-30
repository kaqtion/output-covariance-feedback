import importlib.util
import math
from pathlib import Path

import pytest
import torch

from ebd_credit.cnn import EBDCNN
from ebd_credit.config import CNNConfig, EBDConfig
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


def test_dropout_defaults_off_and_leaves_recorded_configurations_and_hashes_unchanged():
    assert CNNConfig().dropout == 0
    base = EBDConfig.transfer_pilot(num_classes=10)
    assert "dropout" not in base.to_dict()["cnn"]  # historical dictionaries, and so their hashes, are unchanged
    from dataclasses import replace
    dropped = replace(base, cnn=replace(base.cnn, dropout=.3))
    assert dropped.to_dict()["cnn"]["dropout"] == .3
    assert EBDConfig.from_dict(dropped.to_dict()).cnn.dropout == .3
    for bad in (-.1, 1., 1.5, math.nan):
        with pytest.raises(ValueError, match="Dropout"):
            CNNConfig(dropout=bad)


def test_dropout_is_inert_in_eval_mode_and_requires_a_per_step_seed_in_training():
    torch.manual_seed(5)
    plain = EBDCNN(EBDConfig.transfer_pilot(num_classes=10))
    from dataclasses import replace
    dropped = EBDCNN(replace(plain.config, cnn=replace(plain.config.cnn, dropout=.5)))
    dropped.load_state_dict(plain.state_dict())
    x = torch.randn(6, 3, 32, 32, dtype=plain.config.parameter_dtype)
    plain.eval(), dropped.eval()
    assert torch.equal(plain(x), dropped(x))  # evaluation never drops
    dropped.train()
    with pytest.raises(RuntimeError, match="set_dropout_seed"):
        dropped(x)
    dropped.set_dropout_seed(7)
    first, caches = dropped.forward_with_cache(x)
    again, _ = dropped.forward_with_cache(x)
    assert torch.equal(first, again)  # one mask per seed, so repeated passes in a step agree
    dropped.set_dropout_seed(8)
    assert not torch.equal(first, dropped(x))  # a new step draws a new mask
    _, eval_caches = plain.forward_with_cache(x)
    assert torch.equal(caches[3].activity, eval_caches[3].activity)  # fc3's cached activity is pre-dropout
    kept = caches[4].incoming != 0
    assert 0 < kept.double().mean() < 1  # the readout sees a genuinely dropped input
    assert torch.allclose(caches[4].incoming[kept], 2 * eval_caches[3].activity[kept])  # inverted scaling, 1 / (1 - p)


def test_zero_dropout_reproduces_the_existing_bp_trajectory_exactly(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    plain = run(dict(name="bp", rule="bp", learning_rate=1e-3, weight_decay=0.))
    explicit = run(dict(name="bp", rule="bp", learning_rate=1e-3, weight_decay=0., dropout=0.))
    assert plain["curve"] == explicit["curve"] and plain["health"] == explicit["health"]


def test_dropout_changes_bp_training_reproducibly_and_diagnostics_stay_inert(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    arm = dict(name="bp_drop", rule="bp", learning_rate=1e-3, weight_decay=0., dropout=.5)
    first, second = run(arm), run(arm)
    assert first["status"] == "completed" and first["curve"] == second["curve"]  # deterministic per seed
    plain = run(dict(name="bp", rule="bp", learning_rate=1e-3, weight_decay=0.))
    assert first["curve"] != plain["curve"]  # dropout actually reached training
    diagnosed = run(arm, step_diagnostics_every=1, training_evaluation=True)
    assert diagnosed["curve"] == first["curve"] and diagnosed["health"] == first["health"]
    for epoch in ("1", "2"):  # the reference pass shares the step's mask, so BP still matches itself
        row = diagnosed["step_diagnostics"][epoch]
        assert row["checks"] == 3 and set(row["rule_bp_cosine"]) == {"conv1", "conv2", "conv3", "fc3"}
        assert all(v == pytest.approx(1, abs=1e-10) for v in row["rule_bp_cosine"].values())


def test_dropout_is_rejected_outside_bp_and_outside_its_range():
    base = dict(target_dataset="cifar10", epochs=2, evaluation_epochs=[0, 2], backbones=[dict(name="b")], ocf_decay=.99)
    runner.validate(dict(base, arms=[dict(name="bp", rule="bp", learning_rate=1e-4, dropout=.3)]))
    for arm in (dict(name="o", rule="ocf", learning_rate=1e-4, dropout=.3),
                dict(name="h", rule="head", learning_rate=1e-4, dropout=.3),
                dict(name="b", rule="bp", learning_rate=1e-4, dropout=1.),
                dict(name="b", rule="bp", learning_rate=1e-4, dropout=-.1)):
        with pytest.raises(ValueError, match="dropout"):
            runner.validate(dict(base, arms=[arm]))
