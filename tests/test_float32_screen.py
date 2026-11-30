import importlib.util
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from ebd_credit.cnn import EBDCNN
from ebd_credit.config import EBDConfig
from ebd_credit.feedback import broadcast_gradients, random_feedback
from test_ebd_data import synthetic_data

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("run_transfer_screen", ROOT / "scripts/run_transfer_screen.py")
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)


def test_float32_broadcast_gradients_match_float64():
    torch.manual_seed(0)
    full = EBDCNN(EBDConfig.transfer_pilot(num_classes=10))
    mixed = EBDCNN(replace(EBDConfig.transfer_pilot(num_classes=10), precision="float32_stats64"))
    mixed.load_state_dict({k: v.float() for k, v in full.state_dict().items()})
    x = torch.randn(8, 3, 32, 32, dtype=torch.float64)
    feedback = random_feedback(full, seed=3)
    with torch.no_grad():
        logits64, caches64 = full.forward_with_cache(x)
        logits32, caches32 = mixed.forward_with_cache(x.float())
        error = torch.randn(8, 10, dtype=torch.float64)
        g64 = broadcast_gradients(full, caches64, error, feedback)
        g32 = broadcast_gradients(mixed, caches32, error, feedback)
    for a, b in zip(g64, g32):
        assert b.dtype == torch.float32
        assert torch.allclose(b.double(), a, rtol=1e-3, atol=1e-6 * a.abs().max().item())


def test_precision_is_validated_and_alignment_diagnostics_are_refused_in_float32():
    protocol = dict(target_dataset="cifar10", epochs=2, evaluation_epochs=[0, 2], backbones=[dict(name="b", alignment=False)], ocf_decay=.99,
                    arms=[dict(name="ocf", rule="ocf", learning_rate=1e-4)], precision="float32_stats64")
    runner.validate(protocol)
    with pytest.raises(ValueError, match="precision"):
        runner.validate(dict(protocol, precision="float16"))
    with pytest.raises(ValueError, match="float64-only"):
        runner.validate(dict(protocol, trajectory_alignment_epochs=[0]))
    with pytest.raises(ValueError, match="float64-only"):
        runner.validate(dict(protocol, backbones=[dict(name="b")]))


@pytest.mark.parametrize("rule", ["bp", "ocf", "dfa", "dkp", "local"])
def test_float32_arms_train_and_keep_float32_parameters(tmp_path, monkeypatch, rule):
    monkeypatch.chdir(tmp_path)
    data = synthetic_data()
    settings = dict(epochs=2, evaluation_epochs=[0, 1, 2], batch_size=4, hidden_coefficient=.1, ocf_decay=.99, dkp_decay=.99,
                    weight_decay=1e-5, readout_covariance_coefficient=2e-9, restore_correlation_decay=.99, activity_examples=4,
                    health_diagnostics=True, head_warmup=dict(epochs=1, learning_rate=1e-3), precision="float32_stats64",
                    save_checkpoints=True)
    config = runner.target_config(settings, rule, 1e-3)
    assert config.parameter_dtype == torch.float32
    torch.manual_seed(41)
    anchor_state = {k: v.clone() for k, v in EBDCNN(config).state_dict().items()}
    ids = data.splits["train"]
    inputs, labels = data.batch(ids, partition="train", dtype=torch.float32)
    x, y = data.batch(data.splits["development"], partition="development", dtype=torch.float32)
    evaluation = dict(x=x, y=y, labels=y.numpy(), halves=dict(stopping=slice(0, 2), scoring=slice(2, None)), partition="validation")
    record = runner.run_arm(dict(name=rule, rule=rule, learning_rate=1e-3, weight_decay=0.), settings, anchor_state, data, ids, inputs,
                            labels, evaluation, torch.device("cpu"), 3, tmp_path)
    assert record["status"] == "completed"
    assert record["relative_displacement"]["conv1"] > 0
    assert record["checkpoints"]["selected"]["epoch"] in (1, 2)
