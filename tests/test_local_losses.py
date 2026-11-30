import importlib.util
from pathlib import Path

import pytest
import torch
from torch.nn import functional as F

from ebd_credit.cnn import EBDCNN
from ebd_credit.config import CNNConfig, EBDConfig
from ebd_credit.local_losses import LocalClassifiers, summary
from test_ebd_data import synthetic_data

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("run_transfer_screen", ROOT / "scripts/run_transfer_screen.py")
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)


def model_and_batch(slope=0., seed=5):
    torch.manual_seed(seed)
    config = EBDConfig.transfer_pilot(num_classes=10)
    model = EBDCNN(EBDConfig(**{**config.__dict__, "cnn": CNNConfig(num_classes=10, negative_slope=slope)}))
    x = torch.randn(6, 3, 32, 32, dtype=torch.float64)
    y = F.one_hot(torch.arange(6) % 10, 10).double()
    classifiers = LocalClassifiers([torch.randn(10, d, dtype=torch.float64) * .1 for d in (128 * 4, 64 * 4, 64 * 4, 1024)])
    return model, x, y, classifiers


@pytest.mark.parametrize("slope", [0., .1])
def test_block_gradient_is_the_gradient_of_its_own_loss(slope):
    model, x, y, classifiers = model_and_batch(slope)
    with torch.no_grad():
        _, caches = model.forward_with_cache(x)
    gradients, losses = classifiers.gradients(model, caches, y, [True] * 4)
    for k in range(4):
        weight = model.layers[k].weight
        weight.requires_grad_(True)
        _, full = model.forward_with_cache(x)
        loss = F.mse_loss(summary(full[k].activity, k) @ classifiers.weights[k].detach().T, y)
        expected = torch.autograd.grad(loss, weight)[0]
        weight.requires_grad_(False)
        assert loss.item() == pytest.approx(losses[k], rel=1e-12)
        assert torch.allclose(gradients[k], expected, rtol=1e-10, atol=1e-14)
        assert classifiers.weights[k].grad is not None


def test_block_gradients_ignore_everything_downstream():
    model, x, y, classifiers = model_and_batch()
    with torch.no_grad():
        _, caches = model.forward_with_cache(x)
    before, _ = classifiers.gradients(model, caches, y, [True] * 4)
    with torch.no_grad():
        model.fc3.weight.mul_(-3.)
        model.fc4.weight.normal_()
    after, _ = classifiers.gradients(model, caches, y, [True, True, True, False])
    for k in range(3):
        assert torch.equal(before[k], after[k])
    assert after[3] is None


def test_warmup_lowers_each_classifier_loss():
    torch.manual_seed(0)
    model = EBDCNN(EBDConfig.transfer_pilot(num_classes=10))
    inputs, labels = torch.randn(64, 3, 32, 32), torch.arange(64) % 10
    classifiers, record = LocalClassifiers.fit(model, inputs, labels, epochs=5, learning_rate=1e-3, weight_decay=0., batch_size=16, seed=1)
    assert record["features"] == [512, 256, 256, 1024]
    assert all(final < initial for initial, final in zip(record["initial_mse"], record["final_mse"]))
    assert all(w.requires_grad for w in classifiers.parameters())


def test_runner_validates_and_trains_a_local_arm_without_touching_frozen_blocks(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    protocol = dict(target_dataset="cifar10", epochs=2, evaluation_epochs=[0, 2], backbones=[dict(name="b")], ocf_decay=.99,
                    head_warmup=dict(epochs=2, learning_rate=1e-3), arms=[dict(name="local", rule="local", learning_rate=1e-3)])
    runner.validate(protocol)
    with pytest.raises(ValueError, match="broadcast rule"):
        runner.validate(dict(protocol, arms=[dict(name="local", rule="local", learning_rate=1e-3, bp_layers=["fc3"])]))
    with pytest.raises(ValueError, match="head_warmup"):
        runner.validate({k: v for k, v in protocol.items() if k != "head_warmup"})
    data = synthetic_data()
    settings = dict(epochs=2, evaluation_epochs=[0, 1, 2], batch_size=4, hidden_coefficient=.1, ocf_decay=.99, weight_decay=1e-5,
                    readout_covariance_coefficient=2e-9, restore_correlation_decay=.99, activity_examples=4, health_diagnostics=True,
                    head_warmup=dict(epochs=2, learning_rate=1e-3), step_diagnostics_every=1)
    arm = dict(name="local", rule="local", learning_rate=1e-3, weight_decay=0., frozen_layers=["conv1"])
    torch.manual_seed(41)
    anchor_state = {k: v.clone() for k, v in EBDCNN(runner.target_config(settings, "local", 1e-3)).state_dict().items()}
    ids = data.splits["train"]
    inputs, labels = data.batch(ids, partition="train", dtype=torch.float32)
    x, y = data.batch(data.splits["development"], partition="development", dtype=torch.float32)
    evaluation = dict(x=x, y=y, labels=y.numpy(), halves=dict(stopping=slice(0, 2), scoring=slice(2, None)), partition="validation")
    record = runner.run_arm(arm, settings, anchor_state, data, ids, inputs, labels, evaluation, torch.device("cpu"), 3, Path("."))
    assert record["status"] == "completed"
    assert record["relative_displacement"]["conv1"] == 0.
    assert all(record["relative_displacement"][n] > 0 for n in ("conv2", "conv3", "fc3", "fc4"))
    assert len(record["calibration"]["final_mse"]) == 4
    assert set(record["step_diagnostics"]["1"]["rule_bp_cosine"]) == {"conv2", "conv3", "fc3"}
