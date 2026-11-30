from dataclasses import replace
import importlib.util
import json
from pathlib import Path

import pytest
import torch
from torch.nn import functional as F

from ebd_credit.cnn import EBDCNN
from ebd_credit.config import CNNConfig, EBDConfig
from ebd_credit.feedback import broadcast_gradients
from ebd_credit.local_update import propose_local_update
from ebd_credit.training import SourceTrainer, TrainingConfig
from ebd_credit.transfer import backbone_from_snapshot
from test_ebd_data import synthetic_data

SMALL = dict(channels=(4, 3, 3), hidden_width=8)


def tiny(slope, classes=10):
    return EBDCNN(EBDConfig(cnn=CNNConfig(num_classes=classes, negative_slope=slope, **SMALL)))


def test_slope_validation_and_relu_dictionaries_unchanged():
    relu = EBDConfig()
    assert "negative_slope" not in relu.to_dict()["cnn"]
    assert EBDConfig.from_dict(relu.to_dict()) == relu
    leaky = replace(relu, cnn=replace(relu.cnn, negative_slope=.3))
    assert leaky.to_dict()["cnn"]["negative_slope"] == .3
    assert EBDConfig.from_dict(json.loads(json.dumps(leaky.to_dict()))) == leaky
    for bad in (-.1, 1., float("nan")):
        with pytest.raises(ValueError, match="slope"):
            CNNConfig(negative_slope=bad)


@pytest.mark.parametrize("slope", [0., .3])
def test_hidden_activation_and_derivative(slope):
    torch.manual_seed(1)
    model = tiny(slope)
    _, caches = model.forward_with_cache(torch.randn(2, 3, 32, 32, dtype=torch.float64))
    for cache in caches[:4]:
        u = cache.preactivation
        torch.testing.assert_close(cache.activity, torch.where(u > 0, u, slope * u))
        assert torch.equal(model.activation_derivative(u).double(), torch.where(u > 0, torch.ones_like(u), torch.full_like(u, slope)))
    assert torch.equal(caches[4].activity, caches[4].preactivation)


@pytest.mark.parametrize("slope", [0., .3])
def test_broadcast_through_the_exact_jacobian_is_backpropagation(slope):
    """For one example, broadcasting the error through d y_hat / d h_k reproduces BP in every hidden block."""
    torch.manual_seed(2)
    model = tiny(slope)
    y = F.one_hot(torch.tensor([3]), 10).double()
    logits, caches = model.forward_with_cache(torch.randn(1, 3, 32, 32, dtype=torch.float64))
    activities = [cache.activity for cache in caches[:4]]
    rows = [torch.autograd.grad(logits[0, q], activities, retain_graph=True) for q in range(10)]
    feedbacks = [torch.stack([row[k][0] for row in rows]) for k in range(4)]
    error = (logits - y).detach()
    expected = torch.autograd.grad((error * logits).sum(), [layer.weight for layer in model.layers[:4]])
    for got, want in zip(broadcast_gradients(model, caches, error, feedbacks), expected):
        torch.testing.assert_close(got, want, rtol=1e-10, atol=1e-13)


def test_native_ebd_and_snapshots_refuse_a_slope_mismatch():
    with pytest.raises(ValueError, match="ReLU"):
        propose_local_update(tiny(.3), None, torch.zeros(1, 3, 32, 32, dtype=torch.float64), torch.zeros(1, 10, dtype=torch.float64))
    config = replace(EBDConfig.source_pilot(num_classes=2), cnn=CNNConfig(num_classes=2, negative_slope=.3, **SMALL))
    data = synthetic_data()
    with pytest.raises(ValueError, match="ReLU"):
        SourceTrainer(config, TrainingConfig("ebd", batch_size=3), data)
    trainer = SourceTrainer(config, TrainingConfig("bp", batch_size=3), data)
    record = trainer.train_step()
    assert record["step"] == 1 and all(torch.isfinite(p).all() for p in trainer.model.parameters())
    snapshot = trainer.snapshot()
    with pytest.raises(ValueError, match="slope"):
        backbone_from_snapshot(snapshot)
    assert set(backbone_from_snapshot(snapshot, negative_slope=.3)) == {f"{n}.{p}" for n in ("conv1", "conv2", "conv3", "fc3") for p in ("weight", "bias")}
    relu = dict(snapshot, config=EBDConfig.source_pilot(num_classes=2).to_dict())
    with pytest.raises(ValueError, match="slope"):
        backbone_from_snapshot(relu, negative_slope=.3)


def runner():
    spec = importlib.util.spec_from_file_location("run_transfer_screen", Path(__file__).resolve().parents[1] / "scripts/run_transfer_screen.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_transfer_runner_carries_the_slope_and_reads_gates_from_preactivations():
    screen = runner()
    settings = dict(weight_decay=1e-5, readout_covariance_coefficient=2e-9)
    assert screen.target_config(settings, "bp", 1e-4) == replace(screen.target_config(settings, "bp", 1e-4), cnn=CNNConfig())
    assert screen.target_config(dict(settings, negative_slope=.3), "ocf", 1e-4).cnn.negative_slope == .3
    protocol = dict(target_dataset="cifar10", epochs=2, evaluation_epochs=[0, 2], backbones=[dict(name="b")], ocf_decay=.99,
                    arms=[dict(name="ebd", rule="ebd_native", learning_rate=1e-4)], negative_slope=.3)
    with pytest.raises(ValueError, match="ReLU"):
        screen.validate(protocol)
    with pytest.raises(ValueError, match="negative_slope"):
        screen.validate(dict(protocol, negative_slope=1.))
    torch.manual_seed(3)
    model = tiny(.3)
    anchors = [layer.weight.detach().clone() for layer in model.layers]
    inputs = torch.randn(4, 3, 32, 32)
    with torch.no_grad():
        _, caches = model.forward_with_cache(inputs.double())
    report = screen.health(model, anchors, inputs, torch.device("cpu"), 4)
    activity = screen.activity(model, inputs, torch.device("cpu"), 4)
    for k, name in enumerate(("conv1", "conv2", "conv3", "fc3")):
        off = (caches[k].preactivation <= 0).double().mean().item()
        assert report["zero_fraction"][name] == pytest.approx(off) == pytest.approx(activity["zero_fraction"][name])
        assert 0 < off < 1
