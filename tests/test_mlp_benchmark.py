import importlib.util
from pathlib import Path

import pytest
import torch
from torch.nn import functional as F

from ebd_credit.mlp_benchmark import (MLP, OutputCovariance, broadcast_step, cross_entropy_error, orthogonal_feedback,
                                      train_fwm_feedback, weight_matching)

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("run_mlp_benchmark", ROOT / "scripts/run_mlp_benchmark.py")
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)


def small(layers=2, hidden=16, classes=4, seed=0):
    torch.manual_seed(seed)
    return MLP(input_dim=12, hidden=hidden, layers=layers, classes=classes).double()


def test_broadcast_with_the_readout_as_feedback_is_backprop_for_one_hidden_layer():
    model = small()
    x, y = torch.randn(8, 12, dtype=torch.float64), torch.arange(8) % 4
    F.cross_entropy(model(x), y).backward()
    expected = [l.weight.grad.clone() for l in model.layers]
    model.zero_grad()
    with torch.no_grad():
        logits, caches = model.forward_with_cache(x)
        broadcast_step(model, caches, cross_entropy_error(logits, y), [model.layers[-1].weight.detach()], normalize=False)
    for layer, grad in zip(model.layers, expected):
        assert torch.allclose(layer.weight.grad, grad, rtol=1e-10, atol=1e-14)


def test_ocf_feedback_at_the_last_hidden_layer_is_readout_times_activity_covariance():
    model = small(layers=3)
    x = torch.randn(64, 12, dtype=torch.float64)
    tracker = OutputCovariance(model, x, decay=.99)
    with torch.no_grad():
        _, caches = model.forward_with_cache(x)
        h = caches[-1][2]
        covariance = (h - h.mean(0)).T @ (h - h.mean(0)) / len(h)
    assert torch.allclose(tracker.feedbacks()[-1], model.layers[-1].weight @ covariance, rtol=1e-10, atol=1e-12)


def test_ocf_tracking_moves_toward_the_new_batch_statistics():
    model = small()
    tracker = OutputCovariance(model, torch.randn(32, 12, dtype=torch.float64), decay=.5)
    before = tracker.feedbacks()[0].clone()
    with torch.no_grad():
        logits, caches = model.forward_with_cache(5 + torch.randn(32, 12, dtype=torch.float64))
    tracker.update(logits, caches)
    assert not torch.allclose(before, tracker.feedbacks()[0])


def test_released_feedback_normalization_and_orthogonality():
    for B in orthogonal_feedback(4, 16, 3, seed=1):
        assert torch.allclose(B.norm(dim=1), torch.ones(4), atol=1e-6)
        assert torch.allclose(B @ B.T, torch.eye(4), atol=1e-5)


def test_fwm_feedback_training_lowers_its_loss_and_weight_matching_follows_the_released_shapes():
    torch.manual_seed(0)
    model = MLP(input_dim=12, hidden=16, layers=4, classes=4)
    x = torch.randn(256, 12)
    feedbacks, history = train_fwm_feedback(model.layers[0].weight.detach(), [l.weight.detach() for l in model.layers[1:-1]], x,
                                            classes=4, epochs=4, lr=1e-2, batch=32, seed=0)
    assert len(feedbacks) == 3 and history[-1] < history[0]
    assert all(torch.allclose(b.norm(dim=1), torch.ones(4), atol=1e-6) for b in feedbacks)
    weight_matching(model, feedbacks, seed=0)
    assert model.layers[0].weight.abs().max() <= .01
    assert torch.allclose(model.layers[-1].weight, feedbacks[-1], atol=1e-6)
    expected = F.normalize(feedbacks[1].T @ feedbacks[0], dim=1)
    assert torch.allclose(model.layers[1].weight, expected, atol=1e-6)


@pytest.mark.parametrize("method", ["head", "bp", "dfa", "fwm", "ocf"])
def test_every_method_runs_and_selects_a_finite_epoch(method):
    torch.manual_seed(0)
    source = {f"layers.{i}.weight": torch.randn(*shape) * .02 for i, shape in enumerate([(1000, 3072), (1000, 1000), (1000, 1000)])}
    x, y = torch.randn(64, 3, 32, 32), torch.arange(64) % 10
    val_x, val_y = torch.randn(40, 3, 32, 32), torch.arange(40) % 10
    protocol = dict(batch=16, epochs=2, evaluate_every=1, ocf_decay=.99, fwm_feedback=dict(epochs=1, lr=1e-3))
    arm = dict(name=method, method=method, optimizer="adam", lr=1e-4, weight_decay=0.)
    record, state = runner.run_arm(arm, protocol, source, (x, y, val_x, val_y, 20), torch.device("cpu"), 7)
    assert record["status"] == "completed" and state is not None
    assert set(record["selected"]["metrics"]) == {"accuracy", "macro_precision", "macro_recall", "macro_f1", "macro_auc"}
    if method == "head":
        assert torch.equal(state["layers.0.weight"], source["layers.0.weight"])
