from dataclasses import replace

import pytest
import torch
from torch.nn import functional as F

from ebd_credit.cnn import EBDCNN
from ebd_credit.config import CNNConfig, EBDConfig
from ebd_credit.histories import initialize_histories
from ebd_credit.local_update import commit_local_update, make_optimizer, propose_local_update
from ebd_credit.objectives import own_surrogate, task_loss


def tiny_model(*, classes=10, precision="float64", history_policy="native_random"):
    config = EBDConfig(cnn=CNNConfig(num_classes=classes, channels=(4, 3, 3), hidden_width=8),
                       precision=precision, history_policy=history_policy)
    return EBDCNN(config)


@pytest.mark.parametrize("classes,precision", [(10, "float64"), (100, "float64"), (10, "float32_stats64")])
def test_complete_step_is_finite_and_keeps_biases_frozen(classes, precision):
    torch.manual_seed(88)
    model = tiny_model(classes=classes, precision=precision)
    history = initialize_histories(model)
    optimizer = make_optimizer(model)
    x = torch.randn(3, 3, 32, 32, dtype=model.config.parameter_dtype)
    y = F.one_hot(torch.tensor([0, 1, 2]), classes)
    proposal = propose_local_update(model, history, x, y)
    assert all(not g.requires_grad for g in proposal.gradients)
    assert all(h.correlation.dtype == torch.float64 for h in proposal.next_histories.layers)
    updated = commit_local_update(model, optimizer, history, proposal)
    assert updated.commits == 1 and history.commits == 0
    assert all(layer.bias.grad is None and layer.bias not in optimizer.state for layer in model.layers)
    assert len(optimizer.state) == 5


def test_manual_local_terms_match_independent_autograd_with_detached_broadcast():
    torch.manual_seed(33)
    model = tiny_model()
    history = initialize_histories(model)
    x = torch.randn(3, 3, 32, 32, dtype=torch.float64)
    y = F.one_hot(torch.tensor([1, 3, 5]), 10).double()
    proposal = propose_local_update(model, history, x, y)
    logits, caches = model.forward_with_cache(x)
    error = (logits - y).detach()
    decay = model.config.schedule.correlation_decay
    for i, (layer, cache, h) in enumerate(zip(model.layers, caches, history.layers)):
        if i == 4:
            objective = task_loss(logits, y, "half_squared_sum")
        else:
            activity = cache.activity.flatten(1)
            correlation = decay * h.correlation.flatten(1) + (1 - decay) * error.T @ activity / len(x)
            objective = own_surrogate(correlation, decay)
        expected = torch.autograd.grad(objective, layer.weight, retain_graph=True)[0]
        torch.testing.assert_close(proposal.components[i].decorrelation_or_task, expected, atol=1e-12, rtol=1e-10)


def test_mean_mse_output_convention_matches_bp():
    model = tiny_model()
    model.config = replace(model.config, task_normalization="mean_squared")
    histories = initialize_histories(model)
    x = torch.randn(2, 3, 32, 32, dtype=torch.float64)
    y = F.one_hot(torch.tensor([0, 1]), 10).double()
    proposal = propose_local_update(model, histories, x, y)
    expected = torch.autograd.grad(F.mse_loss(model(x), y), model.fc4.weight)[0]
    torch.testing.assert_close(proposal.components[-1].decorrelation_or_task, expected, rtol=1e-12, atol=1e-14)


def test_dead_activations_and_zero_history_do_not_create_nan_or_decorrelation_credit():
    model = tiny_model(history_policy="zero")
    with torch.no_grad():
        for layer in model.layers:
            layer.weight.zero_()
    histories = initialize_histories(model)
    x = torch.zeros(2, 3, 32, 32, dtype=torch.float64)
    y = F.one_hot(torch.tensor([0, 1]), 10).double()
    proposal = propose_local_update(model, histories, x, y)
    assert all(torch.isfinite(g).all() and g.count_nonzero() == 0 for g in proposal.gradients)


def test_float32_forward_with_float64_statistics_has_bounded_initial_discrepancy():
    torch.manual_seed(82)
    full = tiny_model()
    torch.manual_seed(82)
    mixed = tiny_model(precision="float32_stats64")
    histories = initialize_histories(full)
    x = torch.randn(3, 3, 32, 32, dtype=torch.float64)
    y = F.one_hot(torch.tensor([0, 2, 4]), 10).double()
    full_proposal = propose_local_update(full, histories, x, y)
    mixed_proposal = propose_local_update(mixed, histories.clone(), x.float(), y)
    for a, b in zip(full_proposal.gradients, mixed_proposal.gradients):
        assert (a - b.double()).norm() / a.norm() < 2e-5
