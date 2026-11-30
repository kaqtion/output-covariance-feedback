import math

import torch

from ebd_credit.objectives import own_surrogate, task_loss


def test_stationary_mse_head_can_have_zero_surrogate_and_nonzero_feature_gradient():
    h = torch.tensor([[-1.], [0.], [1.]], dtype=torch.float64, requires_grad=True)
    targets = torch.tensor([[1., 0.], [1., 0.], [0., 1.]], dtype=torch.float64)
    weight = torch.tensor([[-.5], [.5]], dtype=torch.float64, requires_grad=True)
    bias = torch.tensor([2 / 3, 1 / 3], dtype=torch.float64, requires_grad=True)
    error = h @ weight.T + bias - targets
    loss = task_loss(h @ weight.T + bias, targets, "half_squared_sum")
    weight_grad, bias_grad, feature_grad = torch.autograd.grad(loss, (weight, bias, h), retain_graph=True)
    assert weight_grad.norm() < 1e-15 and bias_grad.norm() < 1e-15
    torch.testing.assert_close(feature_grad.norm(), torch.tensor(math.sqrt(6) / 18, dtype=torch.float64))
    torch.testing.assert_close(loss, torch.tensor(1 / 18, dtype=torch.float64))
    for local in (False, True):
        correlation = .2 * (error.detach() if local else error).T @ h / len(h)
        surrogate_gradient = torch.autograd.grad(own_surrogate(correlation, .8), h, retain_graph=True)[0]
        assert surrogate_gradient.norm() < 1e-15
