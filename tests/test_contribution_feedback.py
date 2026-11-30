from copy import deepcopy

import pytest
import torch

from ebd_credit.contribution_feedback import covariance, estimate_feedback, assign_local_gradients, output_derivative
from ebd_credit.contribution_network import ContributionNetwork
from ebd_credit.resnet import CIFARResNet, ResNetConfig, task_loss


def tiny(*, coupling=0.):
    torch.manual_seed(11)
    return ContributionNetwork(CIFARResNet(ResNetConfig(depth=8, width=2, num_classes=3)),
                               code_width=3, seed=12, coupling=coupling).double()


def test_empirical_identity_exact_inverse_and_ridge_spectrum():
    torch.manual_seed(4)
    u = torch.randn(70, 5, dtype=torch.float64) * torch.tensor([.1, .3, 1., 2., 3.])
    a = torch.randn(3, 5, dtype=torch.float64)
    q = u @ a.T
    z = q + torch.randn_like(q)
    sigma = covariance(u, u)
    torch.testing.assert_close(covariance(q, u), a @ sigma, rtol=1e-12, atol=1e-12)
    exact, _ = estimate_feedback(z, u, q, rule="own_corrected", ridge_relative=0., ridge_floor=0.)
    torch.testing.assert_close(exact, a, rtol=1e-11, atol=1e-11)
    corrected, record = estimate_feedback(z, u, q, rule="own_corrected", ridge_relative=.03, diagnostics=True)
    expected = torch.linalg.solve(sigma + record["ridge"] * torch.eye(5, dtype=torch.float64), (a @ sigma).T).T
    torch.testing.assert_close(corrected, expected, rtol=1e-12, atol=1e-12)
    assert record["numerical_rank"] == 5 and record["solve_relative_residual"] < 1e-12


def test_rank_deficiency_is_regularized_explicitly_and_never_replaced_with_weights():
    u = torch.tensor([[1., 0., 0.], [2., 0., 0.], [3., 0., 0.]], dtype=torch.float64)
    a = torch.tensor([[1., 2., 3.]], dtype=torch.float64)
    q = u @ a.T
    with pytest.raises(FloatingPointError, match="positive definite"):
        estimate_feedback(q, u, q, rule="own_corrected", ridge_relative=0., ridge_floor=0.)
    value, stats = estimate_feedback(q, u, q, rule="own_corrected", diagnostics=True)
    assert stats["numerical_rank"] == 1 and stats["condition_number"] is None
    assert torch.equal(value[:, 1:], torch.zeros(1, 2, dtype=torch.float64))
    torch.testing.assert_close(covariance(q, u) @ torch.linalg.pinv(covariance(u, u)),
                               torch.tensor([[1., 0., 0.]], dtype=torch.float64))


@pytest.mark.parametrize("phase", ["fixed_readout", "joint"])
@pytest.mark.parametrize("loss", ["mse", "cross_entropy"])
def test_same_batch_corrected_module_gradients_equal_bp(phase, loss):
    model = tiny()
    model.configure_phase(phase)
    local_model = deepcopy(model)
    x, y = torch.randn(12, 3, 32, 32, dtype=torch.float64), torch.arange(12) % 3
    full = model(x)
    derivative = torch.autograd.grad(task_loss(full.logits, y, loss), full.logits, retain_graph=True)[0]
    torch.testing.assert_close(output_derivative(full.logits, y, loss), derivative, rtol=1e-12, atol=1e-12)
    task_loss(full.logits, y, loss).backward()
    local = local_model(x, local=True)
    assign_local_gradients(local_model, local, y, rule="own_corrected", loss=loss,
                           ridge_relative=0., ridge_floor=0.)
    for (name, p), (_, q) in zip(model.named_parameters(), local_model.named_parameters()):
        if p.requires_grad:
            torch.testing.assert_close(q.grad, p.grad, rtol=1e-8, atol=1e-10, msg=name)
        else:
            assert p.grad is None and q.grad is None


@pytest.mark.parametrize("rule", ["own_raw", "own_corrected", "direct_exact"])
def test_zero_direct_head_blocks_local_credit_but_not_indirect_bp(rule):
    model = tiny(coupling=.2)
    with torch.no_grad():
        model.readouts[0].weight.zero_()
    x, y = torch.randn(12, 3, 32, 32, dtype=torch.float64), torch.arange(12) % 3
    full = model(x)
    params = tuple(model.modules_local[0].parameters())
    full_grad = torch.autograd.grad(task_loss(full.logits, y, "mse"), params)
    assert sum(float(g.norm()) for g in full_grad) > 1e-8
    local = model(x, local=True)
    assign_local_gradients(model, local, y, rule=rule)
    assert all(torch.count_nonzero(p.grad) == 0 for p in params)
    global_matrix, _ = estimate_feedback(local.logits, local.codes[0], local.contributions[0], rule="global_raw")
    assert global_matrix.norm() > 0


def test_global_covariance_matches_local_surrogate_without_remote_gradients():
    model = tiny(coupling=.2)
    x, y = torch.randn(12, 3, 32, 32, dtype=torch.float64), torch.arange(12) % 3
    output = model(x, local=True)
    remote = torch.autograd.grad(output.codes[1].sum(), tuple(model.modules_local[0].parameters()),
                                 allow_unused=True, retain_graph=True)
    assert all(g is None for g in remote)
    delta = output_derivative(output.logits, y, "mse")
    expected = []
    for module, u, q in zip(model.modules_local, output.codes, output.contributions):
        matrix, _ = estimate_feedback(output.logits, u, q, rule="global_raw")
        expected.extend(torch.autograd.grad((u * (delta @ matrix)).sum(), tuple(module.parameters()), retain_graph=True))
    assign_local_gradients(model, output, y, rule="global_raw")
    for p, gradient in zip(model.modules_local.parameters(), expected):
        torch.testing.assert_close(p.grad, gradient, rtol=1e-12, atol=1e-12)


def test_synthetic_siblings_have_correlation_without_an_indirect_derivative():
    torch.manual_seed(5)
    latent = torch.randn(100, 4, dtype=torch.float64)
    u = latent.clone().requires_grad_()
    s = (.8 * latent + .6 * torch.randn_like(latent)).requires_grad_()
    a, b = torch.randn(3, 4, dtype=torch.float64), torch.randn(3, 4, dtype=torch.float64)
    z = u @ a.T + s @ b.T
    derivative = torch.autograd.grad(z[:, 0].sum(), u)[0]
    torch.testing.assert_close(derivative, a[0].expand_as(u))
    torch.testing.assert_close(covariance(z, u) - covariance(u @ a.T, u), b @ covariance(s, u))
