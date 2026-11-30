import pytest
import torch
from torch.nn import functional as F

from ebd_credit.fields import synthetic_problem
from ebd_credit.geometry import antisymmetric, antisymmetric_product, finite_difference_jacobian, jacobian
from ebd_credit.reference import gradient_classes, verify_reference
from ebd_credit.selection import pareto_frontier, restoration_masks


@pytest.mark.parametrize("source_scaling", [False, True])
def test_independent_inner_decomposition_and_output_task(source_scaling):
    model, theta = synthetic_problem(source_scaling=source_scaling)
    local, omitted = model.inner_decomposition(theta)
    torch.testing.assert_close(model.local(theta), local, rtol=1e-12, atol=1e-14)
    torch.testing.assert_close(model.exact(theta), local+omitted, rtol=1e-12, atol=1e-14)
    assert omitted[model.blocks[-1].index].count_nonzero() == 0


@pytest.mark.parametrize("alpha", [0., .4, 1., (0., 1.)])
def test_outer_jacobian_against_recomputed_finite_differences(alpha):
    model, theta = synthetic_problem()
    field = lambda p: model.field(p, alpha)
    torch.testing.assert_close(jacobian(field, theta), finite_difference_jacobian(field, theta), rtol=2e-6, atol=1e-9)


def test_exact_own_field_differs_from_common_potential_and_decomposition():
    model, theta = synthetic_problem()
    j0 = jacobian(model.local, theta)
    j1 = jacobian(model.exact, theta)
    a0, a1 = antisymmetric(j0), antisymmetric(j1)
    ad = antisymmetric(jacobian(lambda p: model.exact(p)-model.local(p), theta))
    ac = antisymmetric(jacobian(model.conservative, theta))
    torch.testing.assert_close(ac, torch.zeros_like(ac), atol=1e-14, rtol=0)
    assert a1.norm() > 1e-3
    assert not torch.allclose(model.exact(theta), model.conservative(theta))
    for b in model.blocks:
        torch.testing.assert_close(a1[b.index, b.index], torch.zeros_like(a1[b.index, b.index]), atol=1e-14, rtol=0)
    torch.testing.assert_close(a0, a1-ad, atol=1e-14, rtol=1e-12)
    torch.testing.assert_close(a0.square().sum(), a1.square().sum()+ad.square().sum()-2*(a1*ad).sum())
    am = antisymmetric(jacobian(lambda p: model.field(p, .4), theta))
    torch.testing.assert_close(am, a1-.6*ad, atol=1e-14, rtol=1e-12)


@pytest.mark.parametrize("alpha", [0., 1.])
def test_matrix_free_product_matches_dense(alpha):
    model, theta = synthetic_problem()
    field = lambda p: model.field(p, alpha)
    v = torch.linspace(-1., 1., theta.numel(), dtype=theta.dtype)
    torch.testing.assert_close(antisymmetric_product(field, theta, v), antisymmetric(jacobian(field, theta)) @ v, rtol=1e-12, atol=1e-14)


def test_binary_mask_changes_only_selected_hidden_block():
    model, theta = synthetic_problem()
    masked, local, exact = model.field(theta, (0, 1)), model.local(theta), model.exact(theta)
    torch.testing.assert_close(masked[model.blocks[0].index], local[model.blocks[0].index])
    torch.testing.assert_close(masked[model.blocks[1].index], exact[model.blocks[1].index])
    torch.testing.assert_close(masked[model.blocks[-1].index], local[model.blocks[-1].index])
    for bad in [(1,), (-1, 0), float("nan"), theta[0].sigmoid(), (theta[0].sigmoid(), 1)]:
        with pytest.raises(ValueError):
            model.field(theta, bad)


def test_selection_uses_joint_measured_cost_and_retains_ties():
    assert len(restoration_masks(4)) == 16
    records = [dict(mask="0000", peak_allocated_mib=100, accuracy=.6),
               dict(mask="1000", peak_allocated_mib=500, accuracy=.7),
               dict(mask="0011", peak_allocated_mib=200, accuracy=.75),
               dict(mask="0101", peak_allocated_mib=200, accuracy=.75),
               dict(mask="1111", peak_allocated_mib=600, accuracy=.8)]
    assert [r["mask"] for r in pareto_frontier(records)] == ["0000", "0011", "0101", "1111"]
    with pytest.raises(ValueError):
        pareto_frontier([dict(peak_allocated_mib=float("nan"), accuracy=.5)])


def test_reference_hashes():
    assert verify_reference()["license"] == "MIT"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Original helper hardcodes CUDA float64")
def test_archived_dense_decorrelation_gradient_normalization():
    torch.manual_seed(7)
    classes = gradient_classes()
    args = classes["nmseargsstruct"](4, 2, 3, .8, .1, .01, .01, .9, "ebd")
    native = classes["LossFullyConnected"](args)
    x = torch.randn(5, 3, dtype=torch.float64, device="cuda")
    weight = torch.randn(4, 3, dtype=x.dtype, device=x.device, requires_grad=True)
    u = x @ weight.T
    h = u.relu()
    error = torch.randn(5, 2, dtype=x.dtype, device=x.device)
    history = native.Rehk.detach().clone()
    r = .8*history + .2*(error.T @ h)/5
    objective = .5*r.square().sum()/.2
    expected = torch.autograd.grad(objective, weight)[0]
    with torch.no_grad():
        values = native(h, u, error, x, 1.)
    torch.testing.assert_close(values[4], expected, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(native.Rehk, r)
    assert values[5] == 0  # Native bias update is omitted.


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Original helper hardcodes CUDA float64")
@pytest.mark.parametrize("kernel,stride", [(3, 1), (2, 2)])
def test_archived_conv_decorrelation_gradient_normalization(kernel, stride):
    torch.manual_seed(7)
    classes = gradient_classes()
    dim = 4 if stride == 1 else 2
    args = classes["nmseargsstructCNN_LC"]([dim, dim], 2, [4, 4], .8, .1, .01, 2, 3, kernel, 5, stride, .01, "ebd")
    native = classes["LossConvolutive"](args)
    x = torch.randn(5, 2, 4, 4, dtype=torch.float64, device="cuda")
    weight = torch.randn(3, 2, kernel, kernel, dtype=x.dtype, device=x.device, requires_grad=True)
    u = F.conv2d(x, weight, padding=(kernel-1)//2, stride=stride)
    h = u.relu()
    error = torch.randn(5, 2, dtype=x.dtype, device=x.device)
    history = native.ReHk.detach().clone()
    r = .8*history + .2*torch.einsum("bq,bpmn->qpmn", error, h)/5
    expected = torch.autograd.grad(.5*r.square().sum()/.2, weight)[0]
    with torch.no_grad():
        values = native(weight, h, u, error, x, None)
    torch.testing.assert_close(values[2].permute(1, 0, 2, 3), expected, atol=1e-11, rtol=1e-11)
    torch.testing.assert_close(native.ReHk, r)
