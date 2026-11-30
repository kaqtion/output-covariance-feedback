"""Dense and matrix-free conditional update-field geometry."""

import torch


def jacobian(field, theta):
    return torch.autograd.functional.jacobian(field, theta, strict=True)


def antisymmetric(matrix):
    return 0.5*(matrix-matrix.T)


def finite_difference_jacobian(field, theta, epsilon=1e-5):
    if epsilon <= 0:
        raise ValueError("positive finite-difference step required")
    columns = []
    for j in range(theta.numel()):
        step = torch.zeros_like(theta)
        step[j] = epsilon
        plus = (theta.detach()+step).requires_grad_()
        minus = (theta.detach()-step).requires_grad_()
        columns.append(((field(plus)-field(minus))/(2*epsilon)).detach())
    return torch.stack(columns, dim=1)


def antisymmetric_product(field, theta, vector):
    """A v = (Jv - J.T v)/2; not an eigenvalue/spectral-norm estimator."""
    _, jv = torch.autograd.functional.jvp(field, theta, vector, strict=True)
    _, jtv = torch.autograd.functional.vjp(field, theta, vector, strict=True)
    return 0.5*(jv-jtv)


def frobenius_probe(field, theta, *, draws=128, seed=0):
    if draws < 2:
        raise ValueError("At least two draws required for Monte Carlo standard error")
    generator = torch.Generator(device=theta.device).manual_seed(seed)
    values = []
    for _ in range(draws):
        v = (2*torch.randint(2, theta.shape, generator=generator, device=theta.device)-1).to(theta.dtype)
        values.append(antisymmetric_product(field, theta, v).square().sum().detach())
    values = torch.stack(values)
    return {"squared_frobenius_estimate": values.mean().item(),
            "monte_carlo_standard_error": (values.std(unbiased=True)/draws**0.5).item(),
            "draws": draws, "probe_seed": seed}


def block_norms(matrix, blocks):
    return [[torch.linalg.vector_norm(matrix[a.index, b.index]).item() for b in blocks] for a in blocks]
