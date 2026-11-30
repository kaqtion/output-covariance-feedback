"""Same-forward covariance feedback; statistics/solves never enter autograd."""

import math

import torch
from torch.nn import functional as F

from .resnet import task_loss


RULES = ("bp", "global_raw", "global_corrected", "own_raw", "own_corrected")


@torch.no_grad()
def covariance(first, second):
    if first.ndim != 2 or second.ndim != 2 or len(first) != len(second) or len(first) < 2:
        raise ValueError("Covariance requires paired matrices with at least two samples")
    x, y = first.detach().double(), second.detach().double()
    x, y = x - x.mean(0), y - y.mean(0)
    return x.T @ y / len(x)


@torch.no_grad()
def estimate_feedback(logits, code, contribution, *, rule, ridge_relative=1e-3, ridge_floor=1e-12,
                      diagnostics=False):
    if rule not in RULES[1:]:
        raise ValueError("A covariance feedback rule is required")
    if any(not math.isfinite(v) or v < 0 for v in (ridge_relative, ridge_floor)):
        raise ValueError("Finite nonnegative ridge settings required")
    sigma = covariance(code, code)
    cross = covariance(contribution if rule.startswith("own") else logits, code)
    epsilon = 0.
    matrix = cross
    solve_residual = 0.
    if rule.endswith("corrected"):
        epsilon = max(ridge_floor, ridge_relative * float(sigma.trace()) / len(sigma))
        system = sigma + epsilon * torch.eye(len(sigma), dtype=sigma.dtype, device=sigma.device)
        # No hidden fallback to transported readout weights or a pseudoinverse.
        factor, info = torch.linalg.cholesky_ex(system)
        if bool((info != 0).any()):
            raise FloatingPointError("Feedback covariance is not positive definite at the declared ridge")
        matrix = torch.cholesky_solve(cross.T, factor).T
        if diagnostics:
            solve_residual = float((matrix @ system - cross).norm() / cross.norm().clamp_min(1e-30))
    if not torch.isfinite(matrix).all():
        raise FloatingPointError("Non-finite feedback matrix")
    record = dict(ridge=epsilon)
    if diagnostics:
        eigenvalues = torch.linalg.eigvalsh(sigma)
        threshold = max(float(eigenvalues[-1]), 0.) * len(sigma) * torch.finfo(sigma.dtype).eps
        rank = int((eigenvalues > threshold).sum())
        record.update(eigenvalues=eigenvalues.cpu().tolist(), numerical_rank=rank,
                      condition_number=float(eigenvalues[-1] / eigenvalues[0]) if rank == len(sigma) else None,
                      solve_relative_residual=solve_residual)
    return matrix, record


@torch.no_grad()
def output_derivative(logits, labels, loss):
    targets = F.one_hot(labels, logits.shape[1]).to(logits.dtype)
    if loss == "mse":
        return 2 * (logits.detach() - targets) / logits.numel()
    if loss == "cross_entropy":
        return (logits.detach().softmax(1) - targets) / len(logits)
    raise ValueError("Unknown loss")


def assign_local_gradients(model, output, labels, *, rule, loss="mse", ridge_relative=1e-3, ridge_floor=1e-12):
    if rule not in RULES[1:] and rule != "direct_exact":
        raise ValueError("Local covariance or exact-direct rule required")
    delta = output_derivative(output.logits, labels, loss)
    for module, head, code, term in zip(model.modules_local, model.readouts, output.codes, output.contributions):
        if rule == "direct_exact":
            feedback = head.weight.detach().double()
        else:
            feedback, _ = estimate_feedback(output.logits, code, term, rule=rule,
                                            ridge_relative=ridge_relative, ridge_floor=ridge_floor)
        signal = (delta.double() @ feedback).to(code.dtype)
        parameters = tuple(module.parameters())
        gradients = torch.autograd.grad(code, parameters, grad_outputs=signal)
        for parameter, gradient in zip(parameters, gradients):
            parameter.grad = gradient.detach()
    objective = task_loss(output.logits, labels, loss)
    heads = tuple(p for p in model.head_parameters() if p.requires_grad)
    if heads:
        gradients = torch.autograd.grad(objective, heads)
        for parameter, gradient in zip(heads, gradients):
            parameter.grad = gradient.detach()
    return objective.detach()


def vector_metrics(actual, reference):
    a, b = actual.detach().double().flatten(), reference.detach().double().flatten()
    an, bn = float(a.norm()), float(b.norm())
    return dict(norm=an, reference_norm=bn,
                cosine=float(torch.dot(a, b) / (a.norm() * b.norm())) if an > 0 and bn > 0 else None,
                relative_error=float((a - b).norm()) / bn if bn > 0 else None)
