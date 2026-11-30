"""Individual native update contributions, including the source's conventions.

These are manual update terms, not an assertion that the complete EBD field
is the gradient of one scalar objective. The readout uses the task residual.
All contractions below operate in the supplied statistics precision.
"""

from dataclasses import dataclass

import torch
from torch.nn import functional as F


@dataclass(frozen=True)
class Contributions:
    decorrelation_or_task: torch.Tensor
    covariance: torch.Tensor
    sparsity: torch.Tensor


def task_loss(logits, targets, normalization="mean_squared"):
    if logits.shape != targets.shape or logits.ndim != 2 or logits.shape[0] == 0:
        raise ValueError("Logits and targets must have matching nonempty [batch, classes] shapes")
    error = logits - targets
    if normalization == "mean_squared":
        return error.square().mean()
    if normalization == "half_squared_sum":
        return .5 * error.square().sum() / len(error)
    raise ValueError("Unknown task normalization")


def own_surrogate(correlation, decay):
    """Scalar whose local derivative matches the native unweighted hidden term."""
    if not 0 <= decay < 1:
        raise ValueError("Correlation decay must be in [0, 1)")
    return .5 * correlation.square().sum() / (1 - decay)


def correlation_update(error, activity, previous, decay):
    batch = activity.shape[0]
    moment = error.T @ activity / batch if activity.ndim == 2 else torch.einsum("bq,bpmn->qpmn", error, activity) / batch
    return decay * previous + (1 - decay) * moment


def convolution_weight_pullback(incoming, signal, *, kernel, stride, padding):
    """Source convolution identity. Signal is [out_channel, batch, h, w]."""
    if stride > 1:
        expanded = signal.new_zeros(signal.shape[:2] + (incoming.shape[2] + 2 * padding - kernel + 1,
                                                       incoming.shape[3] + 2 * padding - kernel + 1))
        expanded[:, :, 0::stride, 0::stride] = signal
        signal = expanded
    return (F.conv2d(incoming.permute(1, 0, 2, 3), signal, padding=padding)
            / incoming.shape[0]).permute(1, 0, 2, 3).contiguous()


def convolution_contributions(weight, incoming, preactivation, activity, error, correlation, *, stride, padding, ridge):
    signal = torch.einsum("bpmn,qpmn,bq->pbmn", preactivation > 0, correlation, error)
    kwargs = dict(kernel=weight.shape[-1], stride=stride, padding=padding)
    decorrelation = convolution_weight_pullback(incoming, signal, **kwargs)
    flat = activity.reshape(activity.shape[0], -1)
    l2, l1 = flat.norm(p=2, dim=1), flat.norm(p=1, dim=1)
    # Keep the source's operation order for the parity mode, including eps.
    sparsity_signal = torch.diag(1 / (l2 ** 3 + 1e-10)) @ (
        torch.diag(l2) ** 2 @ flat.sign() - torch.diag(l1) @ flat)
    sparsity = convolution_weight_pullback(incoming, sparsity_signal.reshape_as(activity).permute(1, 0, 2, 3), **kwargs)
    matrix = weight.reshape(weight.shape[0], -1)
    tall = matrix.shape[0] > matrix.shape[1]
    gram = matrix.T @ matrix if tall else matrix @ matrix.T
    inverse = torch.inverse(gram + ridge * torch.eye(len(gram), device=gram.device, dtype=gram.dtype))
    # The original code omits the factor two of a full -logdet derivative.
    covariance = (-matrix @ inverse if tall else -inverse @ matrix).reshape_as(weight)
    return Contributions(decorrelation, covariance, sparsity)


def dense_contributions(incoming, preactivation, activity, error, correlation, covariance, *, readout, ridge, solve_offset, task_factor):
    batch, width = activity.shape
    derivative = torch.ones_like(preactivation) if readout else preactivation > 0
    signal = error * task_factor if readout else error @ correlation
    decorrelation = (derivative * signal).T @ incoming / batch
    identity = torch.eye(width, dtype=activity.dtype, device=activity.device)
    solved = derivative * torch.linalg.solve(covariance + ridge * identity, activity + solve_offset, left=False)
    covariance_term = -2 * solved.T @ incoming / batch / width
    sparsity = activity.sign().T @ incoming / batch / width
    return Contributions(decorrelation, covariance_term, sparsity)
