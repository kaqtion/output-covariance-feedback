"""No-propagation EBD proposal and explicit one-time optimizer/history commit."""

from dataclasses import dataclass

import torch

from .cnn import LAYER_NAMES
from .histories import Histories, LayerHistory, validate_histories
from .objectives import (Contributions, convolution_contributions, correlation_update,
                         dense_contributions, task_loss)


def _versions(model, histories):
    tensors = list(model.parameters())
    for h in histories.layers:
        tensors += [h.correlation, h.initial_correlation]
        if h.covariance is not None:
            tensors.append(h.covariance)
    return tuple((id(t), t._version, t.requires_grad) for t in tensors)


@dataclass(frozen=True)
class LocalProposal:
    components: tuple[Contributions, ...]
    gradients: tuple[torch.Tensor, ...]
    next_histories: Histories
    mse: float
    learning_rate: float
    parent_histories: Histories
    parent_model: object
    parent_versions: tuple


@torch.no_grad()
def propose_local_update(model, histories, inputs, targets, *, epoch=0):
    config = model.config
    if config.cnn.negative_slope != 0:
        raise ValueError("Native EBD is implemented for ReLU networks only")
    validate_histories(model, histories)
    if targets.shape != (len(inputs), config.cnn.num_classes):
        raise ValueError("Targets must be [batch, num_classes]; use explicit one-hot targets")
    if inputs.dtype != config.parameter_dtype or inputs.device != model.conv1.weight.device:
        raise ValueError("Input device/precision differs from the configured model")
    if targets.device != inputs.device or not torch.isfinite(inputs).all() or not torch.isfinite(targets).all():
        raise ValueError("Inputs and targets must be finite and on the same device")
    schedule = config.schedule.at_epoch(epoch)
    decay, cov_decay = schedule["correlation_decay"], schedule["covariance_decay"]
    logits, caches = model.forward_with_cache(inputs)
    dtype = config.statistics_dtype
    error = logits.to(dtype) - targets.to(dtype)
    next_layers, components, gradients = [], [], []
    for i, (layer, cache, history) in enumerate(zip(model.layers, caches, histories.layers)):
        incoming, u, h = (v.to(dtype) for v in (cache.incoming, cache.preactivation, cache.activity))
        correlation = correlation_update(error, h, history.correlation, decay)
        covariance = None
        if i < 3:
            terms = convolution_contributions(layer.weight.to(dtype), incoming, u, h, error, correlation,
                                              stride=layer.stride[0], padding=layer.padding[0], ridge=config.convolution_ridge)
        else:
            covariance = cov_decay * history.covariance + (1 - cov_decay) * (h.T @ h / len(h))
            task_factor = 1. if config.task_normalization == "half_squared_sum" else 2. / config.cnn.num_classes
            terms = dense_contributions(incoming, u, h, error, correlation, covariance, readout=i == 4,
                                        ridge=config.covariance_ridge, solve_offset=config.dense_solve_offset, task_factor=task_factor)
        gradient = (config.decorrelation_coefficients[i] * terms.decorrelation_or_task
                    + config.covariance_coefficients[i] * terms.covariance
                    + config.sparsity_coefficients[i] * terms.sparsity).to(layer.weight.dtype)
        if not torch.isfinite(gradient).all() or not torch.isfinite(correlation).all():
            raise FloatingPointError(f"Non-finite EBD proposal in {LAYER_NAMES[i]}")
        if covariance is not None and not torch.isfinite(covariance).all():
            raise FloatingPointError(f"Non-finite covariance in {LAYER_NAMES[i]}")
        components.append(terms)
        gradients.append(gradient)
        next_layers.append(LayerHistory(correlation, history.initial_correlation.clone(), covariance))
    return LocalProposal(tuple(components), tuple(gradients),
                         Histories(tuple(next_layers), histories.policy, histories.commits + 1,
                                   histories.initial_retention * decay),
                         task_loss(logits.to(dtype), targets.to(dtype)).item(), schedule["learning_rate"],
                         histories, model, _versions(model, histories))


def make_optimizer(model):
    config = model.config
    return torch.optim.Adam(model.parameters(), lr=config.schedule.learning_rate, betas=config.adam_betas,
                            eps=config.adam_epsilon, weight_decay=config.weight_decay, foreach=False)


def commit_local_update(model, optimizer, histories, proposal):
    """Return new histories after the optimizer step; reject stale/reused proposals.

    Callers must retain the returned history object. Ordinary in-place changes
    invalidate proposals; writing through Tensor.data is outside this contract.
    """
    if proposal.parent_model is not model or proposal.parent_histories is not histories or _versions(model, histories) != proposal.parent_versions:
        raise ValueError("Proposal is stale or belongs to a different anchor")
    expected = {id(p) for p in model.parameters()}
    actual = [p for group in optimizer.param_groups for p in group["params"]]
    if len(actual) != len(expected) or {id(p) for p in actual} != expected:
        raise ValueError("Optimizer must own exactly this model's parameters")
    validate_histories(model, proposal.next_histories)
    for layer, gradient in zip(model.layers, proposal.gradients):
        if gradient.shape != layer.weight.shape or not torch.isfinite(gradient).all():
            raise ValueError("Invalid proposed gradient")
    optimizer.zero_grad(set_to_none=True)
    for group in optimizer.param_groups:
        group["lr"] = proposal.learning_rate
    for layer, gradient in zip(model.layers, proposal.gradients):
        # None makes Adam skip both moments and coupled weight decay. A zero
        # gradient would still move a frozen parameter. Histories still advance.
        if layer.weight.requires_grad:
            layer.weight.grad = gradient.detach().clone()
    optimizer.step()
    if any(not torch.isfinite(p).all() for p in model.parameters()):
        raise FloatingPointError("Optimizer produced non-finite parameters; discard this failed branch")
    return proposal.next_histories
