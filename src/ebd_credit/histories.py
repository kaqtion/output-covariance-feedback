"""Explicit learning statistics. Proposals own their tensors; parents are unchanged."""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class LayerHistory:
    correlation: torch.Tensor
    initial_correlation: torch.Tensor
    covariance: torch.Tensor | None = None

    def clone(self):
        return LayerHistory(self.correlation.detach().clone(), self.initial_correlation.detach().clone(),
                            None if self.covariance is None else self.covariance.detach().clone())


@dataclass(frozen=True)
class Histories:
    layers: tuple[LayerHistory, ...]
    policy: str
    commits: int = 0
    initial_retention: float = 1.

    def clone(self):
        return Histories(tuple(h.clone() for h in self.layers), self.policy, self.commits, self.initial_retention)

    def state_dict(self):
        return dict(policy=self.policy, commits=self.commits, initial_retention=self.initial_retention,
                    layers=[dict(correlation=h.correlation.clone(), initial_correlation=h.initial_correlation.clone(),
                                 covariance=None if h.covariance is None else h.covariance.clone()) for h in self.layers])

    @classmethod
    def from_state_dict(cls, state):
        return cls(tuple(LayerHistory(**v).clone() for v in state["layers"]), state["policy"],
                   state["commits"], state["initial_retention"])


def initialize_histories(model, *, generator=None, calibrated_correlations=None):
    config = model.config
    if config.history_policy == "calibrated" and calibrated_correlations is None:
        raise ValueError("Calibrated histories require an explicit training-only calibration pass; no reset fallback")
    if calibrated_correlations is not None:
        if config.history_policy != "calibrated" or len(calibrated_correlations) != 5:
            raise ValueError("Five calibrated correlations require the calibrated policy")
        for value, shape in zip(calibrated_correlations, model.history_shapes):
            if (tuple(value.shape) != shape or value.device != model.conv1.weight.device
                    or value.dtype != config.statistics_dtype or not torch.isfinite(value).all()):
                raise ValueError("Invalid calibrated correlation shape/device/precision/value")
    layers = []
    device, dtype = model.conv1.weight.device, config.statistics_dtype
    for i, shape in enumerate(model.history_shapes):
        if config.history_policy == "calibrated":
            correlation = calibrated_correlations[i].detach().clone()
        elif config.history_policy == "zero":
            correlation = torch.zeros(shape, device=device, dtype=dtype)
        elif i < 3:
            correlation = torch.randn(shape, device=device, dtype=dtype, generator=generator) * config.correlation_gain
        else:
            correlation = torch.empty(shape, device=device, dtype=dtype)
            correlation.normal_(mean=0., std=config.correlation_gain, generator=generator)
        covariance = None if i < 3 else config.covariance_initial * torch.eye(shape[-1], device=device, dtype=dtype)
        layers.append(LayerHistory(correlation, correlation.clone(), covariance))
    return Histories(tuple(layers), config.history_policy)


def validate_histories(model, histories):
    if histories.policy not in {"native_random", "zero", "calibrated"} or histories.policy != model.config.history_policy:
        raise ValueError("History policy differs from the resolved model configuration")
    if len(histories.layers) != 5 or histories.commits < 0 or not 0 <= histories.initial_retention <= 1:
        raise ValueError("Invalid history metadata")
    for i, (history, shape) in enumerate(zip(histories.layers, model.history_shapes)):
        for value in (history.correlation, history.initial_correlation):
            if tuple(value.shape) != shape or value.device != model.conv1.weight.device or value.dtype != model.config.statistics_dtype:
                raise ValueError("History shape, device or precision differs from model configuration")
            if value.requires_grad or not torch.isfinite(value).all():
                raise ValueError("Histories must be finite detached tensors")
        if i < 3:
            if history.covariance is not None:
                raise ValueError("The native convolution does not use a running covariance")
        elif history.covariance is None or tuple(history.covariance.shape) != (shape[-1], shape[-1]):
            raise ValueError("Dense covariance shape mismatch")
        elif (history.covariance.device != history.correlation.device or history.covariance.dtype != history.correlation.dtype
              or history.covariance.requires_grad or not torch.isfinite(history.covariance).all()):
            raise ValueError("Invalid dense covariance")


def initialization_contributions(histories):
    """Norms of the exact EMA split, not a claim of DFA update equivalence."""
    result = []
    for history in histories.layers:
        initial = histories.initial_retention * history.initial_correlation
        data = history.correlation - initial
        a, b = initial.norm().item(), data.norm().item()
        result.append(dict(retained_initial_norm=a, accumulated_data_norm=b,
                           data_to_initial_norm=None if a == 0 else b / a))
    return result
