"""Conditional, smooth EBD fields with live outer derivatives.

Histories and the minibatch are fixed. No optimizer, regularization, or history
commit occurs here. Locality applies to the inner own-layer derivative; the
outer Jacobian must differentiate the entire numerical update field.
"""

from dataclasses import dataclass
import math
from numbers import Real

import torch
from torch import Tensor


@dataclass(frozen=True)
class Block:
    input_width: int
    output_width: int
    start: int
    stop: int

    @property
    def index(self):
        return slice(self.start, self.stop)


class SmoothEBD:
    """Tanh hidden layers, linear readout, .5 * mean(sum(error**2)).

    J_k = .5 ||lambda H_k + (1-lambda) h_k.T e / B||^2.
    source_scaling=True divides each hidden J by (1-lambda), matching
    the archived CNN's decorrelation-term normalization (before coefficients).
    It does not reproduce that CNN's activations, regularizers, or training.
    """

    def __init__(self, widths, x: Tensor, y: Tensor, histories, *, decay=0.8,
                 source_scaling=False):
        self.widths = tuple(widths)
        if len(self.widths) < 3 or any(not isinstance(w, int) or w <= 0 for w in self.widths):
            raise ValueError("Need positive integer widths and at least one hidden layer")
        if not 0 <= decay < 1:
            raise ValueError("decay must be in [0, 1)")
        if x.ndim != 2 or y.ndim != 2 or x.shape[0] == 0 or x.shape[0] != y.shape[0]:
            raise ValueError("Nonempty batch-first x and y required")
        if x.shape[1] != self.widths[0] or y.shape[1] != self.widths[-1]:
            raise ValueError("Input/target widths do not match")
        if len(histories) != len(self.widths)-2:
            raise ValueError("One fixed history per hidden layer required")
        tensors = (x, y, *histories)
        if any(t.dtype != x.dtype or t.device != x.device or not bool(torch.isfinite(t).all()) for t in tensors):
            raise ValueError("All fixed tensors must be finite with common dtype/device")
        for width, history in zip(self.widths[1:-1], histories):
            if history.shape != (width, self.widths[-1]):
                raise ValueError("History shape mismatch")
        self.x, self.y = x.detach().clone(), y.detach().clone()
        self.histories = tuple(h.detach().clone() for h in histories)
        self.decay = float(decay)
        self.scale = 1/(1-decay) if source_scaling else 1.0
        self.blocks = []
        start = 0
        for nin, nout in zip(self.widths[:-1], self.widths[1:]):
            stop = start + nout*nin + nout
            self.blocks.append(Block(nin, nout, start, stop))
            start = stop
        self.parameter_count = start

    def unpack(self, theta):
        if theta.ndim != 1 or theta.numel() != self.parameter_count:
            raise ValueError("Flat parameter shape mismatch")
        if theta.dtype != self.x.dtype or theta.device != self.x.device:
            raise ValueError("Parameter dtype/device mismatch")
        return [(theta[b.start:b.stop-b.output_width].reshape(b.output_width, b.input_width),
                 theta[b.stop-b.output_width:b.stop]) for b in self.blocks]

    def forward(self, theta):
        activities = [self.x]
        for k, (weight, bias) in enumerate(self.unpack(theta)):
            u = activities[-1] @ weight.T + bias
            activities.append(torch.tanh(u) if k < len(self.blocks)-1 else u)
        error = activities[-1] - self.y
        zeta = (1-self.decay)/self.x.shape[0]
        correlations = [self.decay*hist + zeta*h.T @ error
                        for hist, h in zip(self.histories, activities[1:-1])]
        objectives = [self.scale*0.5*r.square().sum() for r in correlations]
        task = 0.5*error.square().sum()/self.x.shape[0]
        return activities, error, correlations, objectives, task

    def local(self, theta):
        activities, error, correlations, _, _ = self.forward(theta)
        pieces = []
        factor = self.scale*(1-self.decay)/self.x.shape[0]
        for k, r in enumerate(correlations):
            # NO detach: this formula evaluates the local update, and its outer
            # derivative includes dependence on upstream input AND output error.
            delta = factor*(error @ r.T)*(1-activities[k+1].square())
            pieces.extend([(delta.T @ activities[k]).reshape(-1), delta.sum(0)])
        delta = error/self.x.shape[0]
        pieces.extend([(delta.T @ activities[-2]).reshape(-1), delta.sum(0)])
        return torch.cat(pieces)

    def exact(self, theta):
        if not theta.requires_grad:
            raise ValueError("exact field requires differentiable theta")
        _, _, _, objectives, task = self.forward(theta)
        return torch.cat([torch.autograd.grad(obj, theta, create_graph=True, retain_graph=True)[0][block.index]
                          for obj, block in zip([*objectives, task], self.blocks)])

    def field(self, theta, alpha=0.0):
        if isinstance(alpha, Tensor):
            raise ValueError("alpha must be constant numbers, not a parameter-dependent tensor")
        coefficients = [float(alpha)]*(len(self.blocks)-1) if isinstance(alpha, Real) else list(alpha)
        if len(coefficients) != len(self.blocks)-1 or any(not isinstance(a, Real) or not math.isfinite(a) or not 0 <= a <= 1 for a in coefficients):
            raise ValueError("Constant restoration fractions must be in [0, 1], one per hidden layer")
        local = self.local(theta)
        if all(a == 0 for a in coefficients):
            return local
        exact = self.exact(theta)
        return torch.cat([local[b.index]+a*(exact[b.index]-local[b.index])
                          for a, b in zip(coefficients, self.blocks[:-1])] + [local[self.blocks[-1].index]])

    def conservative(self, theta):
        *_, objectives, task = self.forward(theta)
        return torch.autograd.grad(task+sum(objectives), theta, create_graph=True)[0]

    def inner_decomposition(self, theta):
        """Independent value oracle ONLY: do not use its detached graph for J_G."""
        activities, error, _, _, task = self.forward(theta)
        local, omitted = [], []
        zeta = (1-self.decay)/self.x.shape[0]
        for b, h, hist in zip(self.blocks[:-1], activities[1:-1], self.histories):
            feature_r = self.decay*hist + zeta*h.T @ error.detach()
            error_r = self.decay*hist + zeta*h.detach().T @ error
            local.append(torch.autograd.grad(self.scale*0.5*feature_r.square().sum(), theta, retain_graph=True)[0][b.index])
            omitted.append(torch.autograd.grad(self.scale*0.5*error_r.square().sum(), theta, retain_graph=True)[0][b.index])
        local.append(torch.autograd.grad(task, theta)[0][self.blocks[-1].index])
        omitted.append(torch.zeros_like(local[-1]))
        return torch.cat(local), torch.cat(omitted)


def synthetic_problem(seed=7, widths=(2, 3, 2, 2), batch_size=5, *, source_scaling=False):
    generator = torch.Generator().manual_seed(seed)
    kwargs = dict(dtype=torch.float64, generator=generator)
    x = torch.randn(batch_size, widths[0], **kwargs)
    labels = torch.randint(widths[-1], (batch_size,), generator=generator)
    y = torch.nn.functional.one_hot(labels, widths[-1]).to(torch.float64)
    histories = [0.1*torch.randn(w, widths[-1], **kwargs) for w in widths[1:-1]]
    problem = SmoothEBD(widths, x, y, histories, source_scaling=source_scaling)
    theta = (0.3*torch.randn(problem.parameter_count, **kwargs)).requires_grad_()
    return problem, theta
