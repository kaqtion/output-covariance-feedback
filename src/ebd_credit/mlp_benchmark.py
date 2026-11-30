"""E1: feedback-weight matching's benchmark (a fully connected network), with BP, DFA, FWM and OCF under one protocol.

The network is FWM's "medium" MLP (Lee & Lee, ICLR 2026; github.com/eai-lab/FeedbackWeightMatching, fcn/): 3072 ->
1000 -> 1000 -> 1000 -> classes, ReLU, no biases. Every rule here is our implementation; FWM is a port of the
released code with one documented deviation (``train_fwm_feedback``).

Learning signals for hidden layer k, with e = dL/dlogits of the mean cross-entropy (softmax - one-hot, / batch):
- BP: autograd.
- DFA (port of the released backend): delta_k = (e B_k) / sqrt(hidden) * relu'(u_k), with B_k orthogonal-initialized,
  row-normalized and fixed; the readout gets its exact gradient.
- FWM: DFA whose B_k are trained first (``train_fwm_feedback``), then hidden weights re-initialized from them
  (``weight_matching``).
- OCF: delta_k = (e F_k) * relu'(u_k) with F_k the tracked centered Cov(logits, h_k) (decay ``ocf_decay``, calibrated
  on the training subset); the readout gets its exact (local delta-rule) gradient.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F


class MLP(nn.Module):
    def __init__(self, *, input_dim=3072, hidden=1000, layers=4, classes=10):
        super().__init__()
        dims = [input_dim] + [hidden] * (layers - 1) + [classes]
        self.layers = nn.ModuleList(nn.Linear(a, b, bias=False) for a, b in zip(dims[:-1], dims[1:]))
        self.hidden, self.classes = hidden, classes

    def forward_with_cache(self, x):
        x = x.flatten(1)
        caches = []
        for layer in self.layers[:-1]:
            u = layer(x)
            h = u.relu()
            caches.append((x, u, h))
            x = h
        return self.layers[-1](x), caches

    def forward(self, x):
        return self.forward_with_cache(x)[0]


def orthogonal_feedback(classes, hidden, count, *, seed):
    """Released FWM/DFA default: orthogonal (classes x hidden) matrices with unit rows (``feed_init: orthogonal``)."""
    generator = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(count):
        q, _ = torch.linalg.qr(torch.randn(hidden, classes, generator=generator))
        out.append(F.normalize(q.T.contiguous(), dim=1))
    return out


def broadcast_step(model, caches, error, feedbacks, *, normalize):
    """Hidden-layer weight gradients from broadcast feedback and the readout's exact gradient (set as ``.grad``)."""
    for (x, u, _), layer, B in zip(caches, model.layers[:-1], feedbacks):
        signal = error @ B
        if normalize:
            signal = signal / math.sqrt(B.shape[1])
        layer.weight.grad = ((signal * (u > 0)).T @ x).detach()
    model.layers[-1].weight.grad = (error.T @ caches[-1][2]).detach()


def cross_entropy_error(logits, labels):
    """dL/dlogits of mean cross-entropy."""
    return (logits.softmax(1) - F.one_hot(labels, logits.shape[1]).to(logits.dtype)) / len(labels)


class OutputCovariance:
    """Tracked centered Cov(logits, h_k) for each hidden layer (moving averages of means and cross moments)."""

    def __init__(self, model, x, *, decay, batch=500):
        self.decay = decay
        with torch.no_grad():
            sums = None
            for s in range(0, len(x), batch):
                logits, caches = model.forward_with_cache(x[s:s + batch])
                parts = [logits.sum(0)] + [c[2].sum(0) for c in caches] + [logits.T @ c[2] for c in caches]
                sums = parts if sums is None else [a + b for a, b in zip(sums, parts)]
            n, k = len(x), len(model.layers) - 1
            self.mean_out = sums[0] / n
            self.mean_act = [v / n for v in sums[1:1 + k]]
            self.cross = [v / n for v in sums[1 + k:]]

    @torch.no_grad()
    def update(self, logits, caches):
        d, n = self.decay, len(logits)
        self.mean_out = d * self.mean_out + (1 - d) * logits.mean(0)
        for i, c in enumerate(caches):
            self.mean_act[i] = d * self.mean_act[i] + (1 - d) * c[2].mean(0)
            self.cross[i] = d * self.cross[i] + (1 - d) * logits.T @ c[2] / n

    def feedbacks(self):
        return [cross - torch.outer(self.mean_out, act) for cross, act in zip(self.cross, self.mean_act)]


def train_fwm_feedback(first_weight, teacher_hidden, x, *, classes, epochs=4, lr=1e-5, batch=64, seed=0):
    """Port of the released ``feed_train.py``: learn B_0..B_{L-2} so the linear chain B_i^T B_{i-1} mimics the teacher.

    Student (no activations, as released): z_0 = W_1 x with the pretrained first layer frozen, z_i = B_i^T B_{i-1} z_{i-1}.
    Loss = sum_i MSE(B_i^T B_{i-1} z_{i-1}, W_{i+1} z_{i-1}) + sum_i MSE(B_i B_i^T, I). Deviation from the released code:
    there the teacher layer is applied to the student's *new* activity (W_{i+1} z_i), which compares z_i with W_{i+1} z_i;
    here it is applied to the same input z_{i-1}, the objective W_{i+1} ~ B_i^T B_{i-1} that the paper describes.
    B are initialized uniform in [-0.01, 0.01] (released ``UNIFORM``) and trained with Adam(lr) for ``epochs`` passes.
    """
    generator = torch.Generator().manual_seed(seed)
    hidden, count = first_weight.shape[0], len(teacher_hidden) + 1
    device, dtype = first_weight.device, first_weight.dtype
    B = [((torch.rand(classes, hidden, generator=generator) * 2 - 1) * .01).to(device, dtype).requires_grad_(True) for _ in range(count)]
    optimizer = torch.optim.Adam(B, lr=lr)
    eye = torch.eye(classes, device=device, dtype=dtype)
    history = []
    for _ in range(epochs):
        order = torch.randperm(len(x), generator=generator)
        total = 0.
        for s in range(0, len(x) - batch + 1, batch):
            idx = order[s:s + batch].to(device)
            with torch.no_grad():
                z = x[idx].flatten(1) @ first_weight.T
            loss = sum(F.mse_loss(b @ b.T, eye) for b in B)
            for i, W in enumerate(teacher_hidden, start=1):
                student = z @ (B[i].T @ B[i - 1]).T
                with torch.no_grad():
                    target = z @ W.T
                loss = loss + F.mse_loss(student, target)
                z = student.detach()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += loss.item()
        history.append(total)
    return [F.normalize(b.detach(), dim=1) for b in B], history


@torch.no_grad()
def weight_matching(model, feedbacks, *, seed):
    """Released ``set_weight_matching`` with ``pretrained=False``: layer 0 re-drawn uniform in [-0.01, 0.01],
    W_{l} = B_l^T B_{l-1} for hidden-to-hidden layers, W_last = B_last, every row of layers[1:] normalized."""
    generator = torch.Generator().manual_seed(seed)
    first = model.layers[0].weight
    first.copy_(((torch.rand(first.shape, generator=generator) * 2 - 1) * .01).to(first))
    for i, layer in enumerate(model.layers[1:], start=1):
        weight = feedbacks[-1] if i == len(model.layers) - 1 else feedbacks[i].T @ feedbacks[i - 1]
        layer.weight.copy_(F.normalize(weight.to(layer.weight), dim=1))
