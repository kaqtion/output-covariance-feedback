"""CIFAR ResNet (6n+2 layers), option-A shortcuts, and per-convolution local OCF.

The forward network is a post-activation ResNet. In local mode every convolution
receives a detached input; shortcut inputs are detached too. A site's VJP covers
its own convolution, BatchNorm affine transform, addition and ReLU only. There is
no differentiation through another site's weights. BN running statistics are
frozen in transfer for all rules. This is an explicit OCF residual-network port,
not a native EBD residual update.
"""

from dataclasses import asdict, dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class ResNetConfig:
    depth: int = 20
    width: int = 16
    num_classes: int = 100

    def __post_init__(self):
        if type(self.depth) is not int or self.depth < 8 or (self.depth - 2) % 6:
            raise ValueError("CIFAR ResNet depth must be 6n+2, n >= 1")
        if type(self.width) is not int or self.width < 1 or type(self.num_classes) is not int or self.num_classes < 2:
            raise ValueError("Positive width and at least two classes required")

    def to_dict(self):
        return asdict(self)


class LocalConv(nn.Module):
    def __init__(self, incoming, outgoing, stride=1):
        super().__init__()
        self.conv = nn.Conv2d(incoming, outgoing, 3, stride=stride, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(outgoing)

    def forward(self, x, *, residual=None, local=False):
        h = self.bn(self.conv(x.detach() if local else x))
        if residual is not None:
            h = h + (residual.detach() if local else residual)
        return F.relu(h, inplace=False)


class ResidualBlock(nn.Module):
    def __init__(self, incoming, outgoing, stride):
        super().__init__()
        self.first = LocalConv(incoming, outgoing, stride)
        self.second = LocalConv(outgoing, outgoing)
        self.stride, self.extra = stride, outgoing - incoming

    def shortcut(self, x):
        x = x[:, :, ::self.stride, ::self.stride]
        if self.extra:
            x = F.pad(x, (0, 0, 0, 0, self.extra // 2, self.extra - self.extra // 2))
        return x

    def forward(self, x, *, local=False):
        first = self.first(x, local=local)
        second = self.second(first, residual=self.shortcut(x), local=local)
        return second, (first, second)


class CIFARResNet(nn.Module):
    def __init__(self, config=ResNetConfig()):
        super().__init__()
        self.config = config
        self.stem = LocalConv(3, config.width)
        incoming, stages = config.width, []
        for stage in range(3):
            blocks, outgoing = [], config.width * 2**stage
            for index in range((config.depth - 2) // 6):
                blocks.append(ResidualBlock(incoming, outgoing, 2 if stage and index == 0 else 1))
                incoming = outgoing
            stages.append(nn.ModuleList(blocks))
        self.stages = nn.ModuleList(stages)
        self.head = nn.Linear(incoming, config.num_classes)
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")

    def sites(self):
        result = [("stem", self.stem)]
        for i, stage in enumerate(self.stages):
            for j, block in enumerate(stage):
                result.extend([(f"stages.{i}.{j}.first", block.first), (f"stages.{i}.{j}.second", block.second)])
        return result

    def forward_with_sites(self, x, *, local=False):
        if x.ndim != 4 or tuple(x.shape[1:]) != (3, 32, 32) or not len(x):
            raise ValueError("Expected nonempty CIFAR input [N,3,32,32]")
        x = self.stem(x, local=local)
        activities = [x]
        for stage in self.stages:
            for block in stage:
                x, values = block(x, local=local)
                activities.extend(values)
        features = x.mean((2, 3))
        logits = self.head(features.detach() if local else features)
        return logits, tuple(activities), features

    def forward(self, x):
        return self.forward_with_sites(x)[0]

    def transfer_mode(self, rule):
        if rule not in {"head", "bp", "ocf"}:
            raise ValueError("ResNet supports head, bp and ocf; residual EBD is not specified")
        # Also freeze running statistics for head-only: no hidden adaptation through BN buffers.
        self.eval()
        for name, parameter in self.named_parameters():
            parameter.requires_grad_(rule != "head" or name.startswith("head."))


class ResNetOCF:
    """Float64 moment EMA over complete post-activation spatial coordinates at every site."""

    def __init__(self, moments, output_mean, activity_means, shapes, *, decay):
        if not math.isfinite(decay) or not 0 <= decay <= 1:
            raise ValueError("OCF decay must lie in [0,1]")
        self.moments, self.output_mean = moments, output_mean
        self.activity_means, self.shapes, self.decay = activity_means, shapes, decay

    @classmethod
    @torch.no_grad()
    def calibrate(cls, model, inputs, *, decay, batch_size):
        if model.training or not len(inputs) or batch_size < 1:
            raise ValueError("OCF calibration requires evaluation mode and nonempty training inputs")
        device = next(model.parameters()).device
        moments = means = output = shapes = None
        for start in range(0, len(inputs), batch_size):
            logits, activities, _ = model.forward_with_sites(inputs[start:start + batch_size].to(device))
            logits = logits.double()
            if moments is None:
                shapes = [tuple(a.shape[1:]) for a in activities]
                moments = [torch.zeros(logits.shape[1], a[0].numel(), device=device, dtype=torch.float64) for a in activities]
                means = [torch.zeros_like(m[0]) for m in moments]
                output = torch.zeros(logits.shape[1], device=device, dtype=torch.float64)
            output += logits.sum(0)
            for m, mean, activity in zip(moments, means, activities):
                flat = activity.double().flatten(1)
                m += logits.T @ flat
                mean += flat.sum(0)
        n = len(inputs)
        return cls([m / n for m in moments], output / n, [m / n for m in means], shapes, decay=decay)

    @torch.no_grad()
    def update(self, logits, activities):
        if len(activities) != len(self.moments):
            raise ValueError("OCF site count changed")
        logits = logits.detach().double()
        for m, mean, activity, shape in zip(self.moments, self.activity_means, activities, self.shapes):
            if tuple(activity.shape[1:]) != shape:
                raise ValueError("OCF activity shape changed")
            flat = activity.detach().double().flatten(1)
            m.mul_(self.decay).add_(logits.T @ flat / len(logits), alpha=1 - self.decay)
            mean.mul_(self.decay).add_(flat.mean(0), alpha=1 - self.decay)
        self.output_mean.mul_(self.decay).add_(logits.mean(0), alpha=1 - self.decay)

    @torch.no_grad()
    def signals(self, error):
        return tuple((error.detach().double() @ (m - torch.outer(self.output_mean, mean))).reshape(len(error), *shape)
                     for m, mean, shape in zip(self.moments, self.activity_means, self.shapes))


def task_loss(logits, labels, loss):
    if loss == "mse":
        return F.mse_loss(logits, F.one_hot(labels, logits.shape[1]).to(logits.dtype))
    if loss == "cross_entropy":
        return F.cross_entropy(logits, labels)
    raise ValueError("loss must be mse or cross_entropy")


def assign_ocf_gradients(model, logits, activities, labels, feedback, *, coefficient, loss):
    """Local VJPs plus exact readout gradient; optimizer.step is the caller's responsibility."""
    if model.training or coefficient <= 0 or not math.isfinite(coefficient):
        raise ValueError("Local transfer requires frozen BN statistics and a positive coefficient")
    targets = F.one_hot(labels, logits.shape[1]).to(logits.dtype)
    error = (logits.softmax(1) if loss == "cross_entropy" else logits) - targets
    feedback.update(logits, activities)
    signals = feedback.signals(error)
    for (_, module), activity, signal in zip(model.sites(), activities, signals):
        params = tuple(module.parameters())
        gradients = torch.autograd.grad(activity, params, grad_outputs=(coefficient * signal / len(labels)).to(activity.dtype))
        for parameter, gradient in zip(params, gradients):
            parameter.grad = gradient.detach()
    objective = task_loss(logits, labels, loss)
    gradients = torch.autograd.grad(objective, tuple(model.head.parameters()))
    for parameter, gradient in zip(model.head.parameters(), gradients):
        parameter.grad = gradient.detach()
    return objective.detach()
