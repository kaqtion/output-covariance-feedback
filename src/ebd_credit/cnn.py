"""Four-hidden-block CIFAR backbone with explicit local forward caches."""

from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F

from .config import EBDConfig

LAYER_NAMES = ("conv1", "conv2", "conv3", "fc3", "fc4")
HIDDEN_NAMES = LAYER_NAMES[:-1]


@dataclass(frozen=True)
class LayerCache:
    incoming: torch.Tensor
    preactivation: torch.Tensor
    activity: torch.Tensor


class EBDCNN(nn.Module):
    def __init__(self, config: EBDConfig, device="cpu"):
        super().__init__()
        self.config = config
        c1, c2, c3 = config.cnn.channels
        # Source initialization is performed in CPU float32 before casting.
        self.conv1 = nn.Conv2d(3, c1, 5, padding=2, device="cpu", dtype=torch.float32)
        self.conv2 = nn.Conv2d(c1, c2, 5, padding=2, device="cpu", dtype=torch.float32)
        self.conv3 = nn.Conv2d(c2, c3, 2, stride=2, device="cpu", dtype=torch.float32)
        self.fc3 = nn.Linear(c3 * 16, config.cnn.hidden_width, device="cpu", dtype=torch.float32)
        self.fc4 = nn.Linear(config.cnn.hidden_width, config.cnn.num_classes, device="cpu", dtype=torch.float32)
        with torch.no_grad():
            for layer in self.layers:
                fan_in = layer.weight[0].numel()
                std = math.sqrt(2.) * math.sqrt(1 / config.cnn.initialization_scale) / math.sqrt(fan_in)
                if config.cnn.initialization == "gaussian":
                    layer.weight.copy_(torch.randn_like(layer.weight) * std)
                else:
                    layer.weight.uniform_(-math.sqrt(3.) * std, math.sqrt(3.) * std)
                layer.bias.zero_()
                layer.bias.requires_grad_(False)
        self.to(device=device, dtype=config.parameter_dtype)
        self._dropout_seed = None  # set per training step; never part of the state dict

    def set_dropout_seed(self, seed):
        """Fix the dropout mask for the next forward passes.

        Masks come from this seed rather than a running stream, so every forward pass within one training step
        draws the same mask. A diagnostic pass taken before the training pass therefore neither changes the mask
        training uses nor differs from it.
        """
        self._dropout_seed = None if seed is None else int(seed)

    @property
    def layers(self):
        return tuple(getattr(self, name) for name in LAYER_NAMES)

    @property
    def history_shapes(self):
        c1, c2, c3 = self.config.cnn.channels
        q = self.config.cnn.num_classes
        return ((q, c1, 32, 32), (q, c2, 16, 16), (q, c3, 4, 4),
                (q, self.config.cnn.hidden_width), (q, q))

    def activation_derivative(self, preactivation):
        """Derivative of the hidden activation: the ReLU mask, or 1 and the negative slope for leaky ReLU."""
        slope = self.config.cnn.negative_slope
        active = preactivation > 0
        return active if slope == 0 else torch.where(active, torch.ones_like(preactivation), torch.full_like(preactivation, slope))

    def forward_with_cache(self, x):
        if x.ndim != 4 or tuple(x.shape[1:]) != (3, 32, 32) or x.shape[0] < 1:
            raise ValueError("Expected a nonempty [batch, 3, 32, 32] input")
        slope, caches = self.config.cnn.negative_slope, []
        p = self.config.cnn.dropout
        for i, layer in enumerate(self.layers):
            u = layer(x)
            h = u if i == 4 else u.relu() if slope == 0 else F.leaky_relu(u, slope)
            caches.append(LayerCache(x, u, h))  # fc3's cached activity is the pre-dropout activity
            if i == 3 and p > 0 and self.training:
                h = self._dropout(h, p)  # the readout's incoming activity is the dropped one
            x = F.avg_pool2d(h, 2) if i < 2 else h.flatten(1) if i == 2 else h
        return x, tuple(caches)

    def _dropout(self, h, p):
        if self._dropout_seed is None:
            raise RuntimeError("Dropout is enabled but no per-step seed was set; call set_dropout_seed first")
        generator = torch.Generator(device=h.device).manual_seed(self._dropout_seed)
        keep = torch.rand(h.shape, generator=generator, device=h.device, dtype=h.dtype) >= p
        return h * keep / (1 - p)

    def forward(self, x):
        return self.forward_with_cache(x)[0]
