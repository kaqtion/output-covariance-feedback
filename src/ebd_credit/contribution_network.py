"""Frozen ResNet stages with local nonlinear modules and additive predictions.

The scientific runner initially permits only isolated modules. Nonzero coupling
is available for forward/locality tests; its empirical study has separate gates.
"""

from contextlib import nullcontext
from copy import deepcopy
from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F

from .resnet import CIFARResNet, ResNetConfig


@dataclass
class ContributionOutput:
    logits: torch.Tensor
    codes: tuple
    contributions: tuple
    maps: tuple
    features: tuple


class ContributionNetwork(nn.Module):
    def __init__(self, backbone, *, code_width=32, seed=2026, coupling=0.):
        super().__init__()
        if type(code_width) is not int or code_width < 1 or not math.isfinite(coupling) or coupling < 0:
            raise ValueError("Positive code width and nonnegative finite coupling required")
        self.backbone = deepcopy(backbone)
        self.base_head = self.backbone.head
        self.backbone.head = nn.Identity()
        self.code_width, self.seed, self.coupling = code_width, seed, float(coupling)
        channels = [backbone.config.width * 2**i for i in range(3)]
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.modules_local = nn.ModuleList([nn.Sequential(nn.Conv2d(c, code_width, 3, padding=1), nn.GELU())
                                                for c in channels])
            self.readouts = nn.ModuleList([nn.Linear(code_width, backbone.config.num_classes, bias=False) for _ in channels])
            for i, c in enumerate(channels[:2]):
                projection = torch.randn(c, code_width, 1, 1) / math.sqrt(code_width)
                self.register_buffer(f"projection_{i}", projection)
        self.register_buffer("coupling_scales", torch.ones(2))
        self.configure_phase("fixed_readout")

    def config_dict(self):
        return dict(backbone=self.backbone.config.to_dict(), code_width=self.code_width,
                    seed=self.seed, coupling=self.coupling)

    @classmethod
    def from_config(cls, config):
        return cls(CIFARResNet(ResNetConfig(**config["backbone"])), code_width=config["code_width"],
                   seed=config["seed"], coupling=config["coupling"])

    def train(self, mode=True):
        # New modules have no stochastic/train-mode layers; all BN must stay frozen.
        return super().train(False)

    def configure_phase(self, phase):
        if phase not in {"fixed_readout", "joint", "readouts"}:
            raise ValueError("Unknown contribution training phase")
        self.eval()
        self.requires_grad_(False)
        self.modules_local.requires_grad_(phase != "readouts")
        self.base_head.requires_grad_(phase != "fixed_readout")
        self.readouts.requires_grad_(phase != "fixed_readout")
        self.phase = phase

    def head_parameters(self):
        return tuple(self.base_head.parameters()) + tuple(self.readouts.parameters())

    def _output(self, features, maps, *, local):
        codes = tuple(v.mean((2, 3)) for v in maps)
        terms = tuple(a(u.detach() if local else u) for a, u in zip(self.readouts, codes))
        base = features[-1].mean((2, 3))
        logits = self.base_head(base.detach() if local else base)
        for term in terms:
            logits = logits + term
        return ContributionOutput(logits, codes, terms, tuple(maps), tuple(features))

    def from_features(self, features, *, local=False):
        if self.coupling != 0 or len(features) != 3:
            raise ValueError("Cached stage features require three isolated stages")
        maps = [module(h.detach()) for module, h in zip(self.modules_local, features)]
        return self._output(features, maps, local=local)

    def forward(self, x, *, local=False):
        features, maps = [], []
        with torch.no_grad() if local else nullcontext():
            h = self.backbone.stem(x)
        for i, stage in enumerate(self.backbone.stages):
            if local:
                h = h.detach()
            with torch.no_grad() if local else nullcontext():
                for block in stage:
                    h, _ = block(h)
            features.append(h)
            v = self.modules_local[i](h.detach() if local else h)
            maps.append(v)
            if i < 2 and self.coupling:
                injection = F.conv2d(v, getattr(self, f"projection_{i}"))
                h = h + self.coupling * self.coupling_scales[i] * injection
        return self._output(features, maps, local=local)


@torch.no_grad()
def cache_stage_features(model, inputs, *, batch_size=256):
    if model.coupling:
        raise ValueError("Coupled stage features change with module parameters")
    device = next(model.parameters()).device
    chunks = [[], [], []]
    for start in range(0, len(inputs), batch_size):
        h = model.backbone.stem(inputs[start:start + batch_size].to(device))
        for i, stage in enumerate(model.backbone.stages):
            for block in stage:
                h, _ = block(h)
            chunks[i].append(h.cpu())
    return tuple(torch.cat(values) for values in chunks)
