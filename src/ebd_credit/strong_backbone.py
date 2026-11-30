"""Standard-recipe pretraining of the project CNN's layer shapes, folded into the EBDCNN format.

The fine-tuning runners load backbones as EBDCNN snapshots: the same convolution and dense shapes, average pooling,
frozen biases and no normalization layers. A strongly pretrained backbone is produced by training those shapes with
batch normalization before each hidden activation, cross-entropy, SGD and augmentation, then folding each batch-norm
layer into the preceding layer's weights and a bias. At inference the folded network computes exactly the same
function, so every rule in the project runs on it unchanged; the folded biases stay frozen during fine-tuning,
as every backbone's biases do.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .cnn import EBDCNN, LAYER_NAMES
from .config import CNNConfig, EBDConfig, ScheduleConfig


class StandardCNN(nn.Module):
    """EBDCNN's layer shapes with batch norm before each hidden activation (pretraining only)."""

    def __init__(self, *, num_classes=100, channels=(128, 64, 64), hidden_width=1024, negative_slope=0., dropout=0.):
        super().__init__()
        c1, c2, c3 = channels
        if not 0 <= negative_slope < 1 or not 0 <= dropout < 1:
            raise ValueError("Slope and dropout must lie in [0, 1)")
        self.negative_slope, self.dropout = float(negative_slope), float(dropout)
        self.num_classes, self.channels, self.hidden_width = num_classes, tuple(channels), hidden_width
        self.conv1, self.bn1 = nn.Conv2d(3, c1, 5, padding=2, bias=False), nn.BatchNorm2d(c1)
        self.conv2, self.bn2 = nn.Conv2d(c1, c2, 5, padding=2, bias=False), nn.BatchNorm2d(c2)
        self.conv3, self.bn3 = nn.Conv2d(c2, c3, 2, stride=2, bias=False), nn.BatchNorm2d(c3)
        self.fc3, self.bn4 = nn.Linear(c3 * 16, hidden_width, bias=False), nn.BatchNorm1d(hidden_width)
        self.fc4 = nn.Linear(hidden_width, num_classes)
        for layer in (self.conv1, self.conv2, self.conv3, self.fc3):
            nn.init.kaiming_normal_(layer.weight, nonlinearity="relu" if negative_slope == 0 else "leaky_relu", a=negative_slope)

    def act(self, u):
        return u.relu() if self.negative_slope == 0 else F.leaky_relu(u, self.negative_slope)

    def forward(self, x):
        x = F.avg_pool2d(self.act(self.bn1(self.conv1(x))), 2)
        x = F.avg_pool2d(self.act(self.bn2(self.conv2(x))), 2)
        x = self.act(self.bn3(self.conv3(x))).flatten(1)
        x = self.act(self.bn4(self.fc3(x)))
        if self.dropout and self.training:
            x = F.dropout(x, self.dropout)
        return self.fc4(x)


def ebd_config(model):
    """EBDConfig describing the folded network (only the CNN fields matter for loading and inference)."""
    return EBDConfig(cnn=CNNConfig(num_classes=model.num_classes, channels=model.channels, hidden_width=model.hidden_width,
                                   negative_slope=model.negative_slope),
                     task_normalization="mean_squared", schedule=ScheduleConfig(kind="constant"))


@torch.no_grad()
def fold_batch_norm(model):
    """EBDCNN state dict (float64, CPU) computing ``model``'s inference function exactly.

    Each batch-norm layer y = gamma (u - mu) / sqrt(var + eps) + beta follows a bias-free layer u = W x, so
    W' = s W and b' = beta - s mu with s = gamma / sqrt(var + eps), per output channel or unit.
    """
    state = {}
    for name, bn in (("conv1", model.bn1), ("conv2", model.bn2), ("conv3", model.bn3), ("fc3", model.bn4)):
        weight = getattr(model, name).weight.detach().double().cpu()
        scale = bn.weight.detach().double().cpu() / torch.sqrt(bn.running_var.detach().double().cpu() + bn.eps)
        state[f"{name}.weight"] = weight * scale.view(-1, *([1] * (weight.dim() - 1)))
        state[f"{name}.bias"] = bn.bias.detach().double().cpu() - scale * bn.running_mean.detach().double().cpu()
    state["fc4.weight"] = model.fc4.weight.detach().double().cpu().clone()
    state["fc4.bias"] = model.fc4.bias.detach().double().cpu().clone()
    if set(state) != {f"{n}.{p}" for n in LAYER_NAMES for p in ("weight", "bias")}:
        raise AssertionError("Folded state must name exactly the EBDCNN parameters")
    return state


def folded_network(model, device="cpu"):
    """EBDCNN in float64 carrying the folded parameters."""
    network = EBDCNN(ebd_config(model), device=device)
    network.load_state_dict({k: v.to(device) for k, v in fold_batch_norm(model).items()})
    network.eval()
    return network


def augment(x, generator):
    """Random 32x32 crop of a 4-pixel reflect-padded image and a horizontal flip with probability 1/2, on device."""
    batch, device = x.shape[0], x.device
    padded = F.pad(x, (4, 4, 4, 4), mode="reflect")
    top = torch.randint(0, 9, (batch,), generator=generator, device=device)
    left = torch.randint(0, 9, (batch,), generator=generator, device=device)
    offsets = torch.arange(32, device=device)
    rows, cols = (top[:, None] + offsets)[:, None, :, None], (left[:, None] + offsets)[:, None, None, :]
    out = padded[torch.arange(batch, device=device)[:, None, None, None], torch.arange(x.shape[1], device=device)[None, :, None, None],
                 rows, cols]
    flip = torch.rand(batch, generator=generator, device=device) < .5
    return torch.where(flip[:, None, None, None], out.flip(-1), out)


def cosine_rate(base, step, total, warmup):
    """Linear warmup over ``warmup`` steps, then cosine decay to zero at ``total``."""
    if step < warmup:
        return base * (step + 1) / warmup
    return .5 * base * (1 + math.cos(math.pi * (step - warmup) / max(1, total - warmup)))
