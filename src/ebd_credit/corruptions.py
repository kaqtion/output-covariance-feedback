"""Deterministic common corruptions for 32x32 images (E3 robustness study).

Five corruption types at five severities, parameterized as in CIFAR-10-C (Hendrycks & Dietterich, ICLR 2019) and
generated in place from uint8 images, so no external corrupted dataset is downloaded. Brightness is an additive
shift of all channels in [0, 1] rather than CIFAR-10-C's HSV value shift; it is labelled as such in every output.
"""

import io

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

SEVERITIES = (1, 2, 3, 4, 5)
PARAMETERS = {
    "gaussian_noise": (.04, .06, .08, .09, .10),   # standard deviation in [0, 1] units
    "gaussian_blur": (.4, .6, .7, .8, 1.0),        # kernel sigma in pixels
    "contrast": (.75, .5, .4, .3, .15),            # factor applied around each image's mean
    "brightness_additive": (.05, .1, .15, .2, .3),  # additive shift in [0, 1] units
    "jpeg": (80, 65, 58, 50, 40),                  # JPEG quality
}


def _blur(images, sigma):
    radius = max(1, int(np.ceil(3 * sigma)))
    offsets = torch.arange(-radius, radius + 1, dtype=torch.float64)
    kernel = torch.exp(-offsets ** 2 / (2 * sigma ** 2))
    kernel = (kernel / kernel.sum()).to(images.dtype)
    channels = images.shape[1]
    x = F.pad(images, (radius, radius, 0, 0), mode="reflect")
    x = F.conv2d(x, kernel.view(1, 1, 1, -1).repeat(channels, 1, 1, 1), groups=channels)
    x = F.pad(x, (0, 0, radius, radius), mode="reflect")
    return F.conv2d(x, kernel.view(1, 1, -1, 1).repeat(channels, 1, 1, 1), groups=channels)


def _jpeg(images_uint8, quality):
    out = np.empty_like(images_uint8)
    for i, image in enumerate(images_uint8):
        buffer = io.BytesIO()
        Image.fromarray(image).save(buffer, format="JPEG", quality=int(quality))
        buffer.seek(0)
        out[i] = np.asarray(Image.open(buffer).convert("RGB"))
    return out


def corrupt(images_uint8, kind, severity, *, seed=0):
    """Corrupted copy of ``images_uint8`` ([N, 32, 32, 3] uint8) as float32 in [0, 1], [N, 3, 32, 32]."""
    if kind not in PARAMETERS or severity not in SEVERITIES:
        raise ValueError("Unknown corruption or severity")
    images_uint8 = np.asarray(images_uint8)
    if images_uint8.dtype != np.uint8 or images_uint8.ndim != 4 or images_uint8.shape[-1] != 3:
        raise ValueError("Expected uint8 [N, H, W, 3] images")
    value = PARAMETERS[kind][severity - 1]
    if kind == "jpeg":
        return torch.from_numpy(_jpeg(images_uint8, value)).permute(0, 3, 1, 2).float() / 255
    x = torch.from_numpy(images_uint8).permute(0, 3, 1, 2).float() / 255
    if kind == "gaussian_noise":
        generator = torch.Generator().manual_seed(int(seed) * 10 + severity)
        x = x + value * torch.randn(x.shape, generator=generator)
    elif kind == "gaussian_blur":
        x = _blur(x, value)
    elif kind == "contrast":
        mean = x.mean(dim=(1, 2, 3), keepdim=True)
        x = (x - mean) * value + mean
    else:
        x = x + value
    return x.clamp(0, 1)


def normalize(x, mean, std):
    return (x - torch.tensor(mean, dtype=x.dtype).view(1, 3, 1, 1)) / torch.tensor(std, dtype=x.dtype).view(1, 3, 1, 1)
