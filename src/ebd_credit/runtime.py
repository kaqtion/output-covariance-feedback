"""Explicit device and numerical backend choices, independent of legacy code."""

import torch


def configure_device(value="cpu", *, convolution_backend="native"):
    device = torch.device(value)
    if device.type not in {"cpu", "cuda"}:
        raise ValueError("Only CPU and CUDA are supported")
    if convolution_backend not in {"native", "cudnn"}:
        raise ValueError("Convolution backend must be native or cudnn")
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        index = device.index if device.index is not None else 0
        if index < 0 or index >= torch.cuda.device_count():
            raise ValueError("Invalid CUDA device index")
        device = torch.device("cuda", index)
        torch.cuda.set_device(device)
    if hasattr(torch.backends, "fp32_precision"):
        torch.backends.fp32_precision = "ieee"
        torch.backends.cuda.matmul.fp32_precision = "ieee"
        torch.backends.cudnn.conv.fp32_precision = "ieee"
    else:
        torch.set_float32_matmul_precision("highest")
        torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.enabled = convolution_backend == "cudnn"
    torch.backends.cudnn.benchmark = False
    return device


def synchronize(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)
