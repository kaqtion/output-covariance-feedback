"""Load only selected unmodified gradient classes from the pinned MIT archive."""

import ast
import copy
import hashlib
import json
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

ARCHIVE = Path(__file__).resolve().parents[2]/"references"/"ebd_feedforward"
PIN = "2545efea61b635f0dc873d77213beb302afd6057"
GRADIENT_SHA256 = "9b6008eafe4f4198affc7c0a979c0fcf7bef81ede256d00e20a8c7129b003526"


def verify_reference():
    manifest = json.loads((ARCHIVE/"manifest.json").read_text(encoding="utf-8"))
    if manifest["commit"] != PIN:
        raise ValueError("EBD archive commit mismatch")
    for item in manifest["files"]:
        path = ARCHIVE/item["path"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]:
            raise ValueError(f"EBD archive hash mismatch: {path.name}")
    if hashlib.sha256((ARCHIVE/"gradients.py").read_bytes()).hexdigest() != GRADIENT_SHA256:
        raise ValueError("Pinned gradient source mismatch")
    return manifest


def gradient_classes():
    verify_reference()
    path = ARCHIVE/"gradients.py"
    wanted = {"nmseargsstructCNN_LC", "nmseargsstruct", "LossFullyConnected", "LossConvolutive"}
    nodes = [n for n in ast.parse(path.read_text()).body if isinstance(n, ast.ClassDef) and n.name in wanted]
    if {n.name for n in nodes} != wanted:
        raise ValueError("Reference class set mismatch")
    namespace = {"torch": torch, "nn": nn, "F": F, "math": math, "copy": copy}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)
    return {name: namespace[name] for name in wanted}


def cnn_class(*, batch_size=2):
    """Load the unedited CNN class without its data downloads/training script.

    Globals below are the archived script defaults. This oracle is restricted
    to its original ten-class architecture and CUDA float64 loss helpers.
    """
    classes = gradient_classes()
    path = ARCHIVE / "cnn_cifar.py"
    nodes = [n for n in ast.parse(path.read_text(encoding="utf-8")).body
             if isinstance(n, ast.ClassDef) and n.name == "CIFAR10ModelCNN"]
    if len(nodes) != 1:
        raise ValueError("Reference CNN class mismatch")
    namespace = dict(torch=torch, nn=nn, F=F, math=math, copy=copy,
                     init_dist="gaussian", scale_factor=6, Reh_lambda=.99999,
                     Reh_lambda2=.99999, Reh_ini=1e-8, Reh_gain=.01,
                     Reh_gain_lin=.01, batch_size=batch_size, **classes)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)
    return namespace["CIFAR10ModelCNN"]
