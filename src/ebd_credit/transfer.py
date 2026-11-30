"""Transfer-state construction: exact backbone copy, paired new readout and frozen-backbone head warmup."""

import math

import torch
from torch.nn import functional as F

from .cnn import EBDCNN
from .state import capture_rng, restore_rng, tree_hash

HIDDEN_LAYERS = ("conv1", "conv2", "conv3", "fc3")
BACKBONE_KEYS = tuple(f"{layer}.{part}" for layer in HIDDEN_LAYERS for part in ("weight", "bias"))


@torch.no_grad()
def project_displacement(model, anchors, radius, layers=HIDDEN_LAYERS):
    """Project listed blocks onto ||W - W_anchor|| <= radius * ||W_anchor||; optimizer state is untouched.

    Uses only each block's own weights and stored anchor. Returns the names of blocks that were projected.
    """
    if not math.isfinite(radius) or radius <= 0:
        raise ValueError("Displacement radius must be finite and positive")
    projected = []
    for name in layers:
        weight, anchor = getattr(model, name).weight, anchors[name]
        delta = weight - anchor
        limit, norm = radius * anchor.norm(), delta.norm()
        if norm > limit:
            weight.copy_(anchor + delta * (limit / norm))
            projected.append(name)
    return projected


@torch.no_grad()
def project_norm(model, anchors, ratios):
    """Rescale listed blocks so ||W|| <= ratio * ||W_anchor||; the direction and optimizer state are untouched.

    Uses only each block's own weights and stored anchor. With biases frozen at zero the network is positively
    homogeneous in each block's weights, so rescaling a block scales the outputs without changing the predicted class.
    Returns the names of blocks that were rescaled.
    """
    if any(not math.isfinite(ratio) or ratio <= 0 for ratio in ratios.values()):
        raise ValueError("Norm-cap ratios must be finite and positive")
    projected = []
    for name, ratio in ratios.items():
        weight = getattr(model, name).weight
        limit, norm = ratio * anchors[name].norm(), weight.norm()
        if norm > limit:
            weight.mul_(limit / norm)
            projected.append(name)
    return projected


def backbone_from_snapshot(state, *, negative_slope=0.):
    """Hidden-block parameters from a source snapshot; the source readout is discarded.

    The parameters do not record the activation, so the caller states the slope its target model uses, and a
    snapshot trained with another slope is refused.
    """
    if state.get("schema") not in (1, 2) or state.get("assessment_evaluated") or state.get("official_test_evaluated"):
        raise ValueError("Expected a source snapshot without protected evaluation")
    if "config" in state and state["config"]["cnn"].get("negative_slope", 0.) != negative_slope:
        raise ValueError("Snapshot activation slope differs from the target model's")
    model = state["model"]
    if not set(BACKBONE_KEYS) <= set(model):
        raise ValueError("Snapshot lacks the four hidden blocks")
    return {key: model[key].detach().cpu().clone() for key in BACKBONE_KEYS}


def build_target(config, backbone, *, head_seed, device):
    """Target CNN with an exact backbone copy and a readout drawn from ``head_seed`` alone.

    The caller's RNG state is restored, so paired branches receive identical heads.
    """
    if set(backbone) != set(BACKBONE_KEYS):
        raise ValueError("Backbone must contain exactly the four hidden blocks")
    rng = capture_rng()
    try:
        torch.manual_seed(head_seed)
        model = EBDCNN(config, device=device)
    finally:
        restore_rng(rng)
    parameters = dict(model.named_parameters())
    with torch.no_grad():
        for key, value in backbone.items():
            if parameters[key].shape != value.shape:
                raise ValueError(f"Backbone shape mismatch for {key}")
            parameters[key].copy_(value.to(device=parameters[key].device, dtype=parameters[key].dtype))
    return model


def backbone_hash(model):
    return tree_hash({key: value for key, value in model.state_dict().items() if key in BACKBONE_KEYS})


def warm_head(model, inputs, labels, *, epochs, learning_rate, weight_decay, batch_size, seed, betas=(.9, .999), eps=1e-8):
    """Fit only the readout on cached frozen-backbone features: mean MSE, Adam, complete batches."""
    device, dtype, classes = model.conv1.weight.device, model.config.parameter_dtype, model.config.cnn.num_classes
    frozen = backbone_hash(model)
    mode = model.training
    with torch.no_grad():
        model.eval()
        features = torch.cat([model.forward_with_cache(inputs[s:s + 250].to(device, dtype))[1][4].incoming
                              for s in range(0, len(inputs), 250)])
        model.train(mode)
    targets = F.one_hot(labels.to(device), classes).to(features.dtype)
    weight = model.fc4.weight.detach().clone().requires_grad_()
    optimizer = torch.optim.Adam([weight], lr=learning_rate, betas=betas, eps=eps, weight_decay=weight_decay, foreach=False)
    generator = torch.Generator().manual_seed(seed)
    steps, last = 0, None
    for _ in range(epochs):
        order = torch.randperm(len(inputs), generator=generator)
        for start in range(0, len(inputs) - batch_size + 1, batch_size):
            idx = order[start:start + batch_size].to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = F.mse_loss(features[idx] @ weight.T, targets[idx])  # readout bias is frozen at zero
            loss.backward()
            optimizer.step()
            steps += 1
        last = loss.item()
    with torch.no_grad():
        model.fc4.weight.copy_(weight.detach())
    if backbone_hash(model) != frozen:
        raise AssertionError("Head warmup changed backbone parameters")
    return dict(epochs=epochs, steps=steps, learning_rate=learning_rate, weight_decay=weight_decay, batch_size=batch_size,
                final_batch_mse=last)
