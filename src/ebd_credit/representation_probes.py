"""Frozen ResNet GAP-feature probes; train-only preprocessing and stopping-only ridge selection."""

import math

import torch
from torch.nn import functional as F


@torch.no_grad()
def pooled_features(model, inputs, *, batch_size=256):
    model.eval()
    device = next(model.parameters()).device
    features = [model.forward_with_sites(inputs[start:start + batch_size].to(device))[2].cpu().double()
                for start in range(0, len(inputs), batch_size)]
    return torch.cat(features)


def linear_cka(first, second):
    """Biased linear CKA on matched examples; undefined for constant representations."""
    if first.ndim != 2 or second.ndim != 2 or len(first) != len(second) or len(first) < 2:
        raise ValueError("CKA requires matched nonempty feature matrices with at least two examples")
    x, y = first.double() - first.double().mean(0), second.double() - second.double().mean(0)
    denominator = (x.T @ x).norm() * (y.T @ y).norm()
    return None if denominator <= 1e-30 else float((x.T @ y).square().sum() / denominator)


def ridge_probe(train, labels, validation, validation_labels, *, stopping_count, classes,
                strengths=(1e-6, 1e-4, 1e-2, 1.)):
    """An intercept and one train-only RMS scale; penalty is relative to mean squared loss.

    Fit every ridge on the target training subset. Select lambda on stopping
    accuracy, tie to the smaller lambda. Scoring labels never enter selection.
    """
    if (train.ndim != 2 or validation.ndim != 2 or train.shape[1] != validation.shape[1]
            or len(labels) != len(train) or len(validation_labels) != len(validation)
            or not 0 < stopping_count < len(validation)):
        raise ValueError("Invalid frozen-feature probe dimensions/split")
    if not strengths or any(not math.isfinite(s) or s <= 0 for s in strengths):
        raise ValueError("Positive finite ridge strengths required")
    mean = train.double().mean(0)
    scale = (train.double() - mean).square().mean().sqrt().clamp_min(1e-12)
    x, v = (train.double() - mean) / scale, (validation.double() - mean) / scale
    targets = F.one_hot(labels, classes).double()
    target_mean = targets.mean(0)
    gram = x.T @ x / len(x)
    cross = x.T @ (targets - target_mean) / len(x)
    eye = torch.eye(x.shape[1], dtype=torch.float64)
    candidates = []
    for strength in sorted(set(strengths)):
        weights = torch.linalg.solve(gram + strength * eye, cross)
        predictions = v @ weights + target_mean
        stop = float((predictions[:stopping_count].argmax(1) == validation_labels[:stopping_count]).double().mean())
        candidates.append((stop, strength, predictions))
    stopping, strength, predictions = min(candidates, key=lambda row: (-row[0], row[1]))
    scoring = float((predictions[stopping_count:].argmax(1) == validation_labels[stopping_count:]).double().mean())
    return dict(strength=strength, stopping_accuracy=stopping, scoring_accuracy=scoring,
                selection_curve=[dict(strength=s, stopping_accuracy=a) for a, s, _ in candidates],
                preprocessing="Training-feature centering and scalar RMS; fitted intercept; mean-loss ridge")
