"""Direct broadcast feedback for local hidden-layer adaptation.

A broadcast matrix F_k, in native EBD history coordinates ([outputs, *activity]),
carries the output error e to hidden block k exactly where native EBD uses its
error/activity correlation. Weight gradients keep EBD's local form: activation
derivative (the ReLU mask, or 1 and the slope for leaky ReLU), broadcast signal
and incoming activity. Nothing here uses downstream weights,
derivatives, weight transport or injected noise.

Output-covariance feedback (OCF) tracks the centered Cov(y_hat, h_k). For
Gaussian activity Stein's lemma gives Cov(f(h), h) = E[df/dh] Sigma_h, so the
broadcast signal Sigma_h E[J]^T e is a positive semidefinite preconditioning of
the backpropagated signal J^T e when J is roughly constant. Native EBD's centered
correlation equals Cov(y_hat, h) - Cov(y, h); OCF omits the label term. These are
approximation arguments, not guarantees for ReLU networks.
"""

import math

import numpy as np
import torch

from .objectives import convolution_weight_pullback
from .state import capture_rng, restore_rng, tree_hash

HIDDEN_BLOCKS = 4


def _hidden_shapes(model):
    return model.history_shapes[:HIDDEN_BLOCKS]


@torch.no_grad()
def broadcast_gradients(model, caches, error, feedbacks):
    """Local weight gradients for the hidden blocks, one broadcast matrix each.

    With EBD correlations as ``feedbacks`` this equals the native decorrelation
    term. The error is contracted with each matrix before masking, which avoids
    a [batch, activity, outputs] intermediate.
    """
    if len(feedbacks) != HIDDEN_BLOCKS:
        raise ValueError("One broadcast matrix per hidden block required")
    dtype, gradients = error.dtype, []
    for i, (shape, feedback) in enumerate(zip(_hidden_shapes(model), feedbacks)):
        if tuple(feedback.shape) != shape or feedback.dtype != dtype or feedback.device != error.device:
            raise ValueError("Broadcast matrix shape/precision/device differs from the layer history and error")
        cache, layer = caches[i], model.layers[i]
        # The broadcast signal is formed in the error's precision (float64); the weight pullback runs in the layer's
        # precision. Float64 models are bit-identical to before; float32 models keep their heavy convolution in float32.
        compute = layer.weight.dtype if layer.weight.dtype == torch.float32 else dtype
        active = model.activation_derivative(cache.preactivation)
        incoming = cache.incoming.to(compute)
        if i < 3:
            signal = (active * torch.einsum("qpmn,bq->bpmn", feedback, error)).to(compute)
            gradient = convolution_weight_pullback(incoming, signal.permute(1, 0, 2, 3), kernel=layer.weight.shape[-1],
                                                   stride=layer.stride[0], padding=layer.padding[0])
        else:
            gradient = (active * (error @ feedback)).to(compute).T @ incoming / error.shape[0]
        gradients.append(gradient.to(layer.weight.dtype))
    return tuple(gradients)


@torch.no_grad()
def readout_gradient(caches, error):
    """Gradient of mean squared error per output with respect to the linear readout weight."""
    return 2 * error.T @ caches[HIDDEN_BLOCKS].incoming.to(error.dtype) / error.numel()


def random_feedback(model, *, seed):
    """Fixed Gaussian broadcast matrices (direct feedback alignment), rows of unit expected norm."""
    device = model.conv1.weight.device
    generator = torch.Generator(device=device).manual_seed(seed)
    return tuple(torch.randn(shape, generator=generator, device=device, dtype=torch.float64) / math.sqrt(math.prod(shape[1:]))
                 for shape in _hidden_shapes(model))


class OutputCovarianceFeedback:
    """Tracked E[y_hat h^T], E[y_hat] and E[h] per hidden block; feedback is their centered covariance.

    The EMA of first and second moments is the tracked estimate; decay 1 keeps
    the calibrated statistics fixed.
    """

    def __init__(self, second_moments, output_mean, activity_means, *, decay, shapes, commits=0):
        if not 0 <= decay <= 1:
            raise ValueError("OCF decay must lie in [0, 1]; 1 freezes the calibrated statistics")
        if not len(second_moments) == len(activity_means) == len(shapes) == HIDDEN_BLOCKS:
            raise ValueError("Statistics for four hidden blocks required")
        for moment, mean, shape in zip(second_moments, activity_means, shapes):
            width = math.prod(shape[1:])
            if tuple(moment.shape) != (shape[0], width) or tuple(mean.shape) != (width,) or tuple(output_mean.shape) != (shape[0],):
                raise ValueError("OCF statistic shape mismatch")
        if any(t.dtype != torch.float64 or not torch.isfinite(t).all() for t in (*second_moments, output_mean, *activity_means)):
            raise ValueError("OCF statistics must be finite float64 tensors")
        self.second_moments = [t.detach().clone() for t in second_moments]
        self.output_mean = output_mean.detach().clone()
        self.activity_means = [t.detach().clone() for t in activity_means]
        self.decay, self.shapes, self.commits = float(decay), tuple(tuple(s) for s in shapes), int(commits)

    @classmethod
    @torch.no_grad()
    def calibrate(cls, model, data, indices, *, decay, batch_size=16):
        """Empirical statistics over training examples at an unchanged anchor; returns (feedback, provenance)."""
        ids = np.asarray(indices)
        data.check_indices(ids, "train")
        if len(np.unique(ids)) != len(ids):
            raise ValueError("Calibration sample IDs must be unique")
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("Calibration batch size must be a positive integer")
        device, shapes, classes = model.conv1.weight.device, _hidden_shapes(model), model.config.cnn.num_classes
        rng, mode, anchor = capture_rng(), model.training, tree_hash(model.state_dict())
        moments = [torch.zeros(classes, math.prod(s[1:]), device=device, dtype=torch.float64) for s in shapes]
        means = [torch.zeros(math.prod(s[1:]), device=device, dtype=torch.float64) for s in shapes]
        output = torch.zeros(classes, device=device, dtype=torch.float64)
        try:
            model.eval()
            for offset in range(0, len(ids), batch_size):
                x, _ = data.batch(ids[offset:offset + batch_size], partition="train", device=device, dtype=model.config.parameter_dtype)
                logits, caches = model.forward_with_cache(x)
                logits = logits.double()
                for i in range(HIDDEN_BLOCKS):
                    activity = caches[i].activity.double().flatten(1)
                    moments[i] += logits.T @ activity
                    means[i] += activity.sum(0)
                output += logits.sum(0)
        finally:
            model.train(mode)
            restore_rng(rng)
        if tree_hash(model.state_dict()) != anchor:
            raise AssertionError("OCF calibration changed the model anchor")
        n = len(ids)
        feedback = cls([m / n for m in moments], output / n, [m / n for m in means], decay=decay, shapes=shapes)
        record = dict(kind="centered_output_activity_covariance", partition="train", examples=n, batch_size=batch_size,
                      sample_ids_sha256=tree_hash(ids.tolist()), anchor_parameter_sha256=anchor, decay=decay,
                      data_identity=data.identity, augment=False, development_used=False, assessment_used=False,
                      official_test_used=False)
        return feedback, record

    @torch.no_grad()
    def update(self, logits, caches):
        """Advance the moment EMA with one batch (no-op when decay is 1)."""
        if self.decay < 1:
            decay, logits = self.decay, logits.double()
            for i in range(HIDDEN_BLOCKS):
                activity = caches[i].activity.double().flatten(1)
                self.second_moments[i].mul_(decay).add_(logits.T @ activity / len(logits), alpha=1 - decay)
                self.activity_means[i].mul_(decay).add_(activity.mean(0), alpha=1 - decay)
            self.output_mean.mul_(decay).add_(logits.mean(0), alpha=1 - decay)
        self.commits += 1

    def feedbacks(self):
        return tuple((moment - torch.outer(self.output_mean, mean)).reshape(shape)
                     for moment, mean, shape in zip(self.second_moments, self.activity_means, self.shapes))


def jacobian_feedback(model, data, indices, *, precondition, batch_size=64):
    """Mean downstream Jacobian over training examples, optionally preconditioned by the activity covariance.

    F_k = E[d y_hat / d h_k] in native history coordinates, computed by automatic differentiation through the
    downstream blocks. With ``precondition`` the result is E[J_k] Sigma_k (centered), OCF's population target
    under Stein's lemma, formed without materializing Sigma_k. Both are oracle comparators that use downstream
    derivatives; neither is a local rule.
    """
    ids = np.asarray(indices)
    data.check_indices(ids, "train")
    if len(np.unique(ids)) != len(ids):
        raise ValueError("Jacobian sample IDs must be unique")
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("Jacobian batch size must be a positive integer")
    device, shapes, classes = model.conv1.weight.device, _hidden_shapes(model), model.config.cnn.num_classes
    widths = [math.prod(s[1:]) for s in shapes]
    rng, mode, anchor = capture_rng(), model.training, tree_hash(model.state_dict())
    jacobians = [torch.zeros(classes, w, device=device, dtype=torch.float64) for w in widths]
    means = [torch.zeros(w, device=device, dtype=torch.float64) for w in widths]
    batches = [ids[s:s + batch_size] for s in range(0, len(ids), batch_size)]
    try:
        model.eval()
        for subset in batches:
            x, _ = data.batch(subset, partition="train", device=device, dtype=model.config.parameter_dtype)
            with torch.enable_grad():
                logits, caches = model.forward_with_cache(x)
                activities = [cache.activity for cache in caches[:HIDDEN_BLOCKS]]
                if not all(a.requires_grad for a in activities):
                    raise ValueError("Jacobian feedback requires differentiable hidden activities")
                for q in range(classes):
                    grads = torch.autograd.grad(logits[:, q].sum(), activities, retain_graph=q < classes - 1)
                    for k in range(HIDDEN_BLOCKS):
                        jacobians[k][q] += grads[k].detach().double().flatten(1).sum(0)
            for k in range(HIDDEN_BLOCKS):
                means[k] += activities[k].detach().double().flatten(1).sum(0)
        n = len(ids)
        jacobians, means = [j / n for j in jacobians], [m / n for m in means]
        if precondition:
            products = [torch.zeros_like(j) for j in jacobians]
            with torch.no_grad():
                for subset in batches:
                    x, _ = data.batch(subset, partition="train", device=device, dtype=model.config.parameter_dtype)
                    _, caches = model.forward_with_cache(x)
                    for k in range(HIDDEN_BLOCKS):
                        centered = caches[k].activity.double().flatten(1) - means[k]
                        products[k] += (centered @ jacobians[k].T).T @ centered
            jacobians = [p / n for p in products]
    finally:
        model.train(mode)
        restore_rng(rng)
    if tree_hash(model.state_dict()) != anchor:
        raise AssertionError("Jacobian calibration changed the model anchor")
    record = dict(kind="mean_jacobian_times_activity_covariance" if precondition else "mean_jacobian", partition="train",
                  examples=len(ids), batch_size=batch_size, sample_ids_sha256=tree_hash(ids.tolist()),
                  anchor_parameter_sha256=anchor, uses_downstream_derivatives=True, development_used=False,
                  assessment_used=False, official_test_used=False)
    return tuple(j.reshape(shape) for j, shape in zip(jacobians, shapes)), record


class LearnedDirectFeedback:
    """Direct Kolen-Pollack-style learned broadcast matrices; a port, not the published implementation.

    After each step F_k <- decay * F_k - (1 - decay) * e^T h_k / B, so F_k tracks the negative uncentered
    error/activity moment from the supplied starting matrices (for example the DFA matrices).
    """

    def __init__(self, initial, *, decay):
        if not 0 <= decay < 1:
            raise ValueError("Learned-feedback decay must lie in [0, 1)")
        if len(initial) != HIDDEN_BLOCKS or any(t.dtype != torch.float64 or not torch.isfinite(t).all() for t in initial):
            raise ValueError("Four finite float64 starting matrices required")
        self.matrices, self.decay, self.commits = [t.detach().clone() for t in initial], float(decay), 0

    @torch.no_grad()
    def update(self, error, caches):
        for k, matrix in enumerate(self.matrices):
            moment = error.double().T @ caches[k].activity.double().flatten(1) / len(error)
            matrix.mul_(self.decay).add_(moment.reshape(matrix.shape), alpha=-(1 - self.decay))
        self.commits += 1

    def feedbacks(self):
        return tuple(self.matrices)
