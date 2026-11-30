"""Local-loss training (Mono-Forward style, Gong et al. 2025): each hidden block learns from its own classifier.

Hidden block k owns a linear classifier G_k on a fixed summary of its activity: the activity average-pooled to
2x2 for convolution blocks (channels x 4 features), the activity itself for fc3. The block's weight gradient is the
gradient of its own mean squared error ||G_k phi_k(h_k) - y||^2 with respect to its weight, holding the block's
input fixed, so no error crosses a block boundary and nothing downstream (later blocks, the readout) is used.
The classifiers learn from the same loss. Autograd is used only inside one block and its classifier.

The classifiers start at zero and are warmed on the anchor's frozen features exactly as the readout is (same
epochs, rate, decay, batch size), so the rule does not begin with uninformative local errors.
"""

import torch
from torch.nn import functional as F

HIDDEN_BLOCKS = 4


def summary(activity, block):
    """The classifier's input for ``block``: 2x2 average pooling for convolution blocks, identity for fc3."""
    return F.adaptive_avg_pool2d(activity, 2).flatten(1) if block < 3 else activity


def block_forward(model, block, incoming, weight):
    """Block ``block``'s activity from its cached input, with ``weight`` substituted (the bias stays frozen)."""
    layer = model.layers[block]
    if block < 3:
        u = F.conv2d(incoming, weight, layer.bias, stride=layer.stride, padding=layer.padding)
    else:
        u = F.linear(incoming, weight, layer.bias)
    slope = model.config.cnn.negative_slope
    return u.relu() if slope == 0 else F.leaky_relu(u, slope)


class LocalClassifiers:
    def __init__(self, weights):
        if len(weights) != HIDDEN_BLOCKS:
            raise ValueError("One classifier per hidden block required")
        self.weights = [w.detach().clone().requires_grad_(True) for w in weights]

    def parameters(self):
        return list(self.weights)

    @classmethod
    @torch.no_grad()
    def fit(cls, model, inputs, labels, *, epochs, learning_rate, weight_decay, batch_size, seed, betas=(.9, .999), eps=1e-8):
        """Zero-initialized classifiers warmed on the frozen model's block summaries (mirrors ``warm_head``)."""
        device, dtype, classes = model.conv1.weight.device, model.config.parameter_dtype, model.config.cnn.num_classes
        mode = model.training
        model.eval()
        blocks = [[] for _ in range(HIDDEN_BLOCKS)]
        for s in range(0, len(inputs), 250):
            _, caches = model.forward_with_cache(inputs[s:s + 250].to(device, dtype))
            for k in range(HIDDEN_BLOCKS):
                blocks[k].append(summary(caches[k].activity, k))
        model.train(mode)
        features = [torch.cat(b) for b in blocks]
        targets = F.one_hot(labels.to(device), classes).to(dtype)
        weights, record = [], dict(epochs=epochs, learning_rate=learning_rate, weight_decay=weight_decay, batch_size=batch_size,
                                   features=[f.shape[1] for f in features], initial_mse=[], final_mse=[])
        for k, feature in enumerate(features):
            weight = torch.zeros(classes, feature.shape[1], device=device, dtype=dtype, requires_grad=True)
            optimizer = torch.optim.Adam([weight], lr=learning_rate, betas=betas, eps=eps, weight_decay=weight_decay, foreach=False)
            generator = torch.Generator().manual_seed(seed + k)
            record["initial_mse"].append(F.mse_loss(feature @ weight.T, targets).item())
            for _ in range(epochs):
                order = torch.randperm(len(feature), generator=generator)
                for start in range(0, len(feature) - batch_size + 1, batch_size):
                    idx = order[start:start + batch_size].to(device)
                    optimizer.zero_grad(set_to_none=True)
                    with torch.enable_grad():
                        loss = F.mse_loss(feature[idx] @ weight.T, targets[idx])
                        loss.backward()
                    optimizer.step()
            record["final_mse"].append(F.mse_loss(feature @ weight.T, targets).item())
            weights.append(weight.detach())
        return cls(weights), record

    def gradients(self, model, caches, targets, trainable):
        """Hidden-block weight gradients from each block's own loss; also sets every classifier's ``.grad``.

        ``trainable[k]`` False skips block k's weight gradient (its classifier still learns, harmlessly unused).
        Returns the gradients (``None`` for skipped blocks) and the per-block local losses.
        """
        gradients, losses = [], []
        for k in range(HIDDEN_BLOCKS):
            layer, classifier = model.layers[k], self.weights[k]
            with torch.enable_grad():
                weight = layer.weight.detach().requires_grad_(True)
                activity = block_forward(model, k, caches[k].incoming.detach(), weight)
                loss = F.mse_loss(summary(activity, k) @ classifier.T, targets.to(classifier.dtype))
                weight_grad, classifier_grad = torch.autograd.grad(loss, (weight, classifier))
            classifier.grad = classifier_grad
            gradients.append(weight_grad.detach() if trainable[k] else None)
            losses.append(loss.item())
        return tuple(gradients), losses
