"""Bounded native-CNN oracle check; never loads data or runs source top-level code."""

import contextlib
import io

import torch
from torch.nn import functional as F

from .cnn import EBDCNN, LAYER_NAMES
from .config import EBDConfig
from .histories import initialize_histories
from .local_update import commit_local_update, make_optimizer, propose_local_update
from .reference import cnn_class, verify_reference


def validate_native_cnn(*, device, seed=211, batch_size=2):
    device = torch.device(device)
    if device.type != "cuda":
        raise ValueError("The original loss classes require CUDA")
    config = EBDConfig()
    reference_type = cnn_class(batch_size=batch_size)
    torch.manual_seed(seed)
    with contextlib.redirect_stdout(io.StringIO()):
        native = reference_type().to(device).double()
    torch.manual_seed(seed)
    adapted = EBDCNN(config, device=device)
    differences = []

    def check(label, actual, expected, *, exact=False):
        torch.testing.assert_close(actual, expected, rtol=0 if exact else 2e-10,
                                   atol=0 if exact else 2e-12, msg=lambda msg: f"{label}: {msg}")
        delta = (actual - expected).double()
        denominator = expected.double().norm().item()
        differences.append(dict(name=label, max_abs=delta.abs().max().item(),
                                relative_norm=None if denominator == 0 else delta.norm().item() / denominator))

    for name, p in adapted.named_parameters():
        check(f"initial/{name}", p, dict(native.named_parameters())[name], exact=True)
    torch.manual_seed(seed + 1)
    helpers = native.return_nalloss("ebd")
    torch.manual_seed(seed + 1)
    histories = initialize_histories(adapted)
    for i, (helper, history) in enumerate(zip(helpers, histories.layers)):
        check(f"initial/history{i}", history.correlation, helper.ReHk if i < 3 else helper.Rehk, exact=True)
        if i >= 3:
            check(f"initial/covariance{i}", history.covariance, helper.Rhk, exact=True)
    native_optimizer = torch.optim.Adam(native.parameters(), lr=1e-4, betas=(.9, .999),
                                        weight_decay=1e-5, eps=1e-8, foreach=False)
    adapted_optimizer = make_optimizer(adapted)
    generator = torch.Generator(device=device).manual_seed(seed + 2)
    # The second update crosses the first native epoch-schedule boundary.
    for step, epoch in enumerate((0, 2)):
        inputs = torch.randn(batch_size, 3, 32, 32, dtype=torch.float64, device=device, generator=generator)
        labels = torch.arange(batch_size, device=device) % 10
        targets = F.one_hot(labels, 10).to(torch.float64)
        if epoch == 2:
            native_optimizer.param_groups[0]["lr"] *= .97
            for helper in helpers:
                helper.la_R += .02 * (1 - helper.la_R)
            for helper in helpers[3:]:
                helper.la_R2 += .02 * (1 - helper.la_R2)
        native_optimizer.zero_grad(set_to_none=True)
        with torch.no_grad():
            output, pre, hidden = native(inputs)
            other, caches = adapted.forward_with_cache(inputs)
            check(f"step{step}/output", other, output)
            for i, cache in enumerate(caches):
                check(f"step{step}/{LAYER_NAMES[i]}/preactivation", cache.preactivation, pre[i])
            error = output - targets
            output_values = helpers[4](output, pre[4], error, hidden[4], 2.)
            dense_values = helpers[3](hidden[4], pre[3], error, hidden[3], 1.)
            values = [helpers[0](native.conv1.weight, hidden[0], pre[0], error, inputs, None),
                      helpers[1](native.conv2.weight, hidden[1], pre[1], error, F.avg_pool2d(hidden[0], 2), None),
                      helpers[2](native.conv3.weight, hidden[2], pre[2], error, F.avg_pool2d(hidden[1], 2), None),
                      dense_values, output_values]
            native_terms = [(v[2].permute(1, 0, 2, 3), v[4], v[6].permute(1, 0, 2, 3)) for v in values[:3]]
            native_terms += [(v[4], v[6], v[8]) for v in values[3:]]
            native_gradients = [.1 * a + 1e-6 * b + 1e-10 * c for a, b, c in native_terms[:3]]
            a, b, c = native_terms[3]
            native_gradients += [.1 * a + 1e-6 * b + 1e-8 * c]
            a, b, _ = native_terms[4]
            native_gradients += [10 * a + 1e-6 * b]
        proposal = propose_local_update(adapted, histories, inputs, targets, epoch=epoch)
        for i, (terms, expected, gradient) in enumerate(zip(proposal.components, native_terms, native_gradients)):
            for label, actual, reference in zip(("decorrelation_or_task", "covariance", "sparsity"),
                                                (terms.decorrelation_or_task, terms.covariance, terms.sparsity), expected):
                check(f"step{step}/{LAYER_NAMES[i]}/{label}", actual, reference)
            check(f"step{step}/{LAYER_NAMES[i]}/gradient", proposal.gradients[i], gradient)
            getattr(native, LAYER_NAMES[i]).weight.grad = gradient
        anchors = [layer.weight.detach().clone() for layer in adapted.layers]
        native_optimizer.step()
        histories = commit_local_update(adapted, adapted_optimizer, histories, proposal)
        for i, layer in enumerate(adapted.layers):
            reference_layer = getattr(native, LAYER_NAMES[i])
            check(f"step{step}/{LAYER_NAMES[i]}/weight", layer.weight, reference_layer.weight)
            check(f"step{step}/{LAYER_NAMES[i]}/displacement", layer.weight - anchors[i], reference_layer.weight - anchors[i])
            check(f"step{step}/{LAYER_NAMES[i]}/bias", layer.bias, reference_layer.bias, exact=True)
            assert layer.bias.grad is None and reference_layer.bias.grad is None
            for key, value in adapted_optimizer.state[layer.weight].items():
                check(f"step{step}/{LAYER_NAMES[i]}/adam/{key}", value, native_optimizer.state[reference_layer.weight][key])
            history, helper = histories.layers[i], helpers[i]
            check(f"step{step}/{LAYER_NAMES[i]}/history", history.correlation, helper.ReHk if i < 3 else helper.Rehk)
            check(f"step{step}/{LAYER_NAMES[i]}/initial_history", history.initial_correlation, helper.ReHk0 if i < 3 else helper.Rehk0, exact=True)
            if i >= 3:
                check(f"step{step}/{LAYER_NAMES[i]}/covariance_history", history.covariance, helper.Rhk)
        assert adapted_optimizer.param_groups[0]["lr"] == native_optimizer.param_groups[0]["lr"]
    return dict(passed=True, reference_commit=verify_reference()["commit"], seed=seed,
                batch_size=batch_size, epochs=[0, 2], updates=2, history_commits=histories.commits,
                configuration=config.to_dict(), comparisons=differences,
                max_absolute_difference=max(v["max_abs"] for v in differences),
                max_relative_norm_difference=max(v["relative_norm"] or 0 for v in differences))
