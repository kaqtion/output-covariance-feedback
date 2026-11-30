import pytest
import torch
from torch.nn import functional as F

from ebd_credit.cnn import EBDCNN
from ebd_credit.config import CNNConfig, EBDConfig
from ebd_credit.feedback import OutputCovarianceFeedback, broadcast_gradients, random_feedback, readout_gradient
from ebd_credit.histories import initialize_histories
from ebd_credit.objectives import convolution_contributions, dense_contributions
from ebd_credit.state import tree_hash
from test_ebd_data import synthetic_data


def tiny(classes):
    return EBDCNN(EBDConfig(cnn=CNNConfig(num_classes=classes, channels=(4, 3, 3), hidden_width=8)))


def test_broadcast_gradients_match_native_decorrelation_terms_and_readout():
    torch.manual_seed(5)
    model = tiny(10)
    histories = initialize_histories(model)
    x = torch.randn(3, 3, 32, 32, dtype=torch.float64)
    y = F.one_hot(torch.tensor([1, 4, 7]), 10).double()
    logits, caches = model.forward_with_cache(x)
    error = (logits - y).detach()
    feedbacks = [h.correlation for h in histories.layers[:4]]
    gradients = broadcast_gradients(model, caches, error, feedbacks)
    for i, (layer, cache) in enumerate(zip(model.layers[:4], caches)):
        if i < 3:  # both convolution strides
            expected = convolution_contributions(layer.weight, cache.incoming, cache.preactivation, cache.activity, error, feedbacks[i],
                                                 stride=layer.stride[0], padding=layer.padding[0], ridge=1e-5).decorrelation_or_task
        else:
            expected = dense_contributions(cache.incoming, cache.preactivation, cache.activity, error, feedbacks[i],
                                           histories.layers[i].covariance, readout=False, ridge=1e-8, solve_offset=1e-8,
                                           task_factor=1.).decorrelation_or_task
        torch.testing.assert_close(gradients[i], expected, rtol=1e-12, atol=1e-15)
    expected = torch.autograd.grad(F.mse_loss(logits, y), model.fc4.weight)[0]
    torch.testing.assert_close(readout_gradient(caches, error), expected, rtol=1e-12, atol=1e-15)


def test_calibration_is_exact_centered_covariance_and_last_block_is_readout_times_covariance():
    data = synthetic_data()
    torch.manual_seed(9)
    model = tiny(2)
    ids = data.splits["train"][:5]  # unequal final batch exposes incorrect averaging
    before = tree_hash(model.state_dict())
    ocf, record = OutputCovarianceFeedback.calibrate(model, data, ids, decay=.9, batch_size=2)
    assert tree_hash(model.state_dict()) == before
    assert record["examples"] == 5 and not record["development_used"] and not record["assessment_used"]
    x, _ = data.batch(ids, partition="train", dtype=torch.float64)
    with torch.no_grad():
        logits, caches = model.forward_with_cache(x)
    for i, feedback in enumerate(ocf.feedbacks()):
        h = caches[i].activity.flatten(1)
        expected = ((logits - logits.mean(0)).T @ (h - h.mean(0)) / len(ids)).reshape(feedback.shape)
        torch.testing.assert_close(feedback, expected, rtol=1e-10, atol=1e-13)
    centered = caches[3].activity - caches[3].activity.mean(0)
    torch.testing.assert_close(ocf.feedbacks()[3], model.fc4.weight.detach() @ (centered.T @ centered / len(ids)), rtol=1e-10, atol=1e-13)
    with pytest.raises(ValueError, match="declared train"):
        OutputCovarianceFeedback.calibrate(model, data, data.splits["development"], decay=1.)
    with pytest.raises(ValueError, match="decay"):
        OutputCovarianceFeedback.calibrate(model, data, ids, decay=1.5)


def test_update_follows_moment_ema_and_decay_one_freezes():
    data = synthetic_data()
    torch.manual_seed(10)
    model = tiny(2)
    ids = data.splits["train"][:4]
    tracked, _ = OutputCovarianceFeedback.calibrate(model, data, ids, decay=.5)
    frozen, _ = OutputCovarianceFeedback.calibrate(model, data, ids, decay=1.)
    x, _ = data.batch(data.splits["train"][4:7], partition="train", dtype=torch.float64)
    with torch.no_grad():
        logits, caches = model.forward_with_cache(x)
    initial = [f.clone() for f in frozen.feedbacks()]
    moment, output, mean = tracked.second_moments[3].clone(), tracked.output_mean.clone(), tracked.activity_means[3].clone()
    tracked.update(logits, caches)
    frozen.update(logits, caches)
    h = caches[3].activity.flatten(1)
    torch.testing.assert_close(tracked.second_moments[3], .5 * moment + .5 * logits.T @ h / 3)
    torch.testing.assert_close(tracked.output_mean, .5 * output + .5 * logits.mean(0))
    torch.testing.assert_close(tracked.activity_means[3], .5 * mean + .5 * h.mean(0))
    assert all(torch.equal(a, b) for a, b in zip(initial, frozen.feedbacks()))
    assert tracked.commits == frozen.commits == 1


def test_last_block_signal_never_opposes_backpropagated_signal():
    data = synthetic_data()
    torch.manual_seed(11)
    model = tiny(2)
    ids = data.splits["train"][:8]
    ocf, _ = OutputCovarianceFeedback.calibrate(model, data, ids, decay=1.)
    x, labels = data.batch(ids, partition="train", dtype=torch.float64)
    with torch.no_grad():
        logits, _ = model.forward_with_cache(x)
        error = logits - F.one_hot(labels, 2).double()
        # Exact on the calibration batch: e^T W Sigma W^T e >= 0 for every example.
        assert ((error @ ocf.feedbacks()[3]) * (error @ model.fc4.weight)).sum(1).min() >= -1e-12


def test_random_feedback_is_seeded_and_broadcast_shapes_are_validated():
    model = tiny(10)
    a, b = random_feedback(model, seed=3), random_feedback(model, seed=3)
    assert all(torch.equal(u, v) for u, v in zip(a, b))
    assert not torch.equal(a[0], random_feedback(model, seed=4)[0])
    with torch.no_grad():
        logits, caches = model.forward_with_cache(torch.randn(2, 3, 32, 32, dtype=torch.float64))
    with pytest.raises(ValueError, match="One broadcast"):
        broadcast_gradients(model, caches, logits, a[:3])
    with pytest.raises(ValueError, match="shape"):
        broadcast_gradients(model, caches, logits, (a[1], a[0], a[2], a[3]))
