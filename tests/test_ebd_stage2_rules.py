import pytest
import torch
from torch.nn import functional as F

from ebd_credit.cnn import EBDCNN
from ebd_credit.config import CNNConfig, EBDConfig
from ebd_credit.feedback import LearnedDirectFeedback, broadcast_gradients, jacobian_feedback, random_feedback
from ebd_credit.state import tree_hash
from ebd_credit.transfer import HIDDEN_LAYERS, project_displacement
from test_ebd_data import synthetic_data


def tiny(classes=2):
    return EBDCNN(EBDConfig(cnn=CNNConfig(num_classes=classes, channels=(2, 2, 2), hidden_width=4)))


def test_single_example_jacobian_feedback_reproduces_backpropagated_hidden_gradients():
    data = synthetic_data()
    torch.manual_seed(21)
    model = tiny()
    index = data.splits["train"][:1]
    before = tree_hash(model.state_dict())
    feedback, record = jacobian_feedback(model, data, index, precondition=False)
    assert tree_hash(model.state_dict()) == before and record["uses_downstream_derivatives"]
    x, labels = data.batch(index, partition="train", dtype=torch.float64)
    logits, caches = model.forward_with_cache(x)
    error = logits - F.one_hot(labels, 2).double()
    expected = torch.autograd.grad(.5 * error.square().sum(), [layer.weight for layer in model.layers[:4]])
    for actual, reference in zip(broadcast_gradients(model, caches, error.detach(), feedback), expected):
        torch.testing.assert_close(actual, reference, rtol=1e-10, atol=1e-13)


def test_preconditioned_jacobian_equals_mean_jacobian_times_explicit_covariance():
    data = synthetic_data()
    torch.manual_seed(22)
    model = tiny()
    ids = data.splits["train"][:3]  # batch size 2 leaves an unequal final batch
    mean_jacobian, _ = jacobian_feedback(model, data, ids, precondition=False, batch_size=2)
    preconditioned, record = jacobian_feedback(model, data, ids, precondition=True, batch_size=2)
    assert record["kind"] == "mean_jacobian_times_activity_covariance"
    x, _ = data.batch(ids, partition="train", dtype=torch.float64)
    with torch.no_grad():
        _, caches = model.forward_with_cache(x)
    for k in range(4):
        centered = caches[k].activity.flatten(1) - caches[k].activity.flatten(1).mean(0)
        expected = mean_jacobian[k].flatten(1) @ (centered.T @ centered / len(ids))
        torch.testing.assert_close(preconditioned[k].flatten(1), expected, rtol=1e-10, atol=1e-13)
    with pytest.raises(ValueError, match="declared train"):
        jacobian_feedback(model, data, data.splits["development"], precondition=True)


def test_learned_direct_feedback_follows_its_update_and_rejects_invalid_decay():
    torch.manual_seed(23)
    model = tiny(10)
    initial = random_feedback(model, seed=5)
    learned = LearnedDirectFeedback(initial, decay=.9)
    with torch.no_grad():
        logits, caches = model.forward_with_cache(torch.randn(3, 3, 32, 32, dtype=torch.float64))
    error = logits - F.one_hot(torch.tensor([0, 3, 9]), 10).double()
    learned.update(error, caches)
    for k in range(4):
        expected = .9 * initial[k] - .1 * (error.T @ caches[k].activity.flatten(1) / 3).reshape(initial[k].shape)
        torch.testing.assert_close(learned.feedbacks()[k], expected)
    assert learned.commits == 1
    with pytest.raises(ValueError, match="decay"):
        LearnedDirectFeedback(initial, decay=1.)


def test_displacement_projection_keeps_inside_points_and_clips_outside_points():
    torch.manual_seed(24)
    model = tiny()
    anchors = {name: getattr(model, name).weight.detach().clone() for name in HIDDEN_LAYERS}
    with torch.no_grad():
        model.conv1.weight.add_(1e-6 * torch.randn_like(model.conv1.weight))
        model.fc3.weight.add_(10 * anchors["fc3"])
    inside = model.conv1.weight.detach().clone()
    assert project_displacement(model, anchors, .1) == ["fc3"]
    assert torch.equal(model.conv1.weight, inside)
    torch.testing.assert_close((model.fc3.weight - anchors["fc3"]).norm(), .1 * anchors["fc3"].norm())
    with pytest.raises(ValueError, match="radius"):
        project_displacement(model, anchors, 0.)
