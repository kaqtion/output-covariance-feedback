import pytest
import torch
from torch.nn import functional as F

from ebd_credit.config import EBDConfig
from ebd_credit.state import load_checkpoint, save_checkpoint
from ebd_credit.strong_backbone import StandardCNN, augment, cosine_rate, ebd_config, fold_batch_norm, folded_network
from ebd_credit.transfer import backbone_from_snapshot, build_target


def trained_like(slope, seed=0):
    """A StandardCNN whose batch-norm statistics and affine parameters are far from their defaults."""
    torch.manual_seed(seed)
    model = StandardCNN(num_classes=100, negative_slope=slope)
    with torch.no_grad():
        for bn in (model.bn1, model.bn2, model.bn3, model.bn4):
            bn.weight.uniform_(.5, 2.)
            bn.bias.normal_(0, .5)
            bn.running_mean.normal_(0, .3)
            bn.running_var.uniform_(.2, 3.)
    return model.eval()


@pytest.mark.parametrize("slope", [0., .1])
def test_folding_is_exact_in_float64(slope):
    model = trained_like(slope)
    x = torch.randn(16, 3, 32, 32, dtype=torch.float64)
    reference = model.double()(x)
    folded = folded_network(model)
    assert folded.config.cnn.negative_slope == slope
    assert torch.allclose(folded(x), reference, rtol=1e-12, atol=1e-12)


def test_folded_state_has_nonzero_biases_and_ebdcnn_keys():
    state = fold_batch_norm(trained_like(0.))
    assert all(v.dtype == torch.float64 for v in state.values())
    assert all(state[f"{n}.bias"].abs().sum() > 0 for n in ("conv1", "conv2", "conv3", "fc3"))


def test_augment_is_a_reflect_crop_or_its_flip_and_reproducible():
    x = torch.randn(32, 3, 32, 32)
    a = augment(x, torch.Generator().manual_seed(3))
    b = augment(x, torch.Generator().manual_seed(3))
    assert a.shape == x.shape and torch.equal(a, b)
    padded = F.pad(x, (4, 4, 4, 4), mode="reflect")
    for i in range(len(x)):
        crops = [padded[i, :, r:r + 32, c:c + 32] for r in range(9) for c in range(9)]
        assert any(torch.equal(a[i], crop) or torch.equal(a[i], crop.flip(-1)) for crop in crops)


def test_cosine_rate_warms_up_then_decays_to_zero():
    assert cosine_rate(1., 0, 100, 10) == pytest.approx(.1)
    assert cosine_rate(1., 9, 100, 10) == pytest.approx(1.)
    assert cosine_rate(1., 10, 100, 10) == pytest.approx(1.)
    assert cosine_rate(1., 100, 100, 10) == pytest.approx(0., abs=1e-12)


def test_exported_snapshot_loads_as_a_backbone_with_frozen_folded_biases(tmp_path):
    model = trained_like(0.)
    snapshot = dict(schema=2, config=ebd_config(model).to_dict(), identity=dict(data=dict(dataset="cifar100")),
                    model=fold_batch_norm(model), step=7, assessment_evaluated=False, official_test_evaluated=False)
    save_checkpoint(tmp_path / "step_000007.pt", snapshot)
    state = load_checkpoint(tmp_path / "step_000007.pt")
    backbone = backbone_from_snapshot(state, negative_slope=0.)
    target = build_target(EBDConfig.transfer_pilot(num_classes=10), backbone, head_seed=1, device="cpu")
    for name in ("conv1", "conv2", "conv3", "fc3"):
        layer = getattr(target, name)
        assert torch.equal(layer.bias.detach(), backbone[f"{name}.bias"])
        assert not layer.bias.requires_grad
    # The target's hidden blocks reproduce the source network's fc3 activity exactly.
    x = torch.randn(4, 3, 32, 32, dtype=torch.float64)
    source = folded_network(model)
    assert torch.allclose(target.forward_with_cache(x)[1][3].activity, source.forward_with_cache(x)[1][3].activity, rtol=0, atol=0)
    # A fine-tuning step with an optimizer over all parameters leaves the frozen biases untouched.
    optimizer = torch.optim.Adam(target.parameters(), lr=1e-2, weight_decay=1e-3)
    F.mse_loss(target(x), torch.zeros(4, 10, dtype=torch.float64)).backward()
    optimizer.step()
    assert all(torch.equal(getattr(target, n).bias.detach(), backbone[f"{n}.bias"]) for n in ("conv1", "conv2", "conv3", "fc3"))


def test_leaky_snapshot_is_refused_by_a_relu_target():
    model = trained_like(.1)
    state = dict(schema=2, config=ebd_config(model).to_dict(), model=fold_batch_norm(model), step=1,
                 assessment_evaluated=False, official_test_evaluated=False)
    with pytest.raises(ValueError):
        backbone_from_snapshot(state, negative_slope=0.)
    assert set(backbone_from_snapshot(state, negative_slope=.1)) >= {"conv1.bias", "fc3.weight"}
