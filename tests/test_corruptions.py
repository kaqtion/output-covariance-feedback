import numpy as np
import pytest
import torch

from ebd_credit.corruptions import PARAMETERS, SEVERITIES, corrupt, normalize
from ebd_credit.data import MEAN, STD


@pytest.fixture
def images():
    return np.random.default_rng(1).integers(0, 256, (6, 32, 32, 3), dtype=np.uint8)


@pytest.mark.parametrize("kind", sorted(PARAMETERS))
def test_every_corruption_is_bounded_shaped_and_deterministic(images, kind):
    for severity in SEVERITIES:
        a, b = corrupt(images, kind, severity, seed=3), corrupt(images, kind, severity, seed=3)
        assert a.shape == (6, 3, 32, 32) and a.dtype == torch.float32
        assert torch.equal(a, b) and float(a.min()) >= 0 and float(a.max()) <= 1


@pytest.mark.parametrize("kind", ["gaussian_noise", "gaussian_blur", "contrast", "brightness_additive", "jpeg"])
def test_distortion_grows_with_severity(images, kind):
    clean = torch.from_numpy(images).permute(0, 3, 1, 2).float() / 255
    errors = [(corrupt(images, kind, s) - clean).abs().mean().item() for s in SEVERITIES]
    assert errors[0] > 0 and errors[-1] > errors[0]


def test_blur_preserves_a_constant_image_and_contrast_preserves_the_mean():
    constant = np.full((2, 32, 32, 3), 128, dtype=np.uint8)
    assert torch.allclose(corrupt(constant, "gaussian_blur", 5), torch.full((2, 3, 32, 32), 128 / 255), atol=1e-6)
    images = np.random.default_rng(2).integers(60, 200, (2, 32, 32, 3), dtype=np.uint8)
    clean = torch.from_numpy(images).permute(0, 3, 1, 2).float() / 255
    assert torch.allclose(corrupt(images, "contrast", 3).mean(dim=(1, 2, 3)), clean.mean(dim=(1, 2, 3)), atol=1e-6)


def test_unknown_inputs_are_refused_and_normalization_matches_the_data_module(images):
    with pytest.raises(ValueError):
        corrupt(images, "fog", 1)
    with pytest.raises(ValueError):
        corrupt(images, "contrast", 6)
    x = torch.rand(2, 3, 32, 32)
    expected = (x - torch.tensor(MEAN).view(1, 3, 1, 1)) / torch.tensor(STD).view(1, 3, 1, 1)
    assert torch.allclose(normalize(x, MEAN, STD), expected)
