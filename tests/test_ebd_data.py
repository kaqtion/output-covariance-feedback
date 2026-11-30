import json

import numpy as np
import pytest
import torch

from ebd_credit.data import ProtectedCIFAR, epoch_order, stratified_split, validate_splits


def synthetic_data():
    generator = np.random.default_rng(6)
    labels = np.repeat(np.arange(2), 10)
    images = generator.integers(0, 256, (20, 32, 32, 3), dtype=np.uint8)
    splits = stratified_split(labels, seed=8, sizes=(12, 4, 4))
    return ProtectedCIFAR(images, labels, splits, "synthetic")


def test_splits_reject_overlap_and_protected_batches():
    data = synthetic_data()
    broken = {k: v.copy() for k, v in data.splits.items()}
    broken["train"][0] = broken["assessment"][0]
    with pytest.raises(ValueError, match="overlap"):
        validate_splits(broken, 20)
    with pytest.raises(ValueError, match="Assessment"):
        data.batch(data.splits["assessment"], partition="assessment")
    with pytest.raises(ValueError, match="declared train"):
        data.batch(data.splits["development"], partition="train")
    with pytest.raises(ValueError, match="integer"):
        data.batch([1.1], partition="train")


def test_cpu_scaling_matches_source_torchvision_transform_and_cast_order():
    from torchvision.transforms import Compose, Normalize, ToTensor
    data = synthetic_data()
    index = data.splits["train"][0]
    x, _ = data.batch([index], partition="train")
    expected = Compose([ToTensor(), Normalize(data.mean, data.std)])(data.images[index]).double()
    torch.testing.assert_close(x[0], expected, rtol=0, atol=0)


def test_order_and_augmentation_are_stateless_and_partition_specific():
    data = synthetic_data()
    ids = data.splits["train"][:3]
    before = torch.get_rng_state().clone()
    x, _ = data.batch(ids, partition="train", augment=True, epoch=3, augmentation_seed=52)
    y, _ = data.batch(ids, partition="train", augment=True, epoch=3, augmentation_seed=52)
    torch.testing.assert_close(x, y, rtol=0, atol=0)
    assert not torch.equal(x, data.batch(ids, partition="train", augment=True, epoch=4, augmentation_seed=52)[0])
    assert torch.equal(before, torch.get_rng_state())
    assert np.array_equal(epoch_order(ids, seed=4, epoch=8), epoch_order(ids, seed=4, epoch=8))
    assert np.array_equal(np.sort(epoch_order(ids, seed=4, epoch=8)), np.sort(ids))
    probe = data.fixed_probe("development", per_class=2, seed=10)
    assert len(probe) == 4 and np.bincount(data.labels[probe]).tolist() == [2, 2]
    with pytest.raises(ValueError, match="Evaluation augmentation"):
        data.batch(probe, partition="development", augment=True)


def test_cached_member_must_pass_checksum_before_unpickling(tmp_path, monkeypatch):
    from ebd_credit import data as module
    target = tmp_path / "cifar-100-python"
    target.mkdir()
    (target / "train").write_bytes(b"not a dataset")
    def forbidden(*args, **kwargs):
        raise AssertionError("Unchecked pickle was loaded")
    monkeypatch.setattr(module.pickle, "load", forbidden)
    with pytest.raises(FileNotFoundError):
        ProtectedCIFAR.official_train(tmp_path, "cifar100")
