import numpy as np
import pytest

from ebd_credit import data as data_module
from ebd_credit.data import ProtectedCIFAR, file_hash, proportional_split, target_training_data


def test_proportional_split_is_disjoint_complete_stratified_and_deterministic():
    labels = np.repeat(np.arange(10), [50, 120, 37, 80, 61, 44, 90, 33, 70, 115])
    splits = proportional_split(labels)
    joined = np.concatenate(list(splits.values()))
    assert len(joined) == len(labels) and np.array_equal(np.sort(joined), np.arange(len(labels)))
    for label in range(10):
        count = (labels == label).sum()
        for name, fraction in (("train", .8), ("development", .1), ("assessment", .1)):
            assert abs((labels[splits[name]] == label).sum() - fraction * count) <= 1
    again = proportional_split(labels)
    assert all(np.array_equal(splits[k], again[k]) for k in splits)


def test_unknown_target_is_refused(tmp_path):
    with pytest.raises(ValueError, match="cifar10 or svhn"):
        target_training_data(tmp_path, "mnist")


def test_svhn_loader_maps_label_ten_to_zero_and_protects_assessment(tmp_path, monkeypatch):
    scipy_io = pytest.importorskip("scipy.io")
    rng = np.random.default_rng(0)
    n = 200
    images = rng.integers(0, 256, (32, 32, 3, n), dtype=np.uint8)
    labels = np.tile(np.arange(1, 11), n // 10).reshape(-1, 1)  # the file stores digit 0 as 10
    folder = tmp_path / "svhn"
    folder.mkdir()
    scipy_io.savemat(folder / "train_32x32.mat", dict(X=images, y=labels))
    monkeypatch.setitem(data_module.SVHN, "md5", file_hash(folder / "train_32x32.mat", "md5"))
    monkeypatch.setitem(data_module.SVHN, "examples", n)
    pinned = data_module.SVHN_SPLIT_SHA256
    with pytest.raises(ValueError, match="pinned"):
        ProtectedCIFAR.official_svhn_train(tmp_path)  # a different split never passes the pinned hash
    monkeypatch.setattr(data_module, "SVHN_SPLIT_SHA256", None)
    data = ProtectedCIFAR.official_svhn_train(tmp_path)
    assert pinned is not None and data.split_sha256 != pinned
    assert data.dataset == "svhn" and data.classes == 10
    assert set(np.unique(data.labels)) == set(range(10)) and (data.labels == 0).sum() == n // 10
    assert np.array_equal(data.images[3], images[..., 3])
    with pytest.raises(ValueError, match="Assessment"):
        data.batch(data.splits["assessment"][:2], partition="assessment")
    x, y = data.batch(data.splits["train"][:4], partition="train")
    assert tuple(x.shape) == (4, 3, 32, 32)


def test_svhn_checksum_mismatch_is_refused(tmp_path):
    folder = tmp_path / "svhn"
    folder.mkdir()
    (folder / "train_32x32.mat").write_bytes(b"not the official file")
    with pytest.raises(ValueError, match="checksum"):
        ProtectedCIFAR.official_svhn_train(tmp_path)
