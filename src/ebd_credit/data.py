"""Checksum-verified training archives, protected partitions and replayable batches."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import pickle
import shutil
import tarfile
import urllib.request

import numpy as np
import torch
from torch.nn import functional as F

# Pinned dataset checksums match the installed torchvision CIFAR metadata.
CIFAR = {
    "cifar10": dict(classes=10, folder="cifar-10-batches-py", archive="cifar-10-python.tar.gz",
                    md5="c58f30108f718f92721af3b95e74349a", label_key="labels",
                    train=[("data_batch_1", "c99cafc152244af753f735de768cd75f"),
                           ("data_batch_2", "d4bba439e000b95fd0a9bffe97cbabec"),
                           ("data_batch_3", "54ebc095f3ab1f0389bbae665268c751"),
                           ("data_batch_4", "634d18415352ddfa80567beed471001a"),
                           ("data_batch_5", "482c414d41f54cd18b22e5b47cb7c3cb")]),
    "cifar100": dict(classes=100, folder="cifar-100-python", archive="cifar-100-python.tar.gz",
                     md5="eb9058c3a382ffc7106e4002c42a8d85", label_key="fine_labels",
                     train=[("train", "16019d7e3df5f24257cddd939b257f8d")]),
}
# SVHN: only the official training file is ever acquired; the official test file is never downloaded or read.
SVHN = dict(classes=10, folder="svhn", file="train_32x32.mat", url="http://ufldl.stanford.edu/housenumbers/train_32x32.mat",
            md5="e26dedcc434d2e4c54c9b2d4a06d8373", examples=73257)
MEAN = (.4914, .4822, .4465)
STD = (.2470, .2435, .2616)
CIFAR10_SPLIT_SHA256 = "9423d62173cbb401ebda6b307f19a1c61c02e1e5b0b08d54e8ca71ca8ffba4b3"
SVHN_SPLIT_SHA256 = "c10b00bdb58ac7e9c6284bd455fcfd258d49772a13c28c80602e8330e9228b36"  # pinned 23 Nov 2026 at first build


def target_training_data(root, dataset, *, download=False):
    """The protected training-file data for a fine-tuning target: ``cifar10`` or ``svhn``."""
    if dataset == "cifar10":
        return ProtectedCIFAR.official_train(root, "cifar10", download=download)
    if dataset == "svhn":
        return ProtectedCIFAR.official_svhn_train(root, download=download)
    raise ValueError("Target dataset must be cifar10 or svhn")


def file_hash(path, algorithm="sha256"):
    digest = hashlib.new(algorithm)
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(2**20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def json_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def private_seed(*parts):
    digest = hashlib.sha256(":".join(str(p) for p in parts).encode()).digest()
    return int.from_bytes(digest[:8], "little") % (2**63 - 1)


def prepare_training_files(root, dataset, *, download=False):
    """Extract only allowlisted train members; never unpickle unchecked files."""
    spec, root = CIFAR[dataset], Path(root)
    paths = [root / spec["folder"] / name for name, _ in spec["train"]]
    if all(path.is_file() and file_hash(path, "md5") == md5 for path, (_, md5) in zip(paths, spec["train"])):
        return paths
    archive = root / spec["archive"]
    partial = root / (spec["archive"] + ".part")
    if not archive.exists() and partial.exists() and file_hash(partial, "md5") == spec["md5"]:
        partial.replace(archive)
    if not archive.exists():
        if not download:
            raise FileNotFoundError(f"Missing {archive}; use --download to acquire the official archive")
        root.mkdir(parents=True, exist_ok=True)
        url = "https://www.cs.toronto.edu/~kriz/" + spec["archive"]
        with urllib.request.urlopen(url, timeout=120) as response, partial.open("wb") as output:
            shutil.copyfileobj(response, output)
        if file_hash(partial, "md5") != spec["md5"]:
            raise ValueError("Downloaded CIFAR archive failed its published checksum")
        partial.replace(archive)
    if file_hash(archive, "md5") != spec["md5"]:
        raise ValueError("CIFAR archive checksum mismatch")
    with tarfile.open(archive, "r:gz") as handle:
        for path, (name, expected) in zip(paths, spec["train"]):
            member = handle.getmember(spec["folder"] + "/" + name)
            if not member.isfile():
                raise ValueError("Expected a regular training file in CIFAR archive")
            path.parent.mkdir(parents=True, exist_ok=True)
            temp = path.with_name(path.name + ".part")
            with handle.extractfile(member) as source, temp.open("wb") as output:
                shutil.copyfileobj(source, output)
            if file_hash(temp, "md5") != expected:
                raise ValueError("CIFAR training member checksum mismatch")
            temp.replace(path)
    return paths


def stratified_split(labels, *, seed=2026, sizes=(40000, 5000, 5000)):
    """Same split algorithm as the earlier CIFAR study, without a legacy import."""
    labels = np.asarray(labels)
    classes = np.unique(labels)
    if len(sizes) != 3 or sum(sizes) != len(labels) or any(n <= 0 or n % len(classes) for n in sizes):
        raise ValueError("Sizes must partition balanced classes into three nonempty splits")
    generator = np.random.default_rng(seed)
    splits = {name: [] for name in ("train", "development", "assessment")}
    for label in classes:
        ids = generator.permutation(np.flatnonzero(labels == label))
        if len(ids) != len(labels) // len(classes):
            raise ValueError("Balanced source classes are required")
        offset = 0
        for name, count in zip(splits, sizes):
            count //= len(classes)
            splits[name].extend(ids[offset:offset + count].tolist())
            offset += count
    return {name: np.sort(ids).astype(np.int64) for name, ids in splits.items()}


def proportional_split(labels, *, seed=2026, fractions=(.8, .1, .1)):
    """Class-stratified split for unbalanced classes: each class is divided in the given proportions."""
    labels = np.asarray(labels)
    if len(fractions) != 3 or abs(sum(fractions) - 1) > 1e-12 or any(f <= 0 for f in fractions):
        raise ValueError("Three positive fractions summing to one are required")
    generator = np.random.default_rng(seed)
    splits = {name: [] for name in ("train", "development", "assessment")}
    for label in np.unique(labels):
        ids = generator.permutation(np.flatnonzero(labels == label))
        development = int(round(fractions[1] * len(ids)))
        assessment = int(round(fractions[2] * len(ids)))
        train = len(ids) - development - assessment
        splits["train"].extend(ids[:train].tolist())
        splits["development"].extend(ids[train:train + development].tolist())
        splits["assessment"].extend(ids[train + development:].tolist())
    return {name: np.sort(ids).astype(np.int64) for name, ids in splits.items()}


def prepare_svhn_training_file(root, *, download=False):
    """Checksum-verified official SVHN training file (``train_32x32.mat``); never the test file."""
    path = Path(root) / SVHN["folder"] / SVHN["file"]
    partial = path.with_name(path.name + ".part")
    if not path.exists() and partial.exists() and file_hash(partial, "md5") == SVHN["md5"]:
        partial.replace(path)
    if not path.exists():
        if not download:
            raise FileNotFoundError(f"Missing {path}; use download=True to acquire the official training file")
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(SVHN["url"], timeout=300) as response, partial.open("wb") as output:
            shutil.copyfileobj(response, output)
        if file_hash(partial, "md5") != SVHN["md5"]:
            raise ValueError("Downloaded SVHN training file failed its published checksum")
        partial.replace(path)
    if file_hash(path, "md5") != SVHN["md5"]:
        raise ValueError("SVHN training file checksum mismatch")
    return path


def validate_splits(splits, size):
    if set(splits) != {"train", "development", "assessment"}:
        raise ValueError("Exactly three named partitions are required")
    values = [np.asarray(v) for v in splits.values()]
    if any(v.ndim != 1 or not np.issubdtype(v.dtype, np.integer) or len(v) == 0 for v in values):
        raise ValueError("Partitions must be nonempty integer vectors")
    joined = np.concatenate(values)
    if len(joined) != size or not np.array_equal(np.sort(joined), np.arange(size)):
        raise ValueError("Partitions overlap, omit examples, or include invalid indices")


def epoch_order(indices, *, seed, epoch):
    generator = torch.Generator().manual_seed(private_seed("order-v1", seed, epoch))
    return np.asarray(indices)[torch.randperm(len(indices), generator=generator).numpy()]


@dataclass
class ProtectedCIFAR:
    images: np.ndarray
    labels: np.ndarray
    splits: dict
    dataset: str
    mean: tuple = MEAN
    std: tuple = STD
    source_files: tuple = ()

    def __post_init__(self):
        if self.images.dtype != np.uint8 or self.images.shape != (len(self.labels), 32, 32, 3):
            raise ValueError("Expected uint8 [N,32,32,3] images")
        self.labels = np.array(self.labels, dtype=np.int64, copy=True)
        validate_splits(self.splits, len(self.labels))
        self.splits = {k: np.array(v, dtype=np.int64, copy=True) for k, v in self.splits.items()}
        self.classes = int(self.labels.max()) + 1
        if self.labels.min() < 0 or not np.array_equal(np.unique(self.labels), np.arange(self.classes)):
            raise ValueError("Labels must cover contiguous classes")
        if len(self.mean) != 3 or len(self.std) != 3 or any(not np.isfinite(v) or v <= 0 for v in self.std):
            raise ValueError("Invalid normalization")
        for ids in self.splits.values():
            ids.setflags(write=False)
        self._membership = {key: np.isin(np.arange(len(self.labels)), ids) for key, ids in self.splits.items()}
        digest = hashlib.sha256(self.images.tobytes())
        digest.update(self.labels.astype("<i8").tobytes())
        self.data_sha256 = digest.hexdigest()
        self.split_sha256 = json_hash({k: v.tolist() for k, v in self.splits.items()})
        self.identity = dict(dataset=self.dataset, data_sha256=self.data_sha256, split_sha256=self.split_sha256,
                             preprocessing=dict(cpu_dtype="float32", scale=255, mean=list(self.mean), std=list(self.std)))

    @classmethod
    def official_train(cls, root, dataset, *, download=False):
        paths = prepare_training_files(root, dataset, download=download)
        spec = CIFAR[dataset]
        arrays, labels, records = [], [], []
        for path in paths:
            # prepare_training_files checked all published training-file digests.
            with path.open("rb") as handle:
                entry = pickle.load(handle, encoding="latin1")
            arrays.append(entry["data"])
            labels.extend(entry[spec["label_key"]])
            records.append(dict(name=path.name, sha256=file_hash(path), md5=file_hash(path, "md5")))
        images = np.concatenate(arrays).reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1).copy()
        labels = np.asarray(labels, dtype=np.int64)
        if len(labels) != 50000 or len(np.unique(labels)) != spec["classes"]:
            raise ValueError("Unexpected official CIFAR training dimensions")
        splits = stratified_split(labels)
        data = cls(images, labels, splits, dataset, source_files=tuple(records))
        if dataset == "cifar10" and data.split_sha256 != CIFAR10_SPLIT_SHA256:
            raise ValueError("CIFAR-10 split differs from the previously inspected/protected partition")
        return data

    @classmethod
    def official_svhn_train(cls, root, *, download=False):
        """SVHN's official training file under the same three-partition protection (80/10/10 per class).

        Labels follow the file's convention with digit 0 stored as 10, mapped here to class 0. The source CIFAR
        normalization is kept, so a CIFAR-100 backbone sees SVHN inputs on the scale it was trained with.
        """
        from scipy.io import loadmat
        path = prepare_svhn_training_file(root, download=download)
        contents = loadmat(path)
        images = np.ascontiguousarray(contents["X"].transpose(3, 0, 1, 2))
        labels = contents["y"].reshape(-1).astype(np.int64) % 10
        if len(labels) != SVHN["examples"] or images.shape != (SVHN["examples"], 32, 32, 3) or images.dtype != np.uint8:
            raise ValueError("Unexpected official SVHN training dimensions")
        data = cls(images, labels, proportional_split(labels), "svhn",
                   source_files=(dict(name=path.name, sha256=file_hash(path), md5=file_hash(path, "md5")),))
        if SVHN_SPLIT_SHA256 is not None and data.split_sha256 != SVHN_SPLIT_SHA256:
            raise ValueError("SVHN split differs from the pinned protected partition")
        return data

    def check_indices(self, indices, partition):
        if partition not in {"train", "development"}:
            raise ValueError("Assessment and official-test access are disabled in the source runner")
        ids = np.asarray(indices)
        if ids.ndim != 1 or len(ids) == 0 or not np.issubdtype(ids.dtype, np.integer):
            raise ValueError("Expected nonempty integer sample identities")
        if np.any(ids < 0) or np.any(ids >= len(self.labels)) or not self._membership[partition][ids].all():
            raise ValueError(f"Sample does not belong to declared {partition} partition")
        return ids

    def fixed_probe(self, partition, *, per_class, seed):
        if partition not in {"train", "development"} or type(per_class) is not int or per_class < 1:
            raise ValueError("Invalid probe partition or class count")
        generator = np.random.default_rng(seed)
        result = []
        for label in range(self.classes):
            candidates = self.splits[partition][self.labels[self.splits[partition]] == label]
            if len(candidates) < per_class:
                raise ValueError("Requested probe exceeds available examples")
            result.extend(generator.choice(candidates, per_class, replace=False).tolist())
        return np.asarray(result, dtype=np.int64)

    def batch(self, indices, *, partition, epoch=0, augment=False, augmentation_seed=0, device="cpu", dtype=torch.float64):
        ids = self.check_indices(indices, partition)
        if augment and partition != "train":
            raise ValueError("Evaluation augmentation is not part of this protocol")
        mean = torch.tensor(self.mean, dtype=torch.float32).view(3, 1, 1)
        std = torch.tensor(self.std, dtype=torch.float32).view(3, 1, 1)
        images = []
        for index in ids:
            # Preserve the source CPU ToTensor/Normalize ordering before transfer/cast.
            image = torch.from_numpy(self.images[int(index)]).permute(2, 0, 1).float() / 255
            if augment:
                generator = torch.Generator().manual_seed(private_seed("augment-v1", augmentation_seed, epoch, int(index)))
                top, left = torch.randint(0, 5, (2,), generator=generator).tolist()
                image = F.pad(image.unsqueeze(0), (2, 2, 2, 2), mode="reflect")[0, :, top:top+32, left:left+32]
                if torch.rand((), generator=generator).item() < .5:
                    image = image.flip(-1)
            images.append((image - mean) / std)
        return torch.stack(images).to(device=device, dtype=dtype), torch.tensor(self.labels[ids], device=device)
