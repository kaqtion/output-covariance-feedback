"""The single, deliberate path to the protected assessment partition.

Every runner refuses assessment indices (``ProtectedCIFAR.check_indices``). This module is the only reader, and only
under a lock: a JSON record naming every checkpoint to be assessed with its file SHA-256, stored beside a ``.sha256``
sidecar written when the lock was made. ``unlock_assessment`` verifies the lock and every checkpoint hash, refuses
if the append-only access log already holds an entry for this lock and dataset, appends the access entry *before*
returning any data, and then returns the normalized assessment images. A lock can therefore unlock each dataset once.
"""

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .data import file_hash


def lock_digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_lock(lock_path, root):
    """The lock record after checking its sidecar hash and every listed checkpoint's file hash."""
    lock_path = Path(lock_path)
    sidecar = lock_path.with_suffix(lock_path.suffix + ".sha256")
    if not sidecar.exists() or sidecar.read_text(encoding="utf-8").strip() != lock_digest(lock_path):
        raise ValueError("Lock record is missing its sidecar or was modified after locking")
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    if not lock.get("entries"):
        raise ValueError("Lock record lists no checkpoints")
    for entry in lock["entries"]:
        path = Path(entry["checkpoint"])
        path = path if path.is_absolute() else Path(root) / path
        if file_hash(path) != entry["checkpoint_sha256"]:
            raise ValueError(f"Checkpoint changed after locking: {entry['checkpoint']}")
    return lock


def unlock_assessment(data, lock_path, log_path, *, root, purpose):
    """Normalized assessment images and labels of ``data`` for a verified, unused lock; logs the access first."""
    verify_lock(lock_path, root)
    digest, log_path = lock_digest(lock_path), Path(log_path)
    entries = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip()] if log_path.exists() else []
    if any(e["lock_sha256"] == digest and e["dataset"] == data.dataset for e in entries):
        raise PermissionError(f"The assessment partition of {data.dataset} was already read under this lock")
    ids = np.asarray(data.splits["assessment"])
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(), lock=Path(lock_path).as_posix(), lock_sha256=digest,
                                     dataset=data.dataset, split_sha256=data.split_sha256, examples=len(ids), purpose=purpose)) + "\n")
    mean = torch.tensor(data.mean, dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor(data.std, dtype=torch.float32).view(1, 3, 1, 1)
    x = (torch.from_numpy(data.images[ids]).permute(0, 3, 1, 2).float() / 255 - mean) / std
    return x, torch.from_numpy(data.labels[ids])
