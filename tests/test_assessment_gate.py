import json

import pytest
import torch

from ebd_credit.assessment import lock_digest, unlock_assessment, verify_lock
from ebd_credit.data import file_hash
from test_ebd_data import synthetic_data


def make_lock(tmp_path):
    checkpoint = tmp_path / "selected.pt"
    torch.save({"w": torch.ones(2)}, checkpoint)
    lock = tmp_path / "lock.json"
    lock.write_text(json.dumps(dict(schema=1, entries=[dict(checkpoint=str(checkpoint), checkpoint_sha256=file_hash(checkpoint),
                                                             target_dataset="synthetic")])), encoding="utf-8")
    lock.with_suffix(".json.sha256").write_text(lock_digest(lock) + "\n", encoding="utf-8")
    return lock, checkpoint


def test_unlock_returns_assessment_once_and_logs_before_reading(tmp_path):
    data = synthetic_data()
    lock, _ = make_lock(tmp_path)
    log = tmp_path / "access.jsonl"
    x, y = unlock_assessment(data, lock, log, root=tmp_path, purpose="test")
    assert len(x) == len(data.splits["assessment"]) and tuple(x.shape[1:]) == (3, 32, 32)
    assert torch.equal(y, torch.from_numpy(data.labels[data.splits["assessment"]]))
    entries = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    assert len(entries) == 1 and entries[0]["lock_sha256"] == lock_digest(lock) and entries[0]["purpose"] == "test"
    with pytest.raises(PermissionError):
        unlock_assessment(data, lock, log, root=tmp_path, purpose="again")
    assert len(log.read_text(encoding="utf-8").splitlines()) == 1


def test_modified_lock_or_checkpoint_is_refused(tmp_path):
    lock, checkpoint = make_lock(tmp_path)
    verify_lock(lock, tmp_path)
    torch.save({"w": torch.zeros(2)}, checkpoint)
    with pytest.raises(ValueError, match="Checkpoint changed"):
        verify_lock(lock, tmp_path)
    second = tmp_path / "second"
    second.mkdir()
    lock2, _ = make_lock(second)
    lock2.write_text(lock2.read_text(encoding="utf-8").replace("synthetic", "other"), encoding="utf-8")
    with pytest.raises(ValueError, match="modified"):
        verify_lock(lock2, tmp_path)


def test_runners_still_refuse_assessment_indices():
    data = synthetic_data()
    with pytest.raises(ValueError, match="Assessment"):
        data.batch(data.splits["assessment"][:1], partition="assessment")
