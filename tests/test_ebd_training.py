from dataclasses import replace
import random

import numpy as np
import pytest
import torch

from ebd_credit.config import CNNConfig, EBDConfig
from ebd_credit.runtime import configure_device
from ebd_credit.state import capture_rng, load_checkpoint, save_checkpoint, tree_hash
from ebd_credit.training import SourceTrainer, TrainingConfig, replay_next_update
from test_ebd_data import synthetic_data


def tiny_config():
    return replace(EBDConfig.source_pilot(num_classes=2), cnn=CNNConfig(num_classes=2, channels=(2, 2, 2), hidden_width=4))


@pytest.mark.parametrize("method", ["bp", "ebd"])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"))])
def test_disk_resume_matches_uninterrupted_across_schedule_boundary(tmp_path, method, device):
    device = configure_device(device)
    data = synthetic_data()
    trainer = SourceTrainer(tiny_config(), TrainingConfig(method, batch_size=3, augment=True), data, device=device)
    for _ in range(7):  # Four batches per epoch; checkpoint before epoch 2.
        trainer.train_step()
    path = tmp_path / "checkpoint.pt"
    save_checkpoint(path, trainer.snapshot())
    loaded = load_checkpoint(path)
    loaded_hash = tree_hash(loaded)
    assert replay_next_update(trainer, loaded)["passed"]
    assert tree_hash(loaded) == loaded_hash
    expected_records = [trainer.train_step(), trainer.train_step()]
    expected_state = tree_hash(trainer.snapshot())
    replay = SourceTrainer.from_snapshot(loaded, data, device=device)
    assert [replay.train_step(), replay.train_step()] == expected_records
    assert tree_hash(replay.snapshot()) == expected_state
    assert replay.step == 9
    assert replay.optimizer.param_groups[0]["lr"] == 1e-4 * .97
    if method == "ebd":
        assert replay.histories.commits == 9


@pytest.mark.parametrize("method", ["bp", "ebd"])
def test_evaluation_is_complete_aggregate_and_does_not_change_learning_state(method):
    data = synthetic_data()
    trainer = SourceTrainer(tiny_config(), TrainingConfig(method, batch_size=3), data)
    trainer.train_step()
    before = tree_hash(trainer.snapshot())
    a = trainer.evaluate(batch_size=3)
    b = trainer.evaluate(batch_size=4)
    assert a["complete_partition"] and a["examples"] == 4
    for key in ("accuracy", "macro_f1", "macro_auc", "mse"):
        assert a[key] == pytest.approx(b[key], abs=1e-14)
    assert tree_hash(trainer.snapshot()) == before
    with pytest.raises(ValueError, match="Assessment"):
        trainer.evaluate(partition="assessment")


def test_checkpoint_rejects_wrong_split_corruption_overwrite_and_replays_rng(tmp_path):
    data = synthetic_data()
    trainer = SourceTrainer(tiny_config(), TrainingConfig("ebd", batch_size=3), data)
    path = tmp_path / "state.pt"
    snapshot = trainer.snapshot()
    save_checkpoint(path, snapshot)
    with pytest.raises(FileExistsError):
        save_checkpoint(path, snapshot)
    expected = (random.random(), np.random.rand(), torch.rand(2))
    SourceTrainer.from_snapshot(load_checkpoint(path), data)
    actual = (random.random(), np.random.rand(), torch.rand(2))
    assert actual[:2] == expected[:2] and torch.equal(actual[2], expected[2])
    wrong = synthetic_data()
    wrong.identity = {**wrong.identity, "split_sha256": "different"}
    with pytest.raises(ValueError, match="source/data/split"):
        SourceTrainer.from_snapshot(snapshot, wrong)
    with path.open("ab") as handle:
        handle.write(b"changed")
    with pytest.raises(ValueError, match="checksum"):
        load_checkpoint(path)


@pytest.mark.parametrize("method", ["bp", "ebd"])
def test_bounded_synthetic_training_reduces_task_mse(method):
    data = synthetic_data()
    config = tiny_config()
    config = replace(config, schedule=replace(config.schedule, learning_rate=1e-3, kind="constant"))
    trainer = SourceTrainer(config, TrainingConfig(method, batch_size=3), data)
    initial = trainer.evaluate(partition="train")["mse"]
    for _ in range(40):
        trainer.train_step()
    final = trainer.evaluate(partition="train")["mse"]
    # A numerical learning sanity check, not a feature-quality/performance gate.
    assert final < initial
