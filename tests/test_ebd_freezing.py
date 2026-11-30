from dataclasses import replace

import pytest
import torch
from torch.nn import functional as F

from ebd_credit.local_update import commit_local_update, propose_local_update
from ebd_credit.runtime import configure_device
from ebd_credit.state import cpu_tree, load_checkpoint, save_checkpoint, tree_hash
from ebd_credit.training import SourceTrainer, TrainingConfig, replay_next_update
from test_ebd_data import synthetic_data
from test_ebd_training import tiny_config


DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"))]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("method", ["bp", "ebd"])
def test_head_only_preserves_existing_adam_moments_and_replays(tmp_path, method, device):
    device = configure_device(device)
    data = synthetic_data()
    parent = SourceTrainer(tiny_config(), TrainingConfig(method, batch_size=3), data, device=device)
    parent.train_step()  # Populate hidden moments before freezing.
    control = SourceTrainer(tiny_config(), TrainingConfig(method, batch_size=3, train_hidden=False), data, device=device)
    control.model.load_state_dict(parent.model.state_dict())
    control.optimizer.load_state_dict(cpu_tree(parent.optimizer.state_dict()))
    if parent.histories is not None:
        control.histories = parent.histories.clone()
    control.step = parent.step
    hidden = {name: p.detach().clone() for name, p in control.model.named_parameters() if not p.requires_grad}
    moments = tree_hash([control.optimizer.state.get(p) for p in control.model.parameters() if not p.requires_grad])
    head = control.model.fc4.weight.detach().clone()
    for p in control.model.parameters():
        p.grad = torch.ones_like(p)  # Include stale frozen gradients.
    for _ in range(3):
        row = control.train_step()
        assert all(row["layer_norms"][name]["displacement_norm"] == 0 for name in ("conv1", "conv2", "conv3", "fc3"))
    for name, p in control.model.named_parameters():
        if name in hidden:
            assert torch.equal(p, hidden[name]) and p.grad is None
    assert tree_hash([control.optimizer.state.get(p) for p in control.model.parameters() if not p.requires_grad]) == moments
    assert not torch.equal(head, control.model.fc4.weight)
    if control.histories is not None:
        assert control.histories.commits == control.step
    path = tmp_path / "frozen.pt"
    save_checkpoint(path, control.snapshot())
    loaded = load_checkpoint(path)
    assert replay_next_update(control, loaded)["passed"]
    assert not SourceTrainer.from_snapshot(loaded, data, device=device).model.conv1.weight.requires_grad


@pytest.mark.parametrize("device", DEVICES)
def test_correlation_decay_is_negative_control_with_frozen_features(device):
    device = configure_device(device)
    data, config = synthetic_data(), tiny_config()
    short = replace(config, schedule=replace(config.schedule, correlation_decay=.99))
    training = TrainingConfig("ebd", batch_size=3, train_hidden=False)
    a = SourceTrainer(config, training, data, device=device)
    b = SourceTrainer(short, training, data, device=device)
    assert tree_hash(a.histories.state_dict()) == tree_hash(b.histories.state_dict())
    for _ in range(5):
        a.train_step()
        b.train_step()
    assert tree_hash(a.model.state_dict()) == tree_hash(b.model.state_dict())
    assert tree_hash(a.optimizer.state_dict()) == tree_hash(b.optimizer.state_dict())
    assert tree_hash(a.histories.state_dict()) != tree_hash(b.histories.state_dict())
    for x, y in zip(a.histories.layers, b.histories.layers):
        if x.covariance is not None:
            assert torch.equal(x.covariance, y.covariance)


def test_trainability_change_invalidates_proposal_and_untracked_trainer_policy():
    trainer = SourceTrainer(tiny_config(), TrainingConfig("ebd", batch_size=3), synthetic_data())
    _, ids = trainer.next_batch()
    x, y = trainer.data.batch(ids, partition="train", dtype=torch.float64)
    proposal = propose_local_update(trainer.model, trainer.histories, x, F.one_hot(y, 2).double())
    trainer.model.conv1.weight.requires_grad_(False)
    before = tree_hash(trainer.model.state_dict())
    with pytest.raises(ValueError, match="stale"):
        commit_local_update(trainer.model, trainer.optimizer, trainer.histories, proposal)
    with pytest.raises(ValueError, match="trainability"):
        trainer.snapshot()
    assert tree_hash(trainer.model.state_dict()) == before
    with pytest.raises(ValueError, match="boolean"):
        TrainingConfig("ebd", train_hidden=0)
