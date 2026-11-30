from dataclasses import replace

import pytest
import torch
from torch.nn import functional as F

from ebd_credit.histories import initialize_histories, initialization_contributions
from ebd_credit.history_calibration import calibrate_correlations
from ebd_credit.runtime import configure_device
from ebd_credit.state import capture_rng, load_checkpoint, save_checkpoint, tree_hash
from ebd_credit.training import SourceTrainer, TrainingConfig, replay_next_update
from test_ebd_data import synthetic_data
from test_ebd_training import tiny_config


DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"))]


@pytest.mark.parametrize("device", DEVICES)
def test_calibration_matches_independent_sample_outer_products_and_preserves_anchor(device):
    device = configure_device(device)
    trainer = SourceTrainer(tiny_config(), TrainingConfig("ebd", batch_size=3), synthetic_data(), device=device)
    trainer.train_step()  # Existing optimizer, histories and gradients must survive.
    trainer.model.eval()
    before = tree_hash(trainer.snapshot())
    gradients = tree_hash([p.grad for p in trainer.model.parameters()])
    ids = trainer.data.splits["train"][:5]  # An unequal final batch exposes incorrect averaging.
    correlations, record = calibrate_correlations(trainer.model, trainer.data, ids, batch_size=3)
    assert tree_hash(trainer.snapshot()) == before
    assert tree_hash([p.grad for p in trainer.model.parameters()]) == gradients
    with torch.no_grad():
        x, y = trainer.data.batch(ids, partition="train", device=device, dtype=torch.float64)
        logits, caches = trainer.model.forward_with_cache(x)
        error = logits - F.one_hot(y, 2).double()
        for actual, cache in zip(correlations, caches):
            expected = torch.stack([torch.outer(e, h.flatten()) for e, h in zip(error, cache.activity)]).mean(0).reshape_as(actual)
            torch.testing.assert_close(actual, expected, rtol=2e-13, atol=2e-15)
    assert record["examples"] == 5 and record["batches"] == 2
    assert record["optimizer_updates"] == record["history_commits"] == 0
    # Installing the result owns independent tensors; covariance stays native.
    trainer.model.config = replace(trainer.model.config, history_policy="calibrated")
    installed = initialize_histories(trainer.model, calibrated_correlations=correlations)
    assert installed.commits == 0 and installed.initial_retention == 1
    for h in installed.layers[3:]:
        expected = trainer.config.covariance_initial * torch.eye(len(h.covariance), device=device, dtype=torch.float64)
        assert torch.equal(h.covariance, expected)
    assert all(row["accumulated_data_norm"] == 0 for row in initialization_contributions(installed))
    saved = tree_hash(installed.state_dict())
    correlations[0].zero_()
    assert tree_hash(installed.state_dict()) == saved
    installed.layers[0].correlation.zero_()
    assert installed.layers[0].initial_correlation.count_nonzero() > 0


def test_calibration_rejects_held_out_duplicates_and_invalid_policy_without_mutation():
    trainer = SourceTrainer(tiny_config(), TrainingConfig("ebd", batch_size=3), synthetic_data())
    before = tree_hash(trainer.snapshot())
    for partition in ("development", "assessment"):
        with pytest.raises(ValueError, match="declared train"):
            calibrate_correlations(trainer.model, trainer.data, trainer.data.splits[partition])
    ids = trainer.data.splits["train"][:2]
    with pytest.raises(ValueError, match="unique"):
        calibrate_correlations(trainer.model, trainer.data, [ids[0], ids[0]])
    with pytest.raises(ValueError, match="batch size"):
        calibrate_correlations(trainer.model, trainer.data, ids, batch_size=0)
    assert tree_hash(trainer.snapshot()) == before
    with pytest.raises(ValueError, match="budget"):
        SourceTrainer(replace(tiny_config(), history_policy="calibrated"), TrainingConfig("ebd", batch_size=3), trainer.data)
    with pytest.raises(ValueError, match="budget"):
        SourceTrainer(tiny_config(), TrainingConfig("ebd", batch_size=3, calibration_per_class=2), trainer.data)


@pytest.mark.parametrize("device", DEVICES)
def test_calibrated_resume_does_not_recalibrate_and_rejects_corrupt_provenance(tmp_path, monkeypatch, device):
    device = configure_device(device)
    data = synthetic_data()
    trainer = SourceTrainer(replace(tiny_config(), history_policy="calibrated"),
                            TrainingConfig("ebd", batch_size=3, calibration_per_class=2, calibration_batch_size=3), data, device=device)
    for _ in range(7):
        trainer.train_step()
    path = tmp_path / "calibrated.pt"
    save_checkpoint(path, trainer.snapshot())
    state = load_checkpoint(path)
    before = tree_hash(state)
    def forbidden(*args, **kwargs):
        raise AssertionError("Resume recalibrated histories")
    monkeypatch.setattr("ebd_credit.training.calibrate_correlations", forbidden)
    assert replay_next_update(trainer, state)["passed"]
    assert tree_hash(state) == before
    expected = [trainer.train_step(), trainer.train_step()]
    branch = SourceTrainer.from_snapshot(state, data, device=device)
    assert [branch.train_step(), branch.train_step()] == expected
    assert tree_hash(branch.snapshot()) == tree_hash(trainer.snapshot())
    state["calibration"]["sample_ids"][0] = int(data.splits["development"][0])
    with pytest.raises(ValueError, match="declared train"):
        SourceTrainer.from_snapshot(state, data, device=device)
    state = load_checkpoint(path)
    state["histories"]["layers"][0]["initial_correlation"].add_(1)
    with pytest.raises(ValueError, match="provenance"):
        SourceTrainer.from_snapshot(state, data, device=device)


@pytest.mark.parametrize("device", DEVICES)
def test_head_only_is_invariant_to_random_zero_and_calibrated_correlations(device):
    device = configure_device(device)
    data = synthetic_data()
    expected_initial = expected_final = None
    for policy in ("native_random", "zero", "calibrated"):
        trainer = SourceTrainer(replace(tiny_config(), history_policy=policy), TrainingConfig(
            "ebd", batch_size=3, train_hidden=False, calibration_per_class=2 if policy == "calibrated" else 0), data, device=device)
        initial = tree_hash(dict(model=trainer.model.state_dict(), optimizer=trainer.optimizer.state_dict(), rng=capture_rng()))
        expected_initial = expected_initial or initial
        assert initial == expected_initial
        for _ in range(4):
            trainer.train_step()
        final = tree_hash(dict(model=trainer.model.state_dict(), optimizer=trainer.optimizer.state_dict(),
                               covariances=[h.covariance for h in trainer.histories.layers]))
        expected_final = expected_final or final
        assert final == expected_final
