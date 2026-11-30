from copy import deepcopy
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from ebd_credit.analysis_checkpoints import AnalysisCheckpoints
from ebd_credit.data import json_hash
from ebd_credit.resnet import CIFARResNet, ResNetConfig, ResNetOCF, assign_ocf_gradients, task_loss
from ebd_credit.representation_probes import linear_cka, ridge_probe
from ebd_credit.resnet_study import (blocked_contrast, report, train_epoch, transfer_optimizer,
                                     validate, validation_split, target_subset, write_json)
from ebd_credit.state import cpu_tree, load_checkpoint, tree_hash
from test_ebd_data import synthetic_data

ROOT = Path(__file__).resolve().parents[1]


def tiny():
    torch.manual_seed(18)
    model = CIFARResNet(ResNetConfig(depth=8, width=2, num_classes=3))
    model.transfer_mode("ocf")
    return model


def test_resnet_topology_forward_parity_and_no_remote_local_gradients():
    model = CIFARResNet(ResNetConfig()).eval()
    assert len(model.sites()) == 19
    assert sum(isinstance(m, torch.nn.Conv2d) for m in model.modules()) == 19
    x = torch.randn(2, 3, 32, 32)
    logits, activations, features = model.forward_with_sites(x)
    local_logits, local, local_features = model.forward_with_sites(x, local=True)
    torch.testing.assert_close(logits, local_logits, rtol=0, atol=0)
    torch.testing.assert_close(features, local_features, rtol=0, atol=0)
    assert features.shape == (2, 64) and local[-1].shape == (2, 64, 8, 8)
    # Explicitly test the residual path as well as the sequential path.
    remote = torch.autograd.grad(local[2].sum(), tuple(model.stem.parameters()), allow_unused=True)
    assert all(g is None for g in remote)
    remote = torch.autograd.grad(local_logits.sum(), tuple(model.stem.parameters()), allow_unused=True)
    assert all(g is None for g in remote)
    full = torch.autograd.grad(activations[2].sum(), model.stem.conv.weight)[0]
    assert full.abs().sum() > 0


def test_ocf_moments_match_full_dataset_covariance_and_calibration_is_readonly():
    model, x = tiny(), torch.randn(7, 3, 32, 32)
    before, rng = tree_hash(model.state_dict()), torch.get_rng_state().clone()
    feedback = ResNetOCF.calibrate(model, x, decay=1., batch_size=3)
    assert before == tree_hash(model.state_dict()) and torch.equal(rng, torch.get_rng_state())
    logits, activities, _ = model.forward_with_sites(x)
    for moment, mean, activity in zip(feedback.moments, feedback.activity_means, activities):
        z, h = logits.detach().double(), activity.detach().double().flatten(1)
        expected = (z - z.mean(0)).T @ (h - h.mean(0)) / len(x)
        torch.testing.assert_close(moment - torch.outer(feedback.output_mean, mean), expected, atol=2e-7, rtol=2e-5)


@pytest.mark.parametrize("loss", ["mse", "cross_entropy"])
def test_local_ocf_gradients_match_site_surrogates_and_exact_head(loss):
    model, x, labels = tiny(), torch.randn(4, 3, 32, 32), torch.tensor([0, 1, 2, 0])
    feedback = ResNetOCF.calibrate(model, x, decay=1., batch_size=4)
    logits, activities, _ = model.forward_with_sites(x, local=True)
    targets = torch.nn.functional.one_hot(labels, 3)
    error = (logits.softmax(1) if loss == "cross_entropy" else logits) - targets
    signals = feedback.signals(error)
    expected = []
    for (_, site), activity, signal in zip(model.sites(), activities, signals):
        surrogate = (activity * (.1 * signal / len(x)).to(activity.dtype)).sum()
        expected.extend(torch.autograd.grad(surrogate, tuple(site.parameters()), retain_graph=True))
    head = torch.autograd.grad(task_loss(logits, labels, loss), tuple(model.head.parameters()), retain_graph=True)
    assign_ocf_gradients(model, logits, activities, labels, feedback, coefficient=.1, loss=loss)
    actual = [p.grad for _, site in model.sites() for p in site.parameters()]
    for a, b in zip(actual, expected):
        torch.testing.assert_close(a, b, rtol=2e-5, atol=2e-7)
    for parameter, expected_head in zip(model.head.parameters(), head):
        torch.testing.assert_close(parameter.grad, expected_head, rtol=0, atol=0)


@pytest.mark.parametrize("rule", ["head", "bp", "ocf"])
def test_transfer_freezes_bn_buffers_and_head_only_preserves_entire_trunk(rule):
    model, x, y = tiny(), torch.randn(8, 3, 32, 32), torch.tensor([0, 1, 2, 0, 1, 2, 0, 1])
    original = cpu_tree(model.state_dict())
    optimizer = transfer_optimizer(model, body_rate=1e-3, head_rate=2e-3, weight_decay=0., rule=rule)
    feedback = ResNetOCF.calibrate(model, x, decay=.99, batch_size=4) if rule == "ocf" else None
    train_epoch(model, optimizer, x, y, epoch=1, seed=4, batch_size=4, rule=rule, loss="mse", feedback=feedback)
    for name, value in model.state_dict().items():
        if "running_" in name or "num_batches_tracked" in name or (rule == "head" and not name.startswith("head.")):
            torch.testing.assert_close(value, original[name], rtol=0, atol=0)
    assert not torch.equal(model.head.weight, original["head.weight"])
    if rule != "head":
        assert not torch.equal(model.stem.conv.weight, original["stem.conv.weight"])


def test_checkpoints_keep_earliest_best_and_restore_exact_predictions(tmp_path):
    model, x = tiny(), torch.randn(2, 3, 32, 32)
    initial = model(x).detach()
    writer = AnalysisCheckpoints(tmp_path, model, family="cifar_resnet", config=model.config.to_dict(), context={})
    with torch.no_grad():
        model.head.bias.add_(1.)
    selected = model(x).detach()
    writer.consider(model, epoch=1, step=5, stopping_accuracy=.5)
    with torch.no_grad():
        model.head.bias.add_(2.)
    writer.consider(model, epoch=2, step=10, stopping_accuracy=.5)
    records = writer.finish(model, epoch=2, step=10)
    assert records["selected"]["epoch"] == 1
    for role, expected in (("initial", initial), ("selected", selected), ("final", model(x).detach())):
        checkpoint = load_checkpoint(tmp_path / f"{role}.pt")
        restored = CIFARResNet(ResNetConfig(**checkpoint["config"])).eval()
        restored.load_state_dict(checkpoint["model"])
        torch.testing.assert_close(restored(x), expected, rtol=0, atol=0)
        assert checkpoint["kind"] == "analysis_only"


def test_blocked_interval_uses_three_targets_not_nine_cells():
    differences = [[.44, 1.32, 2.42], [1.22, .74, 1.26], [.90, .98, .98]]
    rows = [dict(source=f"s{i}", target=j, difference=value) for i, values in enumerate(differences) for j, value in enumerate(values)]
    result = blocked_contrast(rows)
    assert result["mean"] == pytest.approx(1.14)
    assert result["interval95"] == pytest.approx([.22884845, 2.05115155])
    assert result["target_blocks"] == 3 and result["positive_cells"] == 9
    with pytest.raises(ValueError, match="complete"):
        blocked_contrast(rows[:-1])


def test_protocols_reject_ambiguous_rules_and_protected_data_stays_out():
    source = json.loads((ROOT / "configs/resnet/source_bp_s1.json").read_text())
    transfer = json.loads((ROOT / "configs/resnet/transfer_screen.json").read_text())
    validate(source)
    validate(transfer)
    with pytest.raises(ValueError, match="residual EBD"):
        validate(dict(source, method="ebd"))
    with pytest.raises(ValueError, match="BatchNorm|BN"):
        validate(dict(transfer, batch_norm="train"))
    broken = deepcopy(transfer)
    broken["arms"][0]["name"] = "../escape"
    with pytest.raises(ValueError, match="Names"):
        validate(broken)
    data = synthetic_data()
    halves = validation_split(data, dict(per_class=2, seed="test"))
    excluded = np.concatenate(list(halves.values()))
    ids = target_subset(data, 2, 43, excluded)
    assert not set(ids) & set(excluded)
    assert not set(np.r_[ids, excluded]) & set(np.r_[data.splits["development"], data.splits["assessment"]])


def test_synthetic_end_to_end_source_transfer_and_checkpoint_scoring(tmp_path):
    spec = importlib.util.spec_from_file_location("resnet_runner", ROOT / "scripts/run_resnet_study.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.smoke(tmp_path / "smoke", torch.device("cpu"))
    run = tmp_path / "smoke/transfer_run"
    result = report(run)
    assert set(result["selected_by_stopping"]) == {"head", "bp", "ocf"}
    assert result["ocf_minus_bp"]["target_blocks"] == 1
    assert result["ocf_minus_bp"]["interval95"] is None
    cell = next((run / "cells").iterdir())
    anchor_hashes = []
    for arm in ("head", "bp", "ocf"):
        record = json.loads((cell / arm / "result.json").read_text())
        anchor_hashes.append(record["anchor_sha256"])
        checkpoint = load_checkpoint(cell / arm / "checkpoints/selected.pt")
        predictions = np.load(cell / arm / "selected_scores.npz")
        assert int(predictions["epoch"]) == checkpoint["epoch"] == record["selected_epoch"]
        cut = int(predictions["stopping_count"])
        scoring = float(np.mean(predictions["scores"][cut:].argmax(1) == predictions["labels"][cut:]))
        assert scoring == pytest.approx(record["curve"][str(checkpoint["epoch"])]["halves"]["scoring"]["accuracy"])
    assert len(set(anchor_hashes)) == 1
    probe_spec = importlib.util.spec_from_file_location("resnet_probe", ROOT / "scripts/probe_resnet_study.py")
    probe_module = importlib.util.module_from_spec(probe_spec)
    probe_spec.loader.exec_module(probe_module)
    probes = probe_module.analyze(run, cell.name, module.synthetic(10), torch.device("cpu"))
    assert probes["results"]["head"]["final"]["train_pooled_linear_cka_to_anchor"] == pytest.approx(1.)


def test_ridge_selection_never_uses_scoring_labels_and_cka_handles_scale():
    generator = torch.Generator().manual_seed(23)
    train = torch.randn(30, 5, generator=generator, dtype=torch.float64)
    validation = torch.randn(20, 5, generator=generator, dtype=torch.float64)
    labels = (train[:, 0] > 0).long()
    val_labels = (validation[:, 0] > 0).long()
    first = ridge_probe(train, labels, validation, val_labels, stopping_count=10, classes=2)
    flipped = val_labels.clone()
    flipped[10:] = 1 - flipped[10:]
    second = ridge_probe(train, labels, validation, flipped, stopping_count=10, classes=2)
    assert first["strength"] == second["strength"] and first["selection_curve"] == second["selection_curve"]
    assert first["scoring_accuracy"] == pytest.approx(1 - second["scoring_accuracy"])
    assert linear_cka(train, 3 * train + 2) == pytest.approx(1.)
    assert linear_cka(train, torch.ones_like(train)) is None


def test_report_selects_stopping_only_and_excludes_an_entire_failed_recipe(tmp_path):
    protocol = json.loads((ROOT / "configs/resnet/transfer_screen.json").read_text())
    protocol["target_seeds"] = [50, 51, 52]
    protocol["arms"] = [dict(name=name, rule=rule, body_learning_rate=rate) for name, rule, rate in
                        (("head", "head", .001), ("bp_low", "bp", .0001), ("bp_high", "bp", .001), ("ocf", "ocf", .001))]
    source = protocol["backbones"][0]["name"]
    cells = [f"{source}_pc500_t{s}" for s in protocol["target_seeds"]]
    checksum = json_hash(protocol)
    write_json(tmp_path / "protocol.json", protocol)
    write_json(tmp_path / "manifest.json", dict(status="completed", protocol_sha256=checksum, cells=cells))
    # Best stopping BP is deliberately worse on scoring, to catch accidental scoring-based selection.
    scores = {"head": (.6, .4), "bp_low": (.8, .4), "bp_high": (.7, .9), "ocf": (.81, .5)}
    for seed, cell in zip(protocol["target_seeds"], cells):
        for arm in protocol["arms"]:
            stopping, scoring = scores[arm["name"]]
            record = dict(status="completed", arm=arm, selected_epoch=2,
                          context=dict(backbone=source, target_seed=seed, protocol_sha256=checksum),
                          curve={"0": {}, "2": dict(halves=dict(stopping=dict(accuracy=stopping), scoring=dict(accuracy=scoring)))})
            write_json(tmp_path / "cells" / cell / arm["name"] / "result.json", record)
    result = report(tmp_path)
    assert result["selected_by_stopping"]["bp"] == "bp_low"
    assert result["ocf_minus_bp"]["mean"] == pytest.approx(10.)
    path = tmp_path / "cells" / cells[1] / "bp_low/result.json"
    failed = json.loads(path.read_text())
    failed["status"] = "failed_nonfinite"
    write_json(path, failed)
    result = report(tmp_path)
    assert result["selected_by_stopping"]["bp"] == "bp_high"
    assert result["arms"]["bp_low"]["status"] == "excluded_nonfinite"
    assert result["failed_cells_by_arm"] == {"bp_low": [cells[1]]}
