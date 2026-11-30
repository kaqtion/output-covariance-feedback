import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from ebd_credit.cnn import EBDCNN
from ebd_credit.config import CNNConfig, EBDConfig
from ebd_credit.transfer import project_norm
from test_ebd_data import synthetic_data

ROOT = Path(__file__).resolve().parents[1]


def script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


runner = script("run_transfer_screen")
selection = script("select_ocf_stability")


def tiny():
    return EBDCNN(EBDConfig(cnn=CNNConfig(num_classes=2, channels=(2, 2, 2), hidden_width=4)))


def protocol(**changes):
    base = dict(target_dataset="cifar10", epochs=4, evaluation_epochs=[0, 2, 4], backbones=[dict(name="b")], ocf_decay=.99,
                arms=[dict(name="ocf", rule="ocf", learning_rate=1e-4, lr_schedule="cosine", hidden_weight_decay=0., norm_cap={"conv2": 1.})])
    base.update(changes)
    return base


def test_validation_split_is_stratified_disjoint_halves_of_the_training_partition():
    data = synthetic_data()
    split = runner.validation_split(data, dict(per_class=4, seed="v"))
    assert not set(split["stopping"].tolist()) & set(split["scoring"].tolist())
    for ids in split.values():
        assert set(ids.tolist()) <= set(data.splits["train"].tolist())
        assert np.bincount(data.labels[ids], minlength=2).tolist() == [2, 2]
    again = runner.validation_split(data, dict(per_class=4, seed="v"))
    assert all(np.array_equal(split[name], again[name]) for name in runner.HALVES)


def test_target_subset_matches_the_fixed_probe_and_avoids_the_validation_split():
    data = synthetic_data()
    reference = data.fixed_probe("train", per_class=2, seed=runner.private_seed("screen-subset", 7, 2))
    assert np.array_equal(runner.target_subset(data, 2, 7), reference)
    assert np.array_equal(runner.target_subset(data, 2, 7, np.asarray([], dtype=np.int64)), reference)
    split = runner.validation_split(data, dict(per_class=4, seed="v"))
    excluded = np.concatenate([split["stopping"], split["scoring"]])
    ids = runner.target_subset(data, 2, 7, excluded)
    assert not set(ids.tolist()) & set(excluded.tolist())
    assert np.bincount(data.labels[ids], minlength=2).tolist() == [2, 2]
    with pytest.raises(ValueError, match="outside the validation"):
        runner.target_subset(data, 3, 7, excluded)


def test_cosine_schedule_starts_at_the_base_rate_and_decays_monotonically():
    factors = [runner.lr_factor("cosine", step, 10) for step in range(10)]
    assert factors[0] == 1 and factors[5] == pytest.approx(.5) and factors[-1] > 0
    assert all(a > b for a, b in zip(factors, factors[1:]))
    assert runner.lr_factor("constant", 7, 10) == 1
    with pytest.raises(ValueError, match="schedule"):
        runner.lr_factor("step", 0, 10)


def test_hidden_weight_decay_override_matches_coupled_adam_and_removes_decay_only_steps():
    torch.manual_seed(31)
    reference, matched, undecayed = tiny(), tiny(), tiny()
    initial = {k: v.clone() for k, v in reference.state_dict().items()}
    for model in (matched, undecayed):
        model.load_state_dict(initial)
    config, lr = reference.config, 1e-3
    arms = (dict(learning_rate=lr), dict(learning_rate=lr, hidden_weight_decay=config.weight_decay), dict(learning_rate=lr, hidden_weight_decay=0.))
    for model, arm in zip((reference, matched, undecayed), arms):
        optimizer = runner.make_optimizer(model, arm, config)
        optimizer.zero_grad(set_to_none=True)
        for layer in model.layers:
            layer.weight.grad = torch.zeros_like(layer.weight)  # only the coupled decay term drives this step
        optimizer.step()
    for a, b in zip(reference.state_dict().values(), matched.state_dict().values()):
        assert torch.equal(a, b)
    for name in ("conv1", "conv2", "conv3", "fc3"):
        key = f"{name}.weight"
        assert torch.equal(undecayed.state_dict()[key], initial[key])
        assert (initial[key] - reference.state_dict()[key]).abs().mean() > .5 * lr  # Adam normalizes decay into ~lr steps
    assert torch.equal(undecayed.fc4.weight, reference.fc4.weight)


def test_zero_bias_network_is_positively_homogeneous_in_each_block():
    torch.manual_seed(33)
    model = tiny()
    x = torch.randn(5, 3, 32, 32, dtype=torch.float64)
    with torch.no_grad():
        before = model(x)
        model.conv2.weight.mul_(1.7)
        after = model(x)
    assert all(layer.bias.abs().max() == 0 for layer in model.layers)
    torch.testing.assert_close(after, 1.7 * before)
    assert torch.equal(after.argmax(1), before.argmax(1))


def test_norm_projection_caps_the_block_norm_and_keeps_its_direction():
    torch.manual_seed(34)
    model = tiny()
    anchors = {name: getattr(model, name).weight.detach().clone() for name in ("conv1", "conv2", "conv3", "fc3")}
    with torch.no_grad():
        model.conv1.weight.mul_(.5)
        model.conv2.weight.mul_(3.)
    inside, grown = model.conv1.weight.detach().clone(), model.conv2.weight.detach().clone()
    assert project_norm(model, anchors, {"conv1": 1., "conv2": 1.2}) == ["conv2"]
    assert torch.equal(model.conv1.weight, inside)
    torch.testing.assert_close(model.conv2.weight.norm(), 1.2 * anchors["conv2"].norm())
    torch.testing.assert_close(model.conv2.weight / model.conv2.weight.norm(), grown / grown.norm())
    with pytest.raises(ValueError, match="ratios"):
        project_norm(model, anchors, {"conv2": 0.})


def test_validate_accepts_stability_options_and_rejects_invalid_ones():
    runner.validate(protocol(validation=dict(per_class=500, seed="v"), health_diagnostics=True))
    invalid = [(dict(arms=[dict(name="e", rule="ebd_native", learning_rate=1e-4, lr_schedule="cosine")]), "apply only"),
               (dict(arms=[dict(name="o", rule="ocf", learning_rate=1e-4, lr_schedule="step")]), "constant or cosine"),
               (dict(arms=[dict(name="o", rule="ocf", learning_rate=1e-4, hidden_weight_decay=-1.)]), "nonnegative"),
               (dict(arms=[dict(name="h", rule="head", learning_rate=1e-4, hidden_weight_decay=0.)]), "head-only"),
               (dict(arms=[dict(name="h", rule="head", learning_rate=1e-4, norm_cap={"conv2": 1.})]), "head-only"),
               (dict(arms=[dict(name="o", rule="ocf", learning_rate=1e-4, norm_cap={"fc4": 1.})]), "norm_cap"),
               (dict(arms=[dict(name="o", rule="ocf", learning_rate=1e-4, norm_cap={"conv2": 0.})]), "norm_cap"),
               (dict(arms=[dict(name="o", rule="ocf", learning_rate=1e-4, norm_cap={"conv2": 1.}, frozen_layers=["conv2"])]), "norm_cap"),
               (dict(validation=dict(per_class=3, seed="v")), "even per_class"),
               (dict(validation=dict(per_class=4, seed="v", extra=1)), "even per_class"),
               (dict(health_diagnostics="yes"), "health_diagnostics")]
    for change, message in invalid:
        with pytest.raises(ValueError, match=message):
            runner.validate(protocol(**change))


def test_evaluation_entry_scores_each_validation_half_from_shared_scores():
    scores, labels = np.array([[2., 0.], [0., 1.], [1., 0.], [1., 0.]]), np.array([0, 1, 1, 0])
    metrics = runner.classification_metrics(scores, labels)
    entry = runner.evaluation_entry(metrics, scores, labels, dict(stopping=slice(0, 2), scoring=slice(2, None)))
    assert entry["accuracy"] == .75 and entry["halves"]["stopping"]["accuracy"] == 1 and entry["halves"]["scoring"]["accuracy"] == .5
    assert "halves" not in runner.evaluation_entry(metrics, scores, labels, None)


def test_health_reports_silent_units_and_weight_change():
    torch.manual_seed(32)
    model = tiny()
    anchors = [layer.weight.detach().clone() for layer in model.layers]
    inputs = torch.randn(6, 3, 32, 32)
    report = runner.health(model, anchors, inputs, torch.device("cpu"), 6)
    assert report["weights"]["fc3"]["norm_ratio"] == 1 and report["weights"]["conv2"]["relative_displacement"] == 0
    with torch.no_grad():
        model.fc3.weight.zero_()
    report = runner.health(model, anchors, inputs, torch.device("cpu"), 6)
    assert report["never_active_units"]["fc3"] == 1 and report["weights"]["fc3"]["rows_below_tenth_of_anchor"] == 1


def test_ocf_arm_keeps_conv2_under_its_norm_cap_with_a_cosine_schedule_and_validation_halves(tmp_path):
    data = synthetic_data()
    settings = dict(epochs=2, evaluation_epochs=[0, 1, 2], batch_size=4, hidden_coefficient=.1, ocf_decay=.99, weight_decay=1e-5,
                    readout_covariance_coefficient=2e-9, restore_correlation_decay=.99, activity_examples=4, health_diagnostics=True)
    arm = dict(name="ocf_capped", rule="ocf", learning_rate=1e-3, epochs=2, lr_schedule="cosine", norm_cap={"conv2": .9})
    torch.manual_seed(35)
    anchor_state = {k: v.clone() for k, v in EBDCNN(runner.target_config(settings, "ocf", 1e-3)).state_dict().items()}
    ids = data.splits["train"]
    inputs, labels = data.batch(ids, partition="train", dtype=torch.float32)
    x, y = data.batch(data.splits["development"], partition="development", dtype=torch.float32)
    evaluation = dict(x=x, y=y, labels=y.numpy(), halves=dict(stopping=slice(0, 2), scoring=slice(2, None)), partition="validation")
    record = runner.run_arm(arm, settings, anchor_state, data, ids, inputs, labels, evaluation, torch.device("cpu"), 3, tmp_path)
    assert record["status"] == "completed" and 1 <= record["norm_cap_projections"]["conv2"] <= 2 * len(ids) // 4
    assert record["health"]["2"]["weights"]["conv2"]["norm_ratio"] <= .9 + 1e-9
    assert set(record["curve"]["2"]["halves"]) == {"stopping", "scoring"}
    assert "final_validation" in record and "validation_activity" in record and (tmp_path / "ocf_capped_scores.npz").exists()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def test_selection_applies_the_failure_tolerance_and_minimum_gain_and_counts_failures_per_backbone(tmp_path):
    tolerance = tmp_path / "tolerance.json"
    write(tolerance, dict(failure_tolerance_points=2.))
    backbones, candidates = ["bp_s1", "bp_s2", "bp_s3"], ["ocf_a", "ocf_b", "ocf_c"]
    rule = dict(reference="head", candidates=candidates, stopping_epochs=[2, 4], max_failures=1, tie_points=.25, min_mean_gain_points=1.,
                failure_tolerance_points=2., failure_tolerance_source=dict(path=str(tolerance), sha256=hashlib.sha256(tolerance.read_bytes()).hexdigest()))
    settings = dict(backbones=[dict(name=b) for b in backbones], subset_per_class=[500], target_seeds=[1, 2, 3], epochs=4, evaluation_epochs=[0, 2, 4],
                    arms=[dict(name="head", epochs=2)] + [dict(name=c, epochs=4) for c in candidates], selection=rule)
    run = tmp_path / "run"
    write(run / "protocol.json", settings)
    write(run / "manifest.json", dict(status="completed", evaluation_partition="validation"))
    write(run / "audit.json", dict(passed=True))
    gains = {name: [value] * 9 for name, value in (("ocf_a", 5.), ("ocf_b", 3.), ("ocf_c", .5))}
    gains["ocf_a"][4], gains["ocf_a"][5] = -10., -1.5  # one failure on bp_s2 and one dip inside the tolerance
    gains["ocf_b"][0], gains["ocf_b"][8] = -3., -3.    # two failures: above the cap

    def record(accuracy, epochs):
        curve = {str(e): dict(accuracy=accuracy, halves=dict(stopping=dict(accuracy=accuracy), scoring=dict(accuracy=accuracy))) for e in range(0, epochs + 1, 2)}
        health = {e: dict(never_active_units=dict(conv2=0., conv3=0., fc3=.5), weights=dict(conv2=dict(norm_ratio=1.), fc3=dict(norm_ratio=.5))) for e in curve}
        return dict(status="completed", curve=curve, health=health)

    for i, cell in enumerate(f"{b}_pc500_t{s}" for b in backbones for s in (1, 2, 3)):
        write(run / "cells" / cell / "head.json", record(.5, 2))
        for name in candidates:
            write(run / "cells" / cell / f"{name}.json", record(.5 + gains[name][i] / 100, 4))
    result = selection.select(run)
    recipes = {(r["arm"], r["early_stopping"]): r for r in result["recipes"]}
    assert recipes["ocf_a", False]["failures"] == 1 and recipes["ocf_a", False]["failures_by_backbone"] == {"bp_s1": 0, "bp_s2": 1, "bp_s3": 0}
    assert recipes["ocf_b", False]["ineligible_because"] == ["failures above the cap"]
    assert recipes["ocf_c", False]["failures"] == 0 and recipes["ocf_c", False]["ineligible_because"] == ["mean gain below the minimum"]
    assert result["selected"]["arm"] == "ocf_a" and not result["selected"]["early_stopping"] and result["selected"]["gain_is_selection_biased"]
    with pytest.raises(FileExistsError):
        selection.select(run)
    rule["failure_tolerance_source"]["sha256"] = "0" * 64
    write(run / "protocol.json", settings)
    with pytest.raises(ValueError, match="tolerance"):
        selection.select(run, write=False)
