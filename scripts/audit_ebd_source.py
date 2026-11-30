"""Verify a source run's code/data/checkpoints and recompute its classification tables."""

import argparse
import json
from pathlib import Path

import numpy as np

from ebd_credit.classification import classification_metrics
from ebd_credit.data import ProtectedCIFAR, epoch_order, file_hash, json_hash, validate_splits
from ebd_credit.histories import Histories
from ebd_credit.history_calibration import validate_calibration_record
from ebd_credit.state import load_checkpoint, tree_hash
from ebd_credit.training import TrainingConfig


def audit(run, data_root, *, write=True):
    run = Path(run)
    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    protocol = json.loads((run / "protocol.json").read_text(encoding="utf-8"))
    if manifest["status"] != "completed":
        raise ValueError("Run did not complete")
    assert not manifest["assessment_evaluated"] and not manifest["official_test_evaluated"]
    assert json_hash(protocol) == manifest["protocol_sha256"]
    for item in manifest["source_archive"]:
        path = (run / "source" / item["path"]).resolve()
        assert path.is_relative_to((run / "source").resolve())
        assert file_hash(path) == item["sha256"], item["path"]
    for item in manifest["artifacts"]:
        path = (run / item["path"]).resolve()
        assert path.is_relative_to(run.resolve())
        assert file_hash(path) == item["sha256"], item["path"]
    data = ProtectedCIFAR.official_train(data_root, protocol["dataset"])
    assert data.identity == manifest["data_identity"]
    splits = json.loads((run / "split_manifest.json").read_text(encoding="utf-8"))
    validate_splits(splits, len(data.labels))
    assert json_hash(splits) == data.split_sha256
    calibrated = manifest["method"] == "ebd" and manifest["model_configuration"]["history_policy"] == "calibrated"
    if calibrated:
        assert manifest["calibration"] == json.loads((run / "calibration.json").read_text(encoding="utf-8"))
        assert manifest["calibration_executed_this_run"] == (manifest["resume_from"] is None)
    records = [json.loads(line) for line in (run / "training.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [v["step"] for v in records] == list(range(manifest["start_step"] + 1, protocol["max_updates"] + 1))
    batch = protocol["training"]["batch_size"]
    per_epoch = len(splits["train"]) // batch
    orders = {}
    for row in records:
        epoch, offset = divmod(row["step"] - 1, per_epoch)
        if epoch not in orders:
            orders[epoch] = epoch_order(splits["train"], seed=protocol["training"]["order_seed"], epoch=epoch)
        expected = orders[epoch][offset * batch:(offset + 1) * batch]
        assert row["epoch"] == epoch and row["batch_ids"] == expected.tolist()
        data.check_indices(row["batch_ids"], "train")
        assert np.isfinite(row["mse_before_step"])
        assert row["history_commits"] == (row["step"] if manifest["method"] == "ebd" else 0)
        if "frozen_parameter_names" in manifest:
            for name, values in row["layer_norms"].items():
                applied = name == "fc4" or manifest["training_configuration"]["train_hidden"]
                assert values["gradient_applied"] == applied
                assert np.isfinite(values["displacement_norm"]) and values["displacement_norm"] >= 0
                if not applied:
                    assert values["displacement_norm"] == 0
    evaluations = json.loads((run / "evaluation.json").read_text(encoding="utf-8"))
    for evaluation in evaluations:
        partition, step = evaluation["partition"], evaluation["step"]
        with np.load(run / "predictions" / f"{partition}_{step:06d}.npz", allow_pickle=False) as prediction:
            ids, scores, labels = prediction["sample_ids"], prediction["scores"], prediction["labels"]
            data.check_indices(ids, partition)
            assert np.array_equal(labels, data.labels[ids])
            assert ids.tolist() == evaluation["sample_ids"]
            assert ids.tolist() == manifest["train_probe_ids" if partition == "train" else "development_probe_ids"]
            computed = classification_metrics(scores, labels)
            assert all(evaluation[key] == value for key, value in computed.items())
    source_hashes = {item["path"]: item["sha256"] for item in manifest["source_archive"]}
    frozen_optimizer_hash = None
    for item in manifest["checkpoints"]:
        path = run / item["path"]
        assert file_hash(path) == item["sha256"]
        state = load_checkpoint(path)
        assert state["step"] == item["step"]
        assert state["identity"]["data"] == data.identity
        assert all(source_hashes[k] == v for k, v in state["identity"]["source"].items())
        assert json_hash(state["config"]) == json_hash(manifest["model_configuration"])
        assert json_hash(state["training"]) == json_hash(manifest["training_configuration"])
        assert not state["assessment_evaluated"] and not state["official_test_evaluated"]
        if state["schema"] == 2:
            assert state["calibration"] == manifest["calibration"]
            histories = None if state["histories"] is None else Histories.from_state_dict(state["histories"])
            validate_calibration_record(state["calibration"], None, histories, data, TrainingConfig(**state["training"]))
            if calibrated and state["step"] == 0:
                assert state["calibration"]["anchor_parameter_sha256"] == tree_hash(state["model"])
            del histories
        if "frozen_parameter_names" in manifest:
            frozen = manifest["frozen_parameter_names"]
            expected = [name for name in state["model"] if name.endswith("bias") or
                        (not state["training"]["train_hidden"] and not name.startswith("fc4."))]
            assert frozen == expected
            assert tree_hash({name: state["model"][name] for name in frozen}) == manifest["initial_frozen_parameter_sha256"]
            parameter_ids = [p for group in state["optimizer"]["param_groups"] for p in group["params"]]
            assert len(parameter_ids) == len(state["model"])
            optimizer_ids = dict(zip(state["model"], parameter_ids))
            current_hash = tree_hash({name: state["optimizer"]["state"].get(optimizer_ids[name]) for name in frozen})
            if frozen_optimizer_hash is None:
                frozen_optimizer_hash = current_hash
            assert current_hash == frozen_optimizer_hash
        del state
    assert all(row["passed"] and row["parent_preserved"] for row in manifest["replay_checks"])
    assert len(manifest["replay_checks"]) == len(manifest["checkpoints"])
    assert manifest["final_step"] == protocol["max_updates"]
    summary = dict(passed=True, live_updates=len(records), checkpoint_count=len(manifest["checkpoints"]),
                   recorded_exact_replay_checks=len(manifest["replay_checks"]), recomputed_evaluations=len(evaluations),
                   source_files_verified=len(source_hashes), artifact_hashes_verified=len(manifest["artifacts"]),
                   data_identity_verified=True, training_development_separation=True,
                   frozen_parameters_and_optimizer_checked="frozen_parameter_names" in manifest,
                   calibration_provenance_checked=calibrated,
                   assessment_evaluated=False, official_test_evaluated=False,
                   note="Recomputes stored metrics and validates checkpoint hashes/state; saved next-step replay results are checked, not rerun here.")
    if write:
        (run / "audit.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--data-root", type=Path, default=Path(__file__).resolve().parents[1] / "data")
    args = parser.parse_args()
    print(json.dumps(audit(args.run, args.data_root), indent=2))
