"""Audit the matched source controls and reproduce their descriptive comparisons."""

import argparse
import json
from pathlib import Path

import numpy as np

from audit_ebd_source import audit
from ebd_credit.data import file_hash, json_hash
from ebd_credit.state import load_checkpoint, tree_hash


ROOT = Path(__file__).resolve().parents[1]
CONDITIONS = ("hidden_on_native", "hidden_off_native", "hidden_on_short", "hidden_off_short")
LEARNING_KEYS = ("model", "optimizer", "histories", "rng", "step", "next_epoch", "next_batch_ids", "model_training")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def learning_hash(state):
    return tree_hash({key: state[key] for key in LEARNING_KEYS})


def score_summary(run, partition, step):
    evaluation = next(row for row in read_json(run / "evaluation.json") if row["partition"] == partition and row["step"] == step)
    with np.load(run / "predictions" / f"{partition}_{step:06d}.npz", allow_pickle=False) as data:
        scores, labels = data["scores"], data["labels"]
        correct = float(scores[np.arange(len(labels)), labels].mean())
        energy = float(np.square(scores).mean())
        constant = 1. / scores.shape[1]
        decomposition = energy - 2 * correct / scores.shape[1] + constant
        assert np.isclose(decomposition, evaluation["mse"], rtol=1e-13, atol=1e-16)
        counts = np.bincount(scores.argmax(1), minlength=scores.shape[1])
        return dict(**{key: evaluation[key] for key in ("mse", "accuracy", "macro_precision", "macro_recall", "macro_f1", "macro_auc")},
                    predicted_classes=int(np.count_nonzero(counts)), prediction_counts=counts.tolist(),
                    mean_squared_output=energy, mean_correct_class_output=correct, zero_output_mse=constant,
                    mse_reconstructed=decomposition, scores_sha256=tree_hash(scores.tolist()))


def report(runs_root, output, data_root):
    if output.exists():
        raise FileExistsError(f"Use a fresh report directory: {output}")
    legacy = runs_root / "ebd_source_cifar100_readout_ratio_s301"
    legacy_audit = audit(legacy, data_root, write=False)
    old_initial = load_checkpoint(legacy / "checkpoints/step_000000.pt")
    initial_hash = learning_hash(old_initial)
    old_config = old_initial["config"]
    old_training = {**{k: v for k, v in old_initial["training"].items() if k != "method"}, "train_hidden": True}
    del old_initial
    old_final = load_checkpoint(legacy / "checkpoints/step_000100.pt")
    old_final_hash = learning_hash(old_final)
    del old_final
    old_protocol = read_json(legacy / "protocol.json")
    old_manifest = read_json(legacy / "manifest.json")
    expected_ids = [row["batch_ids"] for row in map(json.loads, (legacy / "training.jsonl").read_text().splitlines())]
    arms = {}
    for condition in CONDITIONS:
        run = runs_root / f"ebd_source_cifar100_{condition}_s301"
        audited = audit(run, data_root)
        manifest, protocol = read_json(run / "manifest.json"), read_json(run / "protocol.json")
        hidden = condition.startswith("hidden_on")
        decay = .99 if condition.endswith("short") else .99999
        assert protocol["training"] == {**old_training, "train_hidden": hidden}
        expected_config = {**old_config, "schedule": {**old_config["schedule"], "correlation_decay": decay}}
        assert json_hash(protocol["model"]) == json_hash(expected_config)
        assert {k: v for k, v in protocol.items() if k not in ("model", "training", "condition")} == {
            k: v for k, v in old_protocol.items() if k not in ("model", "training", "condition")}
        rows = [json.loads(line) for line in (run / "training.jsonl").read_text().splitlines()]
        assert [row["batch_ids"] for row in rows] == expected_ids
        for key in ("data_identity", "train_probe_ids", "development_probe_ids"):
            assert manifest[key] == old_manifest[key]
        initial = load_checkpoint(run / "checkpoints/step_000000.pt")
        terminal = load_checkpoint(run / "checkpoints/step_000100.pt")
        assert learning_hash(initial) == initial_hash
        retention = 1.
        for row in rows:
            assert row["coefficients"]["correlation_decay"] == decay
            assert row["coefficients"]["covariance_decay"] == .99999
            retention *= decay
        assert terminal["histories"]["initial_retention"] == retention
        movement = {}
        for name in ("conv1", "conv2", "conv3", "fc3", "fc4"):
            start, finish = initial["model"][name + ".weight"], terminal["model"][name + ".weight"]
            displacement = (finish - start).norm().item()
            values = [row["layer_norms"][name]["displacement_norm"] for row in rows]
            movement[name] = dict(net_displacement_norm=displacement, relative_net_displacement=displacement / start.norm().item(),
                                  sum_step_displacement_norms=sum(values), max_step_displacement_norm=max(values),
                                  first_step=rows[0]["layer_norms"][name], final_step=rows[-1]["layer_norms"][name])
            if not hidden and name != "fc4":
                assert displacement == 0 and max(values) == 0
        arms[condition] = dict(run=run.as_posix(), manifest_sha256=file_hash(run / "manifest.json"),
                               protocol_sha256=json_hash(protocol), audit=audited, train_hidden=hidden,
                               correlation_decay=decay, initial_learning_state_sha256=initial_hash,
                               final_learning_state_sha256=learning_hash(terminal),
                               final_model_sha256=tree_hash(terminal["model"]), final_optimizer_sha256=tree_hash(terminal["optimizer"]),
                               final_covariances_sha256=tree_hash([h["covariance"] for h in terminal["histories"]["layers"]]),
                               final_histories_sha256=tree_hash(terminal["histories"]),
                               retained_initial_coefficient=terminal["histories"]["initial_retention"],
                               history_components=manifest["history_initialization_components"], movement=movement,
                               initial_development=score_summary(run, "development", 0),
                               final_development=score_summary(run, "development", 100), final_train=score_summary(run, "train", 100),
                               wall_seconds_including_diagnostics=manifest["wall_seconds_including_diagnostics"],
                               training_step_seconds=manifest["training_step_seconds"],
                               max_training_peak_allocated_mib=manifest["max_training_peak_allocated_mib"])
        del initial, terminal
        print(json.dumps(dict(condition=condition, mse=arms[condition]["final_development"]["mse"],
                              accuracy=arms[condition]["final_development"]["accuracy"], audit="passed")), flush=True)
    a, b = arms["hidden_off_native"], arms["hidden_off_short"]
    for key in ("final_model_sha256", "final_optimizer_sha256", "final_covariances_sha256", "final_development", "final_train"):
        assert a[key] == b[key], key
    assert a["final_histories_sha256"] != b["final_histories_sha256"]
    assert arms["hidden_on_native"]["final_learning_state_sha256"] == old_final_hash
    contrasts = []
    for candidate, comparator in (("hidden_on_native", "hidden_off_native"), ("hidden_on_short", "hidden_on_native"),
                                   ("hidden_on_short", "hidden_off_short")):
        cand, comp = arms[candidate]["final_development"], arms[comparator]["final_development"]
        contrasts.append(dict(candidate=candidate, comparator=comparator,
                              development_mse_improvement=comp["mse"] - cand["mse"],
                              development_accuracy_change=cand["accuracy"] - comp["accuracy"]))
    result = dict(schema=1, passed=True, independent_source_seeds=1, seed=301, live_updates_per_arm=100,
                  shared_initial_learning_state=True, shared_all_training_batches=True, shared_probes=True,
                  head_only_negative_control_exact=True, hidden_native_matches_previous_ratio_run_exactly=True,
                  legacy_audit=legacy_audit, legacy_manifest_sha256=file_hash(legacy / "manifest.json"),
                  arms=arms, contrasts=contrasts, assessment_evaluated=False, official_test_evaluated=False,
                  interpretation="Descriptive early source trajectories, not transfer or useful-feature confirmation.")
    output.mkdir(parents=True)
    (output / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for script in (Path(__file__), ROOT / "scripts/audit_ebd_source.py"):
        (output / script.name).write_bytes(script.read_bytes())
    (output / "report_code_sha256.json").write_text(json.dumps({p.name: file_hash(p) for p in sorted(output.glob("*.py"))}, indent=2) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-root", type=Path, default=ROOT / "runs")
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = report(args.runs_root, args.output, args.data_root)
    print(json.dumps(dict(passed=result["passed"], contrasts=result["contrasts"]), indent=2))
