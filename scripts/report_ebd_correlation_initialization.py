"""Audit and summarize the fixed random/zero/empirical initialization screen."""

import argparse
import json
from pathlib import Path

from audit_ebd_source import audit
from report_ebd_hidden_history import learning_hash, read_json, score_summary
from ebd_credit.data import file_hash, json_hash
from ebd_credit.state import load_checkpoint, tree_hash


ROOT = Path(__file__).resolve().parents[1]
LABELS = ("random", "zero", "calibrated")


def common_initial_hash(state):
    return tree_hash({key: state[key] for key in ("model", "optimizer", "rng", "step", "next_epoch", "next_batch_ids", "model_training")})


def report(runs_root, output, data_root, calibration_audit):
    if output.exists():
        raise FileExistsError(output)
    precision = read_json(calibration_audit)
    assert precision["passed"] and precision["model_preserved"]
    assert not any(precision[key] for key in ("assessment_used", "development_used", "official_test_used"))
    arms, baselines = {}, {}
    for suffix in ("hidden", "head"):
        legacy = runs_root / f"ebd_source_cifar100_hidden_{'on' if suffix == 'hidden' else 'off'}_native_s301"
        audit(legacy, data_root, write=False)
        old_initial = load_checkpoint(legacy / "checkpoints/step_000000.pt")
        old_final = load_checkpoint(legacy / "checkpoints/step_000100.pt")
        baselines[suffix] = dict(initial_hash=common_initial_hash(old_initial), final_hash=learning_hash(old_final),
                                initial_covariances=tree_hash([h["covariance"] for h in old_initial["histories"]["layers"]]),
                                manifest=read_json(legacy / "manifest.json"), protocol=read_json(legacy / "protocol.json"),
                                rows=[json.loads(line) for line in (legacy / "training.jsonl").read_text().splitlines()])
        del old_initial, old_final
    assert baselines["hidden"]["initial_hash"] == baselines["head"]["initial_hash"]
    for label in LABELS:
        for suffix in ("hidden", "head"):
            condition = f"init_{label}_{suffix}"
            run = runs_root / f"ebd_source_cifar100_{condition}_s301"
            audited = audit(run, data_root)
            manifest, protocol = read_json(run / "manifest.json"), read_json(run / "protocol.json")
            baseline = baselines[suffix]
            policy = "native_random" if label == "random" else label
            expected_training = {**baseline["protocol"]["training"], "calibration_per_class": 10 if label == "calibrated" else 0,
                                 "calibration_seed": 306, "calibration_batch_size": 16}
            assert protocol["training"] == expected_training
            assert protocol["model"] == {**baseline["protocol"]["model"], "history_policy": policy}
            assert {k: v for k, v in protocol.items() if k not in ("model", "training", "condition")} == {
                k: v for k, v in baseline["protocol"].items() if k not in ("model", "training", "condition")}
            rows = [json.loads(line) for line in (run / "training.jsonl").read_text().splitlines()]
            assert [r["batch_ids"] for r in rows] == [r["batch_ids"] for r in baseline["rows"]]
            for key in ("data_identity", "train_probe_ids", "development_probe_ids"):
                assert manifest[key] == baseline["manifest"][key]
            initial = load_checkpoint(run / "checkpoints/step_000000.pt")
            terminal = load_checkpoint(run / "checkpoints/step_000100.pt")
            assert common_initial_hash(initial) == baseline["initial_hash"]
            assert tree_hash([h["covariance"] for h in initial["histories"]["layers"]]) == baseline["initial_covariances"]
            assert initial["histories"]["commits"] == 0 and initial["histories"]["initial_retention"] == 1
            initial_correlations = [h["initial_correlation"] for h in initial["histories"]["layers"]]
            for h in initial["histories"]["layers"]:
                assert tree_hash(h["correlation"]) == tree_hash(h["initial_correlation"])
            if label == "random":
                assert learning_hash(terminal) == baseline["final_hash"]
            if label == "zero":
                assert all(h.count_nonzero().item() == 0 for h in initial_correlations)
            calibration = manifest["calibration"]
            overlap = None
            if label == "calibrated":
                assert tree_hash(initial_correlations) == precision["initial_correlations_sha256"]
                assert calibration["input_batch_sha256"] == precision["calibration_record"]["input_batch_sha256"]
                assert calibration["anchor_parameter_sha256"] == precision["calibration_record"]["anchor_parameter_sha256"]
                ids = set(calibration["sample_ids"])
                training_ids = {sample for row in rows for sample in row["batch_ids"]}
                overlap = dict(with_live_training=len(ids & training_ids), with_training_probe=len(ids & set(manifest["train_probe_ids"])),
                               with_development_probe=len(ids & set(manifest["development_probe_ids"])))
                assert overlap["with_development_probe"] == 0
            movement = {}
            for name in ("conv1", "conv2", "conv3", "fc3", "fc4"):
                before, after = initial["model"][name + ".weight"], terminal["model"][name + ".weight"]
                displacement = (after - before).norm().item()
                movement[name] = dict(net_displacement_norm=displacement, relative_net_displacement=displacement / before.norm().item(),
                                      sum_step_displacement_norms=sum(row["layer_norms"][name]["displacement_norm"] for row in rows),
                                      first_step=rows[0]["layer_norms"][name], final_step=rows[-1]["layer_norms"][name])
                if suffix == "head" and name != "fc4":
                    assert displacement == 0
            arms[condition] = dict(run=run.as_posix(), manifest_sha256=file_hash(run / "manifest.json"),
                protocol_sha256=json_hash(protocol), audit=audited, history_policy=policy, train_hidden=suffix == "hidden",
                initial_correlations_sha256=tree_hash(initial_correlations), initial_correlation_norms=[h.norm().item() for h in initial_correlations],
                calibration=calibration, calibration_overlap=overlap, movement=movement,
                final_model_sha256=tree_hash(terminal["model"]), final_optimizer_sha256=tree_hash(terminal["optimizer"]),
                final_covariances_sha256=tree_hash([h["covariance"] for h in terminal["histories"]["layers"]]),
                history_components=manifest["history_initialization_components"],
                retained_initial_coefficient=terminal["histories"]["initial_retention"],
                initial_development=score_summary(run, "development", 0), final_development=score_summary(run, "development", 100),
                final_train=score_summary(run, "train", 100), initialization_seconds=manifest["initialization_seconds"],
                max_initialization_peak_allocated_mib=manifest["max_initialization_peak_allocated_mib"],
                wall_seconds_including_diagnostics=manifest["wall_seconds_including_diagnostics"],
                training_step_seconds=manifest["training_step_seconds"], max_training_peak_allocated_mib=manifest["max_training_peak_allocated_mib"])
            del initial, terminal, initial_correlations
            print(json.dumps(dict(condition=condition, mse=arms[condition]["final_development"]["mse"],
                                  accuracy=arms[condition]["final_development"]["accuracy"], audit="passed")), flush=True)
    reference = arms["init_random_head"]
    for label in LABELS:
        head, hidden = arms[f"init_{label}_head"], arms[f"init_{label}_hidden"]
        for key in ("final_model_sha256", "final_optimizer_sha256", "final_covariances_sha256", "final_development", "final_train"):
            assert head[key] == reference[key], key
        assert head["initial_correlations_sha256"] == hidden["initial_correlations_sha256"]
    contrasts = []
    for label in LABELS:
        candidate = arms[f"init_{label}_hidden"]["final_development"]
        for comparator in ("init_random_hidden", f"init_{label}_head"):
            if comparator == f"init_{label}_hidden":
                continue
            control = arms[comparator]["final_development"]
            contrasts.append(dict(candidate=f"init_{label}_hidden", comparator=comparator,
                development_mse_improvement=control["mse"] - candidate["mse"], development_accuracy_change=candidate["accuracy"] - control["accuracy"]))
    result = dict(schema=1, passed=True, independent_source_seeds=1, seed=301, live_updates_per_arm=100, trajectories=6,
                  common_initial_model_optimizer_rng_covariance=True, shared_training_batches_and_probes=True,
                  head_only_negative_control_exact=True, native_baseline_continuity_exact=True,
                  calibration_reference_audit_sha256=file_hash(calibration_audit), calibration_reference_audit=precision,
                  arms=arms, contrasts=contrasts, assessment_evaluated=False, official_test_evaluated=False,
                  interpretation="Early source initialization diagnostic; calibration adds training information/compute; no transfer results.")
    output.mkdir(parents=True)
    (output / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for script in (Path(__file__), ROOT / "scripts/audit_ebd_source.py", ROOT / "scripts/report_ebd_hidden_history.py"):
        (output / script.name).write_bytes(script.read_bytes())
    (output / "report_code_sha256.json").write_text(json.dumps({p.name: file_hash(p) for p in output.glob("*.py")}, indent=2) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-root", type=Path, default=ROOT / "runs")
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--calibration-audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = report(args.runs_root, args.output, args.data_root, args.calibration_audit)
    print(json.dumps(dict(passed=result["passed"], contrasts=result["contrasts"]), indent=2))
