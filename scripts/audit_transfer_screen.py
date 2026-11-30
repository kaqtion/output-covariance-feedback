"""Verify a transfer screen's code archive, backbone checkpoints, protected-data use and stored final metrics."""

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np

from ebd_credit.classification import classification_metrics
from ebd_credit.data import ProtectedCIFAR, file_hash, json_hash

ROOT = Path(__file__).resolve().parents[1]
KEYS = ("accuracy", "mse", "macro_f1", "macro_auc")


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def evaluation_split(run, protocol, manifest, data):
    """Evaluation IDs, labels, half slices, record partition name and the IDs no subset may use."""
    if "validation" not in protocol:
        development = data.splits["development"]
        return data.labels[development], None, "development", set()
    assert manifest["development_evaluated"] is False and manifest["evaluation_partition"] == "validation"
    spec = importlib.util.spec_from_file_location("archived_transfer_runner", run / "source/scripts/run_transfer_screen.py")
    archived = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(archived)
    validation = protocol["validation"]
    split = archived.validation_split(data, validation)
    assert load(run / "validation.json") == dict(seed=validation["seed"], per_class=validation["per_class"],
                                                   **{name: split[name].tolist() for name in ("stopping", "scoring")})
    train = set(data.splits["train"].tolist())
    for ids in split.values():
        assert set(ids.tolist()) <= train and len(set(ids.tolist())) == len(ids)
        assert np.bincount(data.labels[ids], minlength=10).tolist() == [validation["per_class"] // 2] * 10
    assert not set(split["stopping"].tolist()) & set(split["scoring"].tolist())
    ids, cut = np.concatenate([split["stopping"], split["scoring"]]), len(split["stopping"])
    return data.labels[ids], dict(stopping=slice(0, cut), scoring=slice(cut, None)), "validation", set(ids.tolist())


def audit(run, data_root, *, write=True):
    run = Path(run)
    manifest, protocol = load(run / "manifest.json"), load(run / "protocol.json")
    if manifest["status"] != "completed":
        raise ValueError("Screen did not complete")
    assert json_hash(protocol) == manifest["protocol_sha256"]
    assert not manifest["assessment_evaluated"] and not manifest["official_test_evaluated"]
    for relative, sha in manifest["code_sha256"].items():
        assert file_hash(run / "source" / relative) == sha, relative
    data = ProtectedCIFAR.official_train(data_root, "cifar10")
    assert data.identity == manifest["target_data_identity"]
    labels, halves, partition, excluded = evaluation_split(run, protocol, manifest, data)
    train = set(data.splits["train"].tolist())
    # Arms may stop at their own locked epoch (stage 2B); otherwise every arm runs the protocol's epochs.
    final_epochs = {arm["name"]: arm.get("epochs", protocol["epochs"]) for arm in protocol["arms"]}
    names = list(final_epochs)
    cells = records = recomputed = failed = 0
    for spec in protocol["backbones"]:
        backbone = load(run / "backbones" / f"{spec['name']}.json")
        assert file_hash(ROOT / backbone["checkpoint"]) == backbone["checkpoint_sha256"], spec["name"]
        assert backbone["step"] == spec["step"]
        for per_class in protocol["subset_per_class"]:
            for seed in protocol["target_seeds"]:
                cell = run / "cells" / f"{spec['name']}_pc{per_class}_t{seed}"
                anchor = load(cell / "anchor.json")
                ids = anchor["subset_ids"]
                assert len(ids) == len(set(ids)) == 10 * per_class and set(ids) <= train and not set(ids) & excluded
                assert np.bincount(data.labels[ids], minlength=10).tolist() == [per_class] * 10
                assert (cell / "alignment.json").exists() == spec.get("alignment", True)
                for name in spec.get("arms", names):
                    record = load(cell / f"{name}.json")
                    assert record["arm"]["name"] == name and record["cell"] == cell.name
                    records += 1
                    if record["status"] != "completed":
                        failed += 1
                        continue
                    final = final_epochs[name]
                    assert record["epochs_completed"] == final, (cell.name, name)
                    with np.load(cell / f"{name}_scores.npz", allow_pickle=False) as stored:
                        scores = stored["scores"]
                    metrics = classification_metrics(scores, labels)
                    for key in KEYS:
                        assert metrics[key] == record[f"final_{partition}"][key] == record["curve"][str(final)][key], (cell.name, name, key)
                    for half, part in (halves or {}).items():
                        half_metrics = classification_metrics(scores[part], labels[part])
                        for key in KEYS:
                            assert half_metrics[key] == record["curve"][str(final)]["halves"][half][key], (cell.name, name, half, key)
                    recomputed += 1
                cells += 1
    summary = dict(passed=True, cells=cells, arm_records=records, failed_arms=failed, recomputed_final_metrics=recomputed,
                   **({"final_epochs": final_epochs} if any("epochs" in arm for arm in protocol["arms"]) else {}),
                   code_files_verified=len(manifest["code_sha256"]), backbone_checkpoints_verified=len(protocol["backbones"]),
                   subsets_train_only_and_stratified=True,
                   **({"development_labels_from_protected_split": True} if halves is None else
                      {"validation_split_reproduced_and_excluded_from_subsets": True, "development_evaluated": False}),
                   assessment_evaluated=False, official_test_evaluated=False,
                   note=f"Recomputes stored final metrics from saved {partition} scores; does not rerun training.")
    if write:
        (run / "audit.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    args = parser.parse_args()
    print(json.dumps(audit(args.run, args.data_root), indent=2))
