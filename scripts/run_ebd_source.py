"""Run a bounded source-training protocol; resume only into a fresh output directory."""

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import time

import numpy as np
import torch

from ebd_credit.config import EBDConfig
from ebd_credit.data import ProtectedCIFAR, file_hash, json_hash
from ebd_credit.histories import initialization_contributions
from ebd_credit.runtime import configure_device, synchronize
from ebd_credit.state import load_checkpoint, save_checkpoint, source_identity, tree_hash
from ebd_credit.training import SourceTrainer, TrainingConfig, replay_next_update

ROOT = Path(__file__).resolve().parents[1]


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def run(args):
    protocol = json.loads(args.protocol.read_text(encoding="utf-8"))
    if args.method not in protocol["methods"] or type(protocol["max_updates"]) is not int or protocol["max_updates"] < 1:
        raise ValueError("Invalid method or update budget")
    if args.output.exists():
        raise FileExistsError(f"Use a fresh output directory: {args.output}")
    device = configure_device(args.device, convolution_backend="native")
    torch.set_num_threads(protocol["threads"])
    data = ProtectedCIFAR.official_train(args.data_root, protocol["dataset"], download=args.download)
    config = EBDConfig.from_dict(protocol["model"])
    training = TrainingConfig(method=args.method, **protocol["training"])
    synchronize(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    initialization_start = time.perf_counter()
    if args.resume is None:
        trainer = SourceTrainer(config, training, data, device=device)
    else:
        trainer = SourceTrainer.from_snapshot(load_checkpoint(args.resume), data, device=device)
        if trainer.config != config or trainer.training != training:
            raise ValueError("Resume configuration differs from the resolved protocol")
    synchronize(device)
    initialization_seconds = time.perf_counter() - initialization_start
    initialization_peak = torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else None
    if trainer.step > protocol["max_updates"]:
        raise ValueError("Checkpoint is beyond the requested final step")
    args.output.mkdir(parents=True)
    (args.output / "predictions").mkdir()
    train_probe = data.fixed_probe("train", per_class=protocol["probe_per_class"], seed=protocol["train_probe_seed"])
    dev_probe = data.fixed_probe("development", per_class=protocol["probe_per_class"], seed=protocol["development_probe_seed"])
    write_json(args.output / "protocol.json", protocol)
    write_json(args.output / "split_manifest.json", {k: v.tolist() for k, v in data.splits.items()})
    write_json(args.output / "resolved_config.json", dict(model=config.to_dict(), training=asdict(training),
                                                         drop_last=True, epoch_batches=trainer.batches_per_epoch))
    if trainer.calibration is not None:
        write_json(args.output / "calibration.json", trainer.calibration)
    files = list(source_identity()) + [p.relative_to(ROOT).as_posix() for p in sorted((ROOT / "tests").glob("*.py"))]
    archive = []
    for relative in files:
        source, dest = ROOT / relative, args.output / "source" / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, dest)
        archive.append(dict(path=relative, sha256=file_hash(dest)))
    frozen_names = [name for name, p in trainer.model.named_parameters() if not p.requires_grad]
    frozen_hash = tree_hash({name: trainer.model.state_dict()[name] for name in frozen_names})
    manifest = dict(schema=1, status="running", created_utc=datetime.now(timezone.utc).isoformat(),
                    method=args.method, data_identity=data.identity, data_files=data.source_files,
                    protocol_sha256=json_hash(protocol), source_archive=archive,
                    model_configuration=config.to_dict(), training_configuration=asdict(training),
                    initial_parameter_sha256=tree_hash(trainer.model.state_dict()),
                    frozen_parameter_names=frozen_names, initial_frozen_parameter_sha256=frozen_hash,
                    frozen_history_policy="advance all EBD statistics; suppress frozen weight gradients with None" if args.method == "ebd" else "no EBD histories",
                    calibration=trainer.calibration, initialization_seconds=initialization_seconds,
                    max_initialization_peak_allocated_mib=initialization_peak,
                    calibration_executed_this_run=trainer.calibration is not None and args.resume is None,
                    start_step=trainer.step, final_step=trainer.step, history_commits=0 if trainer.histories is None else trainer.histories.commits,
                    resume_from=None if args.resume is None else dict(path=str(args.resume.resolve()), sha256=file_hash(args.resume)),
                    device=str(device), device_name=torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
                    torch=str(torch.__version__), cuda=torch.version.cuda, convolution_backend="native", tf32=False, amp=False,
                    train_probe_ids=train_probe.tolist(), development_probe_ids=dev_probe.tolist(),
                    checkpoints=[], replay_checks=[], assessment_evaluated=False, official_test_evaluated=False,
                    evaluation_scope="fixed stratified probes from train and development; not full partitions",
                    training_step_seconds=0., max_training_peak_allocated_mib=0., max_training_peak_reserved_mib=0.)
    write_json(args.output / "manifest.json", manifest)
    evaluations = []
    checkpoints = {trainer.step, protocol["max_updates"], *protocol["checkpoints"]}
    start = time.perf_counter()

    def record_anchor():
        if tree_hash({name: trainer.model.state_dict()[name] for name in frozen_names}) != frozen_hash:
            raise AssertionError("Frozen parameters changed since this run's initial anchor")
        path = args.output / "checkpoints" / f"step_{trainer.step:06d}.pt"
        metadata = save_checkpoint(path, trainer.snapshot())
        manifest["checkpoints"].append(dict(path=path.relative_to(args.output).as_posix(), **metadata))
        replay = replay_next_update(trainer, load_checkpoint(path))
        manifest["replay_checks"].append(replay)
        before = tree_hash(trainer.snapshot())
        for partition, ids in (("train", train_probe), ("development", dev_probe)):
            metrics, scores, labels = trainer.evaluate(partition=partition, indices=ids,
                                                       batch_size=protocol["evaluation_batch_size"], return_scores=True)
            prediction_path = args.output / "predictions" / f"{partition}_{trainer.step:06d}.npz"
            np.savez_compressed(prediction_path, scores=scores, labels=labels, sample_ids=ids)
            evaluations.append(metrics)
        if tree_hash(trainer.snapshot()) != before:
            raise AssertionError("Anchor evaluation altered learning state")
        manifest["final_step"] = trainer.step
        manifest["history_commits"] = 0 if trainer.histories is None else trainer.histories.commits
        if trainer.histories is not None:
            manifest["history_initialization_components"] = initialization_contributions(trainer.histories)
        write_json(args.output / "evaluation.json", evaluations)
        write_json(args.output / "manifest.json", manifest)
        latest = evaluations[-1]
        print(json.dumps(dict(method=args.method, step=trainer.step, development_mse=latest["mse"],
                              development_accuracy=latest["accuracy"], replay="exact")), flush=True)

    try:
        record_anchor()
        with (args.output / "training.jsonl").open("w", encoding="utf-8") as log:
            while trainer.step < protocol["max_updates"]:
                synchronize(device)
                if device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(device)
                step_start = time.perf_counter()
                record = trainer.train_step()
                synchronize(device)
                elapsed = time.perf_counter() - step_start
                record["instrumented_step_seconds"] = elapsed
                record["peak_allocated_mib"] = torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else None
                record["peak_reserved_mib"] = torch.cuda.max_memory_reserved(device) / 2**20 if device.type == "cuda" else None
                manifest["training_step_seconds"] += elapsed
                manifest["max_training_peak_allocated_mib"] = max(manifest["max_training_peak_allocated_mib"], record["peak_allocated_mib"] or 0)
                manifest["max_training_peak_reserved_mib"] = max(manifest["max_training_peak_reserved_mib"], record["peak_reserved_mib"] or 0)
                log.write(json.dumps(record, allow_nan=False) + "\n")
                log.flush()
                if trainer.step in checkpoints:
                    record_anchor()
                elif trainer.step % 25 == 0:
                    print(json.dumps(dict(method=args.method, step=trainer.step, batch_mse=record["mse_before_step"])), flush=True)
        manifest["status"] = "completed"
    except Exception as exc:
        manifest.update(status="failed", error=f"{type(exc).__name__}: {exc}", final_step=trainer.step)
        raise
    finally:
        manifest["wall_seconds_including_diagnostics"] = time.perf_counter() - start
        manifest["artifacts"] = [dict(path=p.relative_to(args.output).as_posix(), sha256=file_hash(p))
                                 for p in sorted(args.output.rglob("*")) if p.is_file()
                                 and "source" not in p.relative_to(args.output).parts and p.name != "manifest.json"]
        write_json(args.output / "manifest.json", manifest)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=ROOT / "configs/source/cifar100_m2_pilot.json")
    parser.add_argument("--method", choices=("bp", "ebd"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    result = run(args)
    print(json.dumps(dict(status=result["status"], step=result["final_step"], output=str(args.output)), indent=2))


if __name__ == "__main__":
    main()
