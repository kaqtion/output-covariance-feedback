"""Record a synthetic M1 native-CNN parity check and a mixed-precision probe."""

import argparse
from dataclasses import replace
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import shutil
import time

import torch
from torch.nn import functional as F

from ebd_credit.cnn import EBDCNN, LAYER_NAMES
from ebd_credit.config import EBDConfig
from ebd_credit.histories import initialize_histories, initialization_contributions
from ebd_credit.local_update import commit_local_update, make_optimizer, propose_local_update
from ebd_credit.runtime import configure_device, synchronize
from ebd_credit.validation import validate_native_cnn

ROOT = Path(__file__).resolve().parents[1]


def relative_error(actual, reference):
    denominator = reference.double().norm().item()
    return None if denominator == 0 else (actual.double() - reference.double()).norm().item() / denominator


def mixed_precision_probe(device, seed):
    """Two isolated steps from shared anchors; not a training stability test."""
    full_config = EBDConfig()
    torch.manual_seed(seed)
    full = EBDCNN(full_config, device)
    torch.manual_seed(seed)
    mixed = EBDCNN(replace(full_config, precision="float32_stats64"), device)
    torch.manual_seed(seed + 1)
    full_histories = initialize_histories(full)
    mixed_histories = full_histories.clone()
    full_optimizer, mixed_optimizer = make_optimizer(full), make_optimizer(mixed)
    generator = torch.Generator(device=device).manual_seed(seed + 2)
    # Exactly shared float32 input values; isolate arithmetic from input casting.
    inputs = torch.randn(2, 3, 32, 32, dtype=torch.float32, device=device, generator=generator)
    targets = F.one_hot(torch.tensor([0, 1], device=device), 10)
    full_proposal = propose_local_update(full, full_histories, inputs.double(), targets)
    mixed_proposal = propose_local_update(mixed, mixed_histories, inputs, targets)
    anchors = [layer.weight.detach().clone() for layer in full.layers]
    full_histories = commit_local_update(full, full_optimizer, full_histories, full_proposal)
    mixed_histories = commit_local_update(mixed, mixed_optimizer, mixed_histories, mixed_proposal)
    records = []
    for i, name in enumerate(LAYER_NAMES):
        a, b = mixed_proposal.gradients[i].double(), full_proposal.gradients[i]
        records.append(dict(layer=name, gradient_relative_error=relative_error(a, b),
                            gradient_cosine=F.cosine_similarity(a.flatten(), b.flatten(), dim=0, eps=1e-30).item(),
                            displacement_relative_error=relative_error(mixed.layers[i].weight.double() - anchors[i],
                                                                       full.layers[i].weight - anchors[i]),
                            history_relative_error=relative_error(mixed_histories.layers[i].correlation,
                                                                  full_histories.layers[i].correlation)))
    return dict(seed=seed, batch_size=2, steps_per_precision=1, records=records,
                float64_history_contributions=initialization_contributions(full_histories),
                interpretation="Single-anchor sensitivity only; float64 remains the M2 pilot default.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=211)
    args = parser.parse_args()
    # Never overwrite earlier evidence.
    if args.output.exists():
        raise FileExistsError(args.output)
    device = configure_device(args.device)
    if device.type != "cuda":
        raise ValueError("Native reference requires CUDA")
    torch.set_num_threads(2)
    args.output.mkdir(parents=True)
    sources = [ROOT / "pyproject.toml", Path(__file__).resolve()]
    for folder in ("src/ebd_credit", "tests", "references/ebd_feedforward"):
        sources += sorted(p for p in (ROOT / folder).rglob("*") if p.is_file() and "__pycache__" not in p.parts)
    archive = []
    for source in sources:
        relative = source.relative_to(ROOT)
        dest = args.output / "source" / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, dest)
        archive.append(dict(path=relative.as_posix(), sha256=hashlib.sha256(dest.read_bytes()).hexdigest()))
    synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    native = validate_native_cnn(device=device, seed=args.seed)
    synchronize(device)
    native_seconds = time.perf_counter() - start
    native_peak = torch.cuda.max_memory_allocated(device) / 2**20
    (args.output / "native_parity.json").write_text(json.dumps(native, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    mixed = mixed_precision_probe(device, args.seed)
    synchronize(device)
    mixed_seconds = time.perf_counter() - start
    mixed_peak = torch.cuda.max_memory_allocated(device) / 2**20
    (args.output / "precision_probe.json").write_text(json.dumps(mixed, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    manifest = dict(status="passed", created_utc=datetime.now(timezone.utc).isoformat(),
                    python=platform.python_version(), torch=torch.__version__, cuda=torch.version.cuda,
                    device=str(device), device_name=torch.cuda.get_device_name(device),
                    convolution_backend="native", tf32=False, amp=False,
                    native_runtime_seconds=native_seconds, native_peak_allocated_mib=native_peak,
                    mixed_runtime_seconds=mixed_seconds, mixed_peak_allocated_mib=mixed_peak,
                    source_archive=archive, synthetic_only=True, assessment_evaluated=False, official_test_evaluated=False)
    manifest["artifacts"] = [dict(path=name, sha256=hashlib.sha256((args.output / name).read_bytes()).hexdigest())
                             for name in ("native_parity.json", "precision_probe.json")]
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(dict(output=str(args.output), native_passed=native["passed"],
                          native_max_relative_difference=native["max_relative_norm_difference"],
                          native_runtime_seconds=native_seconds, native_peak_allocated_mib=native_peak,
                          precision_probe=mixed["records"]), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
