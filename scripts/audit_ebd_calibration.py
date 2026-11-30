"""Reconstruct real-data empirical correlations using a separate accumulation route."""

import argparse
import json
from pathlib import Path
import time

import torch
from torch.nn import functional as F

from ebd_credit.cnn import EBDCNN, LAYER_NAMES
from ebd_credit.config import EBDConfig
from ebd_credit.data import ProtectedCIFAR, file_hash
from ebd_credit.runtime import configure_device, synchronize
from ebd_credit.state import load_checkpoint, source_identity, tree_hash


ROOT = Path(__file__).resolve().parents[1]


@torch.no_grad()
def audit_calibration(run, output, data_root, *, device="cuda", batch_size=7):
    if output.exists():
        raise FileExistsError(output)
    device = configure_device(device, convolution_backend="native")
    torch.set_num_threads(2)
    manifest = json.loads((run / "manifest.json").read_text())
    if manifest["status"] != "completed" or manifest["calibration"] is None:
        raise ValueError("Require a completed calibrated source run")
    state = load_checkpoint(run / "checkpoints/step_000000.pt")
    assert state["identity"]["source"] == source_identity()
    config = EBDConfig.from_dict(state["config"])
    data = ProtectedCIFAR.official_train(data_root, manifest["data_identity"]["dataset"])
    record = state["calibration"]
    ids = record["sample_ids"]
    data.check_indices(ids, "train")
    assert record["data_identity"] == data.identity
    assert tree_hash(state["model"]) == record["anchor_parameter_sha256"]
    # Reconstruct the exact inputs independently on CPU in their saved grouping.
    input_hashes = []
    for offset in range(0, len(ids), record["batch_size"]):
        subset = ids[offset:offset + record["batch_size"]]
        x, y = data.batch(subset, partition="train", device="cpu", dtype=config.parameter_dtype)
        input_hashes.append(tree_hash(dict(sample_ids=subset, inputs=x, labels=y)))
    assert input_hashes == record["input_batch_sha256"]
    model = EBDCNN(config, device=device)
    model.load_state_dict(state["model"])
    model.eval()
    before = tree_hash(model.state_dict())
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    synchronize(device)
    start = time.perf_counter()
    reference = [torch.zeros(shape, device=device, dtype=torch.float64) for shape in model.history_shapes]
    for offset in range(0, len(ids), batch_size):
        subset = ids[offset:offset + batch_size]
        x, y = data.batch(subset, partition="train", device=device, dtype=config.parameter_dtype)
        logits, caches = model.forward_with_cache(x)
        error = logits.double() - F.one_hot(y, data.classes).double()
        for acc, cache in zip(reference, caches):
            # Unlike the implementation's flattened sums / N, accumulate
            # independently contracted batch means with sample-count weights.
            mean = torch.einsum("bq,b...->q...", error, cache.activity.double()) / len(subset)
            acc.add_(mean * (len(subset) / len(ids)))
    synchronize(device)
    elapsed = time.perf_counter() - start
    comparisons = []
    for name, expected, h in zip(LAYER_NAMES, reference, state["histories"]["layers"]):
        actual = h["initial_correlation"].to(device)
        assert torch.equal(h["initial_correlation"], h["correlation"])
        difference = actual - expected
        norm = expected.norm().item()
        relative = difference.norm().item() / norm if norm else 0. if difference.count_nonzero() == 0 else float("inf")
        torch.testing.assert_close(actual, expected, rtol=1e-11, atol=1e-13)
        assert relative <= 1e-11
        comparisons.append(dict(layer=name, relative_norm_error=relative, max_absolute_error=difference.abs().max().item(),
                                reference_norm=norm))
    assert tree_hash(model.state_dict()) == before
    result = dict(passed=True, source_run=run.as_posix(), checkpoint_sha256=file_hash(run / "checkpoints/step_000000.pt"),
                  calibration_record=record, examples=len(ids), reference_batch_size=batch_size,
                  reference_method="einsum batch means weighted by sample counts; altered batch size",
                  reconstructed_input_batches=len(input_hashes), comparisons=comparisons,
                  initial_correlations_sha256=tree_hash([h["initial_correlation"] for h in state["histories"]["layers"]]),
                  model_preserved=True, optimizer_updates=0, history_commits=0,
                  reference_seconds=elapsed, peak_allocated_mib=torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else None,
                  assessment_used=False, development_used=False, official_test_used=False)
    output.mkdir(parents=True)
    (output / "audit.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    script = Path(__file__)
    (output / script.name).write_bytes(script.read_bytes())
    (output / "source_sha256.json").write_text(json.dumps({**source_identity(), "scripts/" + script.name: file_hash(script)}, indent=2) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    result = audit_calibration(args.run, args.output, args.data_root, device=args.device)
    print(json.dumps({k: result[k] for k in ("passed", "examples", "reference_batch_size", "comparisons", "reference_seconds")}, indent=2))
