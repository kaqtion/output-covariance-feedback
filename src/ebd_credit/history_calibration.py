"""Training-only empirical error/activity moments at an unchanged CNN anchor."""

import time

import numpy as np
import torch
from torch.nn import functional as F

from .runtime import synchronize
from .state import capture_rng, restore_rng, tree_hash


@torch.no_grad()
def calibrate_correlations(model, data, indices, *, batch_size=16):
    """Return uncentered E[e h_k] in native pre-pooling activity coordinates.

    This is a sample-weighted empirical average, with no random gain, EMA,
    covariance calibration, optimizer step, gradient, or head fit. Inputs use
    the protected loader's unaugmented training preprocessing.
    """
    ids = np.asarray(indices)
    data.check_indices(ids, "train")
    if len(ids) == 0 or len(np.unique(ids)) != len(ids):
        raise ValueError("Calibration requires nonempty, unique training sample IDs")
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("Calibration batch size must be a positive integer")
    if model.config.cnn.num_classes != data.classes:
        raise ValueError("Calibration model/data class counts differ")
    device, dtype = model.conv1.weight.device, model.config.statistics_dtype
    rng, mode = capture_rng(), model.training
    model_hash = tree_hash(model.state_dict())
    before_versions = tuple((p._version, p.requires_grad) for p in model.parameters())
    synchronize(device)
    start = time.perf_counter()
    input_hashes = []
    sums = [torch.zeros(shape, device=device, dtype=dtype) for shape in model.history_shapes]
    try:
        model.eval()
        for offset in range(0, len(ids), batch_size):
            subset = ids[offset:offset + batch_size]
            x, y = data.batch(subset, partition="train", augment=False, device=device, dtype=model.config.parameter_dtype)
            input_hashes.append(tree_hash(dict(sample_ids=subset.tolist(), inputs=x, labels=y)))
            logits, caches = model.forward_with_cache(x)
            error = logits.to(dtype) - F.one_hot(y, data.classes).to(dtype)
            for accumulator, cache in zip(sums, caches):
                product = error.T @ cache.activity.to(dtype).flatten(1)
                accumulator.add_(product.reshape_as(accumulator))
        correlations = tuple(value.div_(len(ids)) for value in sums)
        if any(not torch.isfinite(value).all() for value in correlations):
            raise FloatingPointError("Non-finite empirical correlation")
        synchronize(device)
        elapsed = time.perf_counter() - start
    finally:
        model.train(mode)
        restore_rng(rng)
    if (tree_hash(model.state_dict()) != model_hash or
            tuple((p._version, p.requires_grad) for p in model.parameters()) != before_versions):
        raise AssertionError("Calibration changed the model anchor")
    record = dict(schema=1, kind="empirical_error_activity_correlation_only", partition="train",
                  sample_ids=ids.tolist(), examples=len(ids), batches=len(input_hashes), batch_size=batch_size,
                  data_identity=data.identity, anchor_parameter_sha256=model_hash,
                  input_batch_sha256=input_hashes, initial_correlations_sha256=tree_hash(list(correlations)),
                  correlation_norms=[value.norm().item() for value in correlations],
                  definition="sum_i (logits_i - one_hot(y_i)) outer activity_k_i / N; uncentered; pre-pooling",
                  covariance_policy="unchanged native covariance_initial * identity",
                  parameter_precision=str(model.config.parameter_dtype), statistics_precision=str(dtype),
                  augment=False, model_preserved=True, rng_preserved=True, optimizer_updates=0, history_commits=0,
                  elapsed_seconds_including_input_hashes=elapsed,
                  assessment_used=False, development_used=False, official_test_used=False)
    return correlations, record


def validate_calibration_record(record, model, histories, data, training):
    """Validate saved provenance without recomputing calibration on resume."""
    if histories is None or histories.policy != "calibrated":
        if record is not None:
            raise ValueError("Calibration provenance attached to an uncalibrated arm")
        return
    if not isinstance(record, dict) or record.get("kind") != "empirical_error_activity_correlation_only":
        raise ValueError("Missing or invalid calibration provenance")
    ids = data.fixed_probe("train", per_class=training.calibration_per_class, seed=training.calibration_seed)
    data.check_indices(record["sample_ids"], "train")
    if (record["sample_ids"] != ids.tolist() or record["data_identity"] != data.identity
            or record["examples"] != len(ids) or record["batch_size"] != training.calibration_batch_size
            or record["batches"] != (len(ids) + record["batch_size"] - 1) // record["batch_size"]
            or len(record["input_batch_sha256"]) != record["batches"]):
        raise ValueError("Calibration data/protocol identity differs")
    if (record["partition"] != "train" or record["augment"] or record["optimizer_updates"] != 0
            or record["history_commits"] != 0 or not record["model_preserved"] or not record["rng_preserved"]
            or any(record[key] for key in ("assessment_used", "development_used", "official_test_used"))):
        raise ValueError("Invalid calibration isolation/protected-data provenance")
    if tree_hash([h.initial_correlation for h in histories.layers]) != record["initial_correlations_sha256"]:
        raise ValueError("Saved calibrated initial correlations differ from their provenance")
