"""Post-hoc, read-only activation-scale check on the initialization screen."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ebd_credit.cnn import EBDCNN, LAYER_NAMES
from ebd_credit.config import EBDConfig
from ebd_credit.data import ProtectedCIFAR, file_hash
from ebd_credit.runtime import configure_device
from ebd_credit.state import capture_rng, load_checkpoint, source_identity, tree_hash


ROOT = Path(__file__).resolve().parents[1]


@torch.no_grad()
def probe(runs_root, output, data_root, *, device="cuda"):
    if output.exists():
        raise FileExistsError(output)
    device = configure_device(device, convolution_backend="native")
    torch.set_num_threads(2)
    data = ProtectedCIFAR.official_train(data_root, "cifar100")
    records = []
    # Initial anchors are identical; all head-only models have identical outputs.
    contexts = (("random_hidden", 0), ("random_hidden", 100), ("zero_hidden", 100),
                ("calibrated_hidden", 100), ("random_head", 100))
    for condition, step in contexts:
        run = runs_root / f"ebd_source_cifar100_init_{condition}_s301"
        checkpoint = run / "checkpoints" / f"step_{step:06d}.pt"
        state = load_checkpoint(checkpoint)
        assert state["identity"]["source"] == source_identity() and state["identity"]["data"] == data.identity
        manifest = json.loads((run / "manifest.json").read_text())
        ids = manifest["development_probe_ids"]
        data.check_indices(ids, "development")
        with np.load(run / "predictions" / f"development_{step:06d}.npz", allow_pickle=False) as stored:
            assert ids == stored["sample_ids"].tolist()
            scores = stored["scores"].copy()
        model = EBDCNN(EBDConfig.from_dict(state["config"]), device=device)
        model.load_state_dict(state["model"])
        model.eval()
        before, rng_before = tree_hash(model.state_dict()), tree_hash(capture_rng())
        aggregates = [dict(count=0, sum_squared=0., zero_entries=0, all_zero_examples=0, maximum_absolute=0.) for _ in LAYER_NAMES]
        batch_size = 16
        for offset in range(0, len(ids), batch_size):
            x, _ = data.batch(ids[offset:offset + batch_size], partition="development", device=device, dtype=model.config.parameter_dtype)
            logits, caches = model.forward_with_cache(x)
            assert np.array_equal(logits.cpu().numpy(), scores[offset:offset + batch_size])
            for result, cache in zip(aggregates, caches):
                h = cache.activity.double()
                result["count"] += h.numel()
                result["sum_squared"] += h.square().sum().item()
                result["zero_entries"] += (h == 0).sum().item()
                result["all_zero_examples"] += (h.flatten(1) == 0).all(1).sum().item()
                result["maximum_absolute"] = max(result["maximum_absolute"], h.abs().max().item())
        assert tree_hash(model.state_dict()) == before and tree_hash(capture_rng()) == rng_before
        layers = {name: dict(**r, rms=(r["sum_squared"] / r["count"])**.5, zero_fraction=r["zero_entries"] / r["count"],
                             all_zero_example_fraction=r["all_zero_examples"] / len(ids)) for name, r in zip(LAYER_NAMES, aggregates)}
        records.append(dict(condition=condition, step=step, checkpoint_sha256=file_hash(checkpoint),
                            layers=layers, predictions_replay_exact=True, model_preserved=True, rng_preserved=True))
        print(json.dumps(dict(condition=condition, step=step, fc3=layers["fc3"], fc4=layers["fc4"])), flush=True)
        del state, model
    result = dict(passed=True, design="exploratory follow-up specified after observing initialization-screen results",
                  partition="development", sample_ids=ids, examples=len(ids), data_identity=data.identity,
                  records=records, no_optimizer_or_history_commits=True, assessment_evaluated=False, official_test_evaluated=False)
    output.mkdir(parents=True)
    (output / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    script = Path(__file__)
    (output / script.name).write_bytes(script.read_bytes())
    (output / "source_sha256.json").write_text(json.dumps({**source_identity(), "scripts/" + script.name: file_hash(script)}, indent=2) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-root", type=Path, default=ROOT / "runs")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    probe(args.runs_root, args.output, args.data_root, device=args.device)
