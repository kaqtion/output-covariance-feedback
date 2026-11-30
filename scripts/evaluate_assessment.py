"""F: evaluate every locked checkpoint once on its target's protected assessment partition.

Requires a lock record from ``lock_recipes.py``. The access is logged (append-only) before any data is read, and a
second run under the same lock is refused. Writes ``assessment_results.json`` and ``.md`` into ``--output``.
"""

import argparse
import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ebd_credit.assessment import unlock_assessment, verify_lock  # noqa: E402
from ebd_credit.classification import classification_metrics  # noqa: E402
from ebd_credit.cnn import EBDCNN  # noqa: E402
from ebd_credit.config import EBDConfig  # noqa: E402
from ebd_credit.data import target_training_data  # noqa: E402
from ebd_credit.runtime import configure_device  # noqa: E402
from ebd_credit.state import load_checkpoint  # noqa: E402

LOG = ROOT / "runs/assessment_access_log.jsonl"


@torch.no_grad()
def scores(model, x, device, batch=250):
    dtype = model.config.parameter_dtype
    return torch.cat([model(x[s:s + batch].to(device, dtype)).double().cpu() for s in range(0, len(x), batch)]).numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--purpose", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--log", type=Path, default=LOG)
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    if args.output.exists():
        raise FileExistsError("Use a fresh output directory")
    lock = verify_lock(args.lock, ROOT)
    device = configure_device(args.device)  # the runner's numerics: IEEE float32 (no TF32), native convolutions
    results = []
    for target in sorted({e["target_dataset"] for e in lock["entries"]}):
        data = target_training_data(args.data_root, target)
        x, y = unlock_assessment(data, args.lock, args.log, root=ROOT, purpose=args.purpose)
        for entry in (e for e in lock["entries"] if e["target_dataset"] == target):
            path = Path(entry["checkpoint"])
            state = load_checkpoint(path if path.is_absolute() else ROOT / path)
            model = EBDCNN(EBDConfig.from_dict(state["config"]), device=device)
            model.load_state_dict({k: v.to(device) for k, v in state["model"].items()})
            metrics = classification_metrics(scores(model.eval(), x, device), y.numpy())
            results.append(dict(entry, assessment={k: metrics[k] for k in ("examples", "accuracy", "macro_precision", "macro_recall",
                                                                         "macro_f1", "macro_auc")}))
    args.output.mkdir(parents=True)
    (args.output / "assessment_results.json").write_text(json.dumps(dict(lock=args.lock.as_posix(), results=results), indent=2) + "\n",
                                                        encoding="utf-8")
    lines = ["# Held-out assessment results (evaluated once, after locking)", "",
             "| Target | Backbone | Method | Scoring acc. | Assessment acc. | Macro P | Macro R | Macro F1 | Macro AUC |",
             "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for r in results:
        a = r["assessment"]
        lines.append(f"| {r['target_dataset']} | {r['backbone']} | {r['method']} | {100 * r['scoring_accuracy']:.2f} | {100 * a['accuracy']:.2f} | "
                     f"{100 * a['macro_precision']:.2f} | {100 * a['macro_recall']:.2f} | {100 * a['macro_f1']:.2f} | {100 * a['macro_auc']:.2f} |")
    (args.output / "assessment_results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
