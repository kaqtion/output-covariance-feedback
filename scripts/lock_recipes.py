"""Lock the selected recipes: write a lock record of every selected checkpoint (with file hashes) and its sidecar.

Inputs are ``e2b_summary.json`` files (CIFAR-10 and SVHN). The lock refuses to overwrite an existing record. After
locking, ``evaluate_assessment.py`` may read each target's protected assessment partition once.
"""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ebd_credit.assessment import lock_digest  # noqa: E402
from ebd_credit.data import file_hash  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summaries", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True, help="lock record path, e.g. configs/lock/lock_YYYYMMDD.json")
    parser.add_argument("--note", default="")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("A lock record is never overwritten")
    entries = []
    for summary_path in args.summaries:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        for backbone, methods in summary["selections"].items():
            for method, row in methods.items():
                path = Path(row["checkpoint"])
                full = path if path.is_absolute() else ROOT / path
                entries.append(dict(summary=summary_path.as_posix(), target_dataset=row["target_dataset"], backbone=backbone, method=method,
                                    arm=row["arm"], epoch=row["epoch"], scoring_accuracy=row["scoring"], checkpoint=path.as_posix(),
                                    checkpoint_sha256=file_hash(full)))
    lock = dict(schema=1, locked_utc=datetime.now(timezone.utc).isoformat(), note=args.note,
                summaries={p.as_posix(): file_hash(p) for p in args.summaries}, entries=entries)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(lock, indent=2) + "\n", encoding="utf-8")
    args.output.with_suffix(args.output.suffix + ".sha256").write_text(lock_digest(args.output) + "\n", encoding="utf-8")
    print(f"Locked {len(entries)} checkpoints -> {args.output}")


if __name__ == "__main__":
    main()
