"""Report stopping-selected recipes and block-aware contrasts; optionally lock a fresh-seed confirmation."""

import argparse
from copy import deepcopy
import json
from pathlib import Path

from ebd_credit.data import file_hash
from ebd_credit.resnet_study import report, validate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--confirmation-output", type=Path)
    parser.add_argument("--target-seeds", nargs="+", type=int, default=[50, 51, 52])
    args = parser.parse_args()
    result = report(args.run)
    print(json.dumps(result, indent=2, allow_nan=False))
    if args.confirmation_output:
        protocol = json.loads((args.run / "protocol.json").read_text(encoding="utf-8"))
        if protocol["stage"] != "screen" or set(args.target_seeds) & set(protocol["target_seeds"]):
            raise ValueError("Lock confirmation from a screen onto target seeds not used in that screen")
        if not {"head", "bp", "ocf"}.issubset(result["selected_by_stopping"]):
            raise ValueError("Selection must include head, BP and OCF")
        selected = set(result["selected_by_stopping"].values())
        locked = deepcopy(protocol)
        locked.update(stage="confirmation", target_seeds=args.target_seeds,
                      arms=[a for a in protocol["arms"] if a["name"] in selected],
                      selection_provenance=dict(run=str(args.run.resolve()), protocol_sha256=file_hash(args.run / "protocol.json"),
                                                metric="mean_stopping_accuracy", scoring_used=False))
        validate(locked)
        with args.confirmation_output.open("x", encoding="utf-8") as handle:
            handle.write(json.dumps(locked, indent=2) + "\n")


if __name__ == "__main__":
    main()
