"""Apply the declared reading of the KP validity check (docs/KP_VALIDITY_CHECK_20261123.md) and write kp_reading.json.

Exit status 0 = pass (KP enters E2b), 3 = fail (KP is replaced by local losses).
"""

import json
from pathlib import Path
import sys


def selected(record):
    """(stopping, scoring, epoch) at the stopping-selected evaluated epoch >= 2, or None for a failed arm."""
    if record["status"] != "completed":
        return None
    best = None
    for epoch, entry in record["curve"].items():
        if int(epoch) < 2:
            continue
        key = (entry["halves"]["stopping"]["accuracy"], -int(epoch))
        if best is None or key > best[0]:
            best = (key, entry["halves"]["stopping"]["accuracy"], entry["halves"]["scoring"]["accuracy"], int(epoch))
    return best[1:]


def main():
    run = Path(sys.argv[1])
    cell = next((run / "cells").iterdir())
    arms = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in cell.glob("*.json") if p.stem != "anchor"}
    rows = {name: selected(r) for name, r in arms.items()}
    head = rows["head_1e-4"]
    kp_arms = {n: r for n, r in rows.items() if n.startswith("dkp_") and r is not None}
    best_kp = max(kp_arms, key=lambda n: (kp_arms[n][0], -kp_arms[n][2])) if kp_arms else None
    passed = best_kp is not None and kp_arms[best_kp][1] >= head[1] + .03
    reading = dict(protocol="docs/KP_VALIDITY_CHECK_20261123.md", head_scoring=head[1], selected_kp=best_kp,
                   kp_scoring=kp_arms[best_kp][1] if best_kp else None, threshold=head[1] + .03, passed=passed,
                   arms={n: dict(stopping=r[0], scoring=r[1], epoch=r[2]) if r else "failed" for n, r in rows.items()})
    (run / "kp_reading.json").write_text(json.dumps(reading, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(reading, indent=2))
    sys.exit(0 if passed else 3)


if __name__ == "__main__":
    main()
