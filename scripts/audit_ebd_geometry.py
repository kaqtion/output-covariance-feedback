"""Check archived source/artifact hashes and dense-matrix/CSV consistency."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import torch


def audit(root):
    root = Path(root)
    manifest = json.loads((root/"manifest.json").read_text(encoding="utf-8"))
    if manifest["status"] != "complete":
        raise ValueError("Run is incomplete")
    for item in manifest["source"]:
        if hashlib.sha256((root/"source"/item["path"]).read_bytes()).hexdigest() != item["sha256"]:
            raise ValueError(f"Archived source hash mismatch: {item['path']}")
    for name, expected in manifest["artifacts"].items():
        if hashlib.sha256((root/name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Artifact hash mismatch: {name}")
    with (root/"geometry.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    expected_keys = {(s, a) for s in manifest["seeds"] for a in manifest["alphas"]}
    keys = [(int(r["seed"]), float(r["alpha"])) for r in rows]
    if set(keys) != expected_keys or len(keys) != len(expected_keys) or len(keys) != manifest["records"]:
        raise ValueError("Record coverage mismatch")
    for seed in manifest["seeds"]:
        saved = torch.load(root/f"seed_{seed}.pt", weights_only=True, map_location="cpu")
        j0, j1 = saved["matrices"]["j_local"], saved["matrices"]["j_exact"]
        for row in [r for r in rows if int(r["seed"]) == seed]:
            alpha = float(row["alpha"])
            j = j0+alpha*(j1-j0)
            a = .5*(j-j.T)
            for key, value in [("jacobian_norm", j.norm()), ("antisymmetric_norm", a.norm())]:
                torch.testing.assert_close(value, value.new_tensor(float(row[key])), rtol=1e-12, atol=1e-14)
    result = {"passed":True, "records":len(rows), "archived_source_hashes_passed":True,
              "artifact_hashes_passed":True, "matrix_csv_consistency_passed":True,
              "manifest_sha256":hashlib.sha256((root/"manifest.json").read_bytes()).hexdigest(),
              "audit_script_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "scope":"Integrity and stored-matrix consistency; not native CNN or training validation"}
    (root/"audit.json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    audit(parser.parse_args().run)
