"""Run the declared BP source, then the ResNet transfer screen, then its report.

The launch folder is exclusive. Protocols are copied before launch; code changes
between stages stop the queue. A failed stage never starts its dependents.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--launch-dir", type=Path, required=True)
    args = parser.parse_args()
    launch = args.launch_dir.resolve()
    source_output = ROOT / "runs/resnet20_cifar100_bp_s1"
    transfer_output = ROOT / "runs/resnet20_transfer_screen"
    for path in (launch, source_output, transfer_output):
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite existing launch or run: {path}")
    launch.mkdir(parents=True)
    for name, relative in (("source", "configs/resnet/source_bp_s1.json"),
                           ("transfer", "configs/resnet/transfer_screen.json")):
        shutil.copy2(ROOT / relative, launch / f"{name}_protocol.json")
    paths = sorted((ROOT / "src/ebd_credit").glob("*.py"))
    paths += [ROOT / "scripts" / name for name in
              ("run_resnet_study.py", "report_resnet_study.py", "run_resnet_pilot_queue.py")]
    code = {str(path.relative_to(ROOT)): digest(path) for path in paths}
    commands = [
        ("source", [sys.executable, "-u", "scripts/run_resnet_study.py", "--protocol",
                    str(launch / "source_protocol.json"), "--device", "cuda", "--output", str(source_output)]),
        ("transfer", [sys.executable, "-u", "scripts/run_resnet_study.py", "--protocol",
                      str(launch / "transfer_protocol.json"), "--device", "cuda", "--output", str(transfer_output)]),
        ("report", [sys.executable, "-u", "scripts/report_resnet_study.py", str(transfer_output)]),
    ]
    status = dict(pid=os.getpid(), created_utc=datetime.now(timezone.utc).isoformat(), status="running",
                  stage=None, stages=[], commands=dict(commands), code_sha256=code,
                  source_protocol_sha256=digest(launch / "source_protocol.json"),
                  transfer_protocol_sha256=digest(launch / "transfer_protocol.json"),
                  assessment_used=False, auto_confirmation=False)

    def save():
        status["updated_utc"] = datetime.now(timezone.utc).isoformat()
        temp = launch / "status.json.part"
        temp.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
        temp.replace(launch / "status.json")

    try:
        for name, command in commands:
            if any(digest(path) != code[str(path.relative_to(ROOT))] for path in paths):
                raise RuntimeError("Code changed after queue launch; refusing to mix study implementations")
            for protocol_name in ("source", "transfer"):
                if digest(launch / f"{protocol_name}_protocol.json") != status[f"{protocol_name}_protocol_sha256"]:
                    raise RuntimeError("A copied launch protocol changed")
            status["stage"] = name
            save()
            with (launch / f"{name}.log").open("xb") as log:
                child = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
                status["child_pid"] = child.pid
                save()
                code_returned = child.wait()
            status["stages"].append(dict(stage=name, returncode=code_returned))
            if code_returned:
                raise RuntimeError(f"{name} exited with code {code_returned}; see {launch / (name + '.log')}")
        status.update(status="completed", stage="completed", child_pid=None)
    except BaseException as error:
        status.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        save()


if __name__ == "__main__":
    main()
