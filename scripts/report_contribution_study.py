"""Read and validate a completed contribution study's stopping-selected report."""

import argparse
import json
from pathlib import Path

from ebd_credit.contribution_study import report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    print(json.dumps(report(args.run), indent=2))


if __name__ == "__main__":
    main()
