import os
from pathlib import Path

import torch

def pytest_configure(config):
    # Keep temporary test data inside the writable project, including in a sandbox.
    temp_root = Path(__file__).resolve().parents[1] / ".pytest-tmp"
    temp_root.mkdir(exist_ok=True)
    os.environ.setdefault("PYTEST_DEBUG_TEMPROOT", str(temp_root))
    torch.set_num_threads(2)
