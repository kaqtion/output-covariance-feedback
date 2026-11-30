"""Complete replay state, content hashes and non-overwriting checkpoint files."""

import hashlib
import json
from pathlib import Path
import random

import numpy as np
import torch


def cpu_tree(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {k: cpu_tree(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return type(value)(cpu_tree(v) for v in value)
    return value


def tree_hash(value):
    digest = hashlib.sha256()

    def update(item):
        if isinstance(item, torch.Tensor):
            tensor = item.detach().cpu().contiguous()
            digest.update(f"tensor:{tensor.dtype}:{tuple(tensor.shape)}:".encode())
            digest.update(tensor.numpy().tobytes())
        elif isinstance(item, dict):
            digest.update(b"dict:")
            for key in sorted(item, key=lambda x: (type(x).__name__, str(x))):
                update(key)
                update(item[key])
        elif isinstance(item, (tuple, list)):
            digest.update(f"{type(item).__name__}:{len(item)}:".encode())
            for part in item:
                update(part)
        else:
            digest.update(f"{type(item).__name__}:".encode())
            digest.update(json.dumps(item, sort_keys=True, allow_nan=False).encode())
        digest.update(b";")

    update(value)
    return digest.hexdigest()


def capture_rng():
    numpy_state = np.random.get_state()
    return dict(python=random.getstate(), numpy=dict(kind=numpy_state[0], keys=torch.from_numpy(numpy_state[1].astype(np.int64)),
                                                   position=numpy_state[2], has_gauss=numpy_state[3], cached_gauss=numpy_state[4]),
                torch_cpu=torch.get_rng_state().clone(),
                torch_cuda=[v.clone() for v in torch.cuda.get_rng_state_all()] if torch.cuda.is_initialized() else [])


def restore_rng(state):
    random.setstate(state["python"])
    np_state = state["numpy"]
    np.random.set_state((np_state["kind"], np_state["keys"].numpy().astype(np.uint32), np_state["position"],
                         np_state["has_gauss"], np_state["cached_gauss"]))
    torch.set_rng_state(state["torch_cpu"])
    if state["torch_cuda"]:
        if not torch.cuda.is_available() or len(state["torch_cuda"]) != torch.cuda.device_count():
            raise ValueError("Saved CUDA RNG devices differ from the replay environment")
        torch.cuda.set_rng_state_all(state["torch_cuda"])


def source_identity():
    root = Path(__file__).resolve().parents[2]
    paths = sorted((root / "src/ebd_credit").glob("*.py"))
    runner = root / "scripts/run_ebd_source.py"
    if runner.exists():
        paths.append(runner)
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def save_checkpoint(path, snapshot):
    path = Path(path)
    sidecar = path.with_suffix(path.suffix + ".json")
    if path.exists() or sidecar.exists():
        raise FileExistsError(f"Refusing to overwrite checkpoint {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".part")
    with temporary.open("xb") as handle:
        torch.save(snapshot, handle)
    from .data import file_hash
    metadata = dict(sha256=file_hash(temporary), state_sha256=tree_hash(snapshot), step=snapshot["step"])
    temporary.replace(path)
    sidecar.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return metadata


def load_checkpoint(path):
    from .data import file_hash
    path = Path(path)
    metadata = json.loads(path.with_suffix(path.suffix + ".json").read_text(encoding="utf-8"))
    if file_hash(path) != metadata["sha256"]:
        raise ValueError("Checkpoint file checksum mismatch")
    state = torch.load(path, map_location="cpu", weights_only=True)
    if tree_hash(state) != metadata["state_sha256"] or state["step"] != metadata["step"]:
        raise ValueError("Checkpoint state checksum mismatch")
    return state
