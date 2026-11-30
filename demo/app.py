"""OCF demo server (PLAN.md, Phase 4): replay recorded fine-tuning results and classify uploaded images live.

Standard library only (plus torch and the project package), so it runs on a laptop from saved checkpoints:

    .venv/Scripts/python.exe demo/app.py --summary runs/e2b_summary_20261123/e2b_summary.json --port 8000

then open http://localhost:8000. The browser resizes an uploaded image to 32x32 and sends its pixels; the server
normalizes them with the training constants and runs every selected model. Nothing here trains or selects anything.
"""

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ebd_credit.cnn import EBDCNN  # noqa: E402
from ebd_credit.config import EBDConfig  # noqa: E402
from ebd_credit.data import MEAN, STD  # noqa: E402
from ebd_credit.state import load_checkpoint  # noqa: E402

CLASSES = {"cifar10": ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"],
           "svhn": [str(d) for d in range(10)]}
SHOWN = ("Linear probe", "BP (reference)", "OCF", "DFA", "KP", "Local losses")
BACKWARD = {"Linear probe": "0 (readout only)", "BP (reference)": "1 full backward pass per step", "OCF": "0",
            "DFA": "0", "KP": "0", "Local losses": "0 end-to-end (block-local only)"}


def resolve(path):
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def load(summary_path):
    summary = json.loads(Path(summary_path).read_text(encoding="utf-8"))
    payload, models = dict(backbones={}, regime=[]), {}
    for backbone, methods in summary["selections"].items():
        info = summary["backbones"][backbone]
        entry = dict(source_accuracy=info["source_development_accuracy"], anchor=info["anchor_scoring"], methods={})
        for method in SHOWN:
            if method not in methods:
                continue
            row = methods[method]
            checkpoint = resolve(row["checkpoint"])
            record = json.loads(checkpoint.parents[2].joinpath(f"{row['arm']}.json").read_text(encoding="utf-8"))
            curve = {int(e): v["halves"]["scoring"]["accuracy"] for e, v in record["curve"].items()}
            entry["methods"][method] = dict(arm=row["arm"], epoch=row["epoch"], metrics=row["metrics"], displacement=row["displacement"],
                                            curve=[curve[e] for e in sorted(curve)], epochs=sorted(curve), backward=BACKWARD[method],
                                            target=row.get("target_dataset", "cifar10"))
            state = load_checkpoint(checkpoint)
            model = EBDCNN(EBDConfig.from_dict(state["config"]))
            model.load_state_dict(state["model"])
            models[(backbone, method)] = model.eval()
        payload["backbones"][backbone] = entry
        if "OCF" in methods and "BP (reference)" in methods:
            payload["regime"].append(dict(backbone=backbone, source_accuracy=info["source_development_accuracy"],
                                          delta=100 * (methods["OCF"]["scoring"] - methods["BP (reference)"]["scoring"])))
    return payload, models


@torch.no_grad()
def classify(models, backbone, pixels):
    """``pixels``: 32*32*4 RGBA bytes from a browser canvas. Returns per-method top-3 predictions."""
    x = torch.tensor(pixels, dtype=torch.float32).view(32, 32, 4)[..., :3].permute(2, 0, 1) / 255
    x = ((x - torch.tensor(MEAN).view(3, 1, 1)) / torch.tensor(STD).view(3, 1, 1)).unsqueeze(0)
    out = {}
    for (name, method), model in models.items():
        if name != backbone:
            continue
        logits = model(x.to(model.config.parameter_dtype)).double()[0]
        probabilities = logits.softmax(0)
        top = probabilities.topk(3)
        out[method] = [dict(index=int(i), probability=float(p)) for p, i in zip(top.values, top.indices)]
    return out


def handler(payload, models):
    page = (Path(__file__).with_name("index.html")).read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def send(self, body, kind="application/json", status=200):
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/":
                self.send(page, "text/html; charset=utf-8")
            elif self.path == "/api/summary":
                self.send(json.dumps(dict(payload, classes=CLASSES)).encode())
            else:
                self.send(b"{}", status=404)

        def do_POST(self):
            if self.path != "/api/classify":
                return self.send(b"{}", status=404)
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if len(request.get("pixels", [])) != 32 * 32 * 4 or request.get("backbone") not in payload["backbones"]:
                return self.send(b'{"error": "expected 32x32 RGBA pixels and a known backbone"}', status=400)
            self.send(json.dumps(classify(models, request["backbone"], request["pixels"])).encode())

        def log_message(self, *args):
            pass

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    payload, models = load(args.summary)
    print(f"Loaded {len(models)} models over {len(payload['backbones'])} backbones; open http://localhost:{args.port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", args.port), handler(payload, models)).serve_forever()


if __name__ == "__main__":
    main()
