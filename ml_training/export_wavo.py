"""
Checkpoint -> Wavo model file (opset 17), with a numerical parity check against PyTorch (< 1e-4).

    python -m ml_training.export_wavo --checkpoint ml_training/runs/base/best.pt --out ml_training/artifacts/wavo_1_0.wavo
"""
import argparse
import os

import numpy as np
import torch

from ml_training.model import HEADS, AudioModel

CLIP_HEADS = ["key", "meter"]

TOLERANCE = 1e-4


class Wrapped(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        o = self.model(x)
        return tuple(o[k] for k in [*HEADS, *CLIP_HEADS])


def load(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = AudioModel(**ck["config"])
    model.load_state_dict(ck["model"])
    return model.eval()


def export(checkpoint: str, out: str) -> float:
    import onnxruntime as ort
    model = Wrapped(load(checkpoint)).eval()
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    names = [*HEADS, *CLIP_HEADS]
    torch.onnx.export(model, (torch.rand(1, 216, 256),), out, input_names=["x"], output_names=names, opset_version=17,
                      dynamic_axes={"x": {0: "batch", 2: "frames"}, **{n: {0: "batch", 1: "frames"} for n in HEADS}}, dynamo=False)
    sess = ort.InferenceSession(out, providers=["CPUExecutionProvider"])
    worst = 0.0
    for frames in (64, 256, 1024):
        x = torch.rand(1, 216, frames)
        with torch.no_grad():
            ref = model(x)
        got = sess.run(names, {"x": x.numpy()})
        # compared as probabilities, which is what the decoder uses
        for n, a, b in zip(names, ref, got):
            b = torch.from_numpy(b)
            soft = (lambda v: v.sigmoid()) if n in ("beat", "downbeat", "change") else (lambda v: v.softmax(-1))
            worst = max(worst, float((soft(a) - soft(b)).abs().max()))
    print(f"{out}: {os.path.getsize(out) / 1e6:.1f} MB, largest difference from PyTorch {worst:.2e}")
    if worst > TOLERANCE:
        raise SystemExit("parity check failed")
    return worst


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out", default="ml_training/artifacts/wavo_1_0.wavo")
    a = p.parse_args()
    export(a.checkpoint, a.out)
