"""
Teaches a trained model real guitar without forgetting full bands: a few epochs of GuitarSet clips mixed with generated songs,
then a blend of the old and the new weights. The blend is chosen on "guitar_pick" and the generated validation songs only.

    python -m ml_training.data.guitarset --source %USERPROFILE%\\wilsify-test-music\\guitarset --out ml_training/data/cache
    python -m ml_training.fine_tune --init ml_training/artifacts/wilsify_audio_v1.pt --run ml_training/runs/guitar
    python -m ml_training.export_onnx --checkpoint ml_training/runs/guitar/best.pt --out ml_training/artifacts/wilsify_audio_v1_1.onnx

Version 1.2 adds songs full of sevenths, sus, add9 and quick chords. Make them with synth_dataset --rich (folders rich and
rich_val), then: --init ml_training/artifacts/wilsify_audio_v1_1.pt --epochs 5 --songs 600 --rich 1600
"""
import argparse
import json
import os
import time

import numpy as np
import torch

from ml_training import train as T
from ml_training.model import AudioModel

WEIGHTS = {**T.WEIGHTS, "key": 0.8, "meter": 0.5, "beat": 1.5, "downbeat": 1.2}


def score(m: dict) -> float:
    return m["root_acc"] + m["symbol_acc"] + 0.5 * m["beat_peak_f"] + 0.5 * m["key_head"]


def blend(old: dict, new: dict, share: float) -> dict:
    return {k: v * (1 - share) + new[k] * share if v.dtype.is_floating_point else new[k] for k, v in old.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default="ml_training/data/cache")
    p.add_argument("--init", required=True)
    p.add_argument("--run", required=True)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--songs", type=int, default=1300, help="generated songs per epoch")
    p.add_argument("--rich", type=int, default=0, help="songs full of extra-note chords per epoch")
    p.add_argument("--repeat", type=int, default=2, help="times each guitar clip is seen per epoch")
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--seed", type=int, default=7)
    a = p.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16
    torch.manual_seed(a.seed)
    os.makedirs(a.run, exist_ok=True)
    guitar, pick, songs, val = (T.Clips(os.path.join(a.data, d)) for d in ("guitar_train", "guitar_pick", "train", "val"))
    rich, rich_val = (T.Clips(os.path.join(a.data, d)) for d in ("rich", "rich_val")) if a.rich else ([], None)
    weights_of = {**WEIGHTS, "quality": 1.2, "change": 0.9} if a.rich else WEIGHTS
    checks = {"guitar_pick": pick, "generated": val, **({"rich": rich_val} if a.rich else {})}
    start = torch.load(a.init, map_location=device, weights_only=False)
    model = AudioModel(**start["config"]).to(device)
    model.load_state_dict(start["model"])
    ema = {k: v.detach().clone() for k, v in model.state_dict().items()}
    opt = torch.optim.AdamW([{"params": [q for q in model.parameters() if q.ndim > 1], "weight_decay": 0.02},
                             {"params": [q for q in model.parameters() if q.ndim <= 1], "weight_decay": 0}], lr=a.lr, betas=(0.9, 0.98))
    steps = (len(guitar) * a.repeat + a.songs + a.rich) // a.batch
    total, done = steps * a.epochs, 0
    print(f"{device}: {len(guitar)} guitar clips, {len(songs)} songs, {total} steps", flush=True)
    for epoch in range(a.epochs):
        rng = np.random.default_rng(100 + epoch)
        ids = [(guitar, i) for i in range(len(guitar))] * a.repeat + [(songs, int(i)) for i in rng.choice(len(songs), min(a.songs, len(songs)), False)]
        ids += [(rich, int(i)) for i in rng.choice(len(rich), min(a.rich, len(rich)), False)] if a.rich else []
        ids = [ids[i] for i in rng.permutation(len(ids))]
        model.train()
        began = time.time()
        for s in range(len(ids) // a.batch):
            for group in opt.param_groups:
                group["lr"] = a.lr * min(1, (done + 1) / 100) * (0.03 + 0.97 * 0.5 * (1 + np.cos(np.pi * done / total)))
            parts = [T.make_batch(rng, clips, [i], 1024) for clips, i in ids[s * a.batch: (s + 1) * a.batch]]
            x, y, key, meter = (torch.cat(c).to(device) for c in zip(*parts))
            with torch.autocast(device, dtype):
                out = model(x)
            loss, _ = T.loss_fn(out, y, key, meter, weights_of, 4.0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            done += 1
            with torch.no_grad():
                for k, v in model.state_dict().items():
                    ema[k].lerp_(v, 0.005) if v.dtype.is_floating_point else ema[k].copy_(v)
        torch.save({"model": ema, "config": start["config"], "epoch": epoch}, os.path.join(a.run, "last.pt"))
        print(f"epoch {epoch}: {(time.time() - began) / 60:.0f} min", flush=True)
    best = -1.0
    for share in (0.0, 0.3, 0.5, 0.7, 1.0):
        weights = blend(start["model"], ema, share)
        model.load_state_dict(weights)
        found = {name: T.validate(model, clips, device, True, 150) for name, clips in checks.items()}
        print(share, json.dumps({n: {k: round(float(v), 3) for k, v in m.items()} for n, m in found.items()}), flush=True)
        if (now := sum(map(score, found.values()))) > best:
            best = now
            torch.save({"model": weights, "config": start["config"], "share": share}, os.path.join(a.run, "best.pt"))


if __name__ == "__main__":
    main()
