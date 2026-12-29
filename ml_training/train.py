"""
Trains the model on generated clips, on a GPU when there is one and otherwise on the CPU.

    python -m ml_training.train --data ml_training/data/cache --run ml_training/runs/base --epochs 14

A checkpoint is written after every epoch; the same command continues an interrupted run.
Self-healing: out of memory -> half the batch with gradient accumulation; NaN loss -> step skipped, LR halved.
"""
import argparse
import glob
import json
import os
import time

import numpy as np
import torch
from torch.nn import functional as F

from ml_training import features as FT
from ml_training.model import METERS, AudioModel

WIDE = torch.tensor([0.25, 0.7, 1.0, 0.7, 0.25])  # +-2 frame target widening
WEIGHTS = {"root": 1.0, "quality": 0.8, "bass": 0.7, "beat": 1.2, "downbeat": 1.0, "change": 0.6, "key": 0.35, "meter": 0.3}


class Clips:
    def __init__(self, folder):
        self.x, self.y, key, meter = [], [], [], []
        for p in sorted(glob.glob(os.path.join(folder, "x_*.npy"))):
            if os.path.exists(p.replace("x_", "meta_").replace(".npy", ".npz")):
                self.x.append(np.load(p, mmap_mode="r"))
                self.y.append(np.load(p.replace("x_", "y_"), mmap_mode="r"))
                meta = np.load(p.replace("x_", "meta_").replace(".npy", ".npz"))
                key.append(meta["key"])
                meter.append([METERS.index(str(m)) if str(m) in METERS else -1 for m in meta["meter"]] if "meter" in meta else [-1] * len(meta["key"]))
        self.key, self.meter = np.concatenate(key), np.concatenate(meter)
        self.index = [(a, i) for a, x in enumerate(self.x) for i in range(len(x))]

    def __len__(self):
        return len(self.index)


def augment(rng, x):
    """Cheap spectrogram-domain variety on top of the audio-domain phone chain."""
    n, t = x.shape
    knots = rng.normal(0, 0.035, 7)
    x = x + np.interp(np.arange(n), np.linspace(0, n - 1, 7), knots)[:, None] + rng.normal(0, 0.04)
    x = x + rng.normal(0, rng.uniform(0, 0.03), x.shape)
    if rng.random() < 0.3:
        x[: int(rng.integers(6, 50))] *= rng.uniform(0, 0.7)
    for _ in range(2):
        a, w = int(rng.integers(t)), int(rng.integers(1, 14))
        x[:, a: a + w] = x.mean() if rng.random() < 0.6 else x[:, a: a + w]
        a, w = int(rng.integers(n)), int(rng.integers(1, 14))
        if rng.random() < 0.6:
            x[a: a + w] = 0.3
    return np.clip(x, 0, 1.2)


def make_batch(rng, clips, ids, frames, train=True):
    xs, ys, ks = [], [], []
    for i in ids:
        a, j = clips.index[i]
        t = clips.x[a].shape[2]
        s = int(rng.integers(0, t - frames + 1)) if train else 0
        n = frames if train else t // 2 * 2
        shift = int(rng.integers(-6, 6)) if train else 0
        x = FT.model_input(np.asarray(clips.x[a][j][:, s: s + n]), shift)
        y = np.array(clips.y[a][j][:, s: s + n], dtype=np.int64)
        for r in (0, 2):
            y[r] = np.where(y[r] < 12, (y[r] + shift) % 12, 12)
        k = int(clips.key[i])
        ks.append(-1 if k < 0 else (k % 12 + shift) % 12 + 12 * (k // 12))
        xs.append(augment(rng, x) if train else x)
        ys.append(y)
    return (torch.from_numpy(np.stack(xs).astype(np.float32)), torch.from_numpy(np.stack(ys)), torch.tensor(ks),
            torch.tensor([int(clips.meter[i]) for i in ids]))


def widen(y):
    return F.conv1d(y[:, None].float(), WIDE.to(y.device)[None, None], padding=2)[:, 0].clamp(max=1)


def soft_focal(logit, target, pos):
    p = torch.sigmoid(logit)
    bce = F.binary_cross_entropy_with_logits(logit, target, reduction="none")
    return (bce * (target - p).abs() * (1 + (pos - 1) * target)).mean() * 4


def loss_fn(out, y, key, meter, w, slash_weight=1.0):
    out = {k: v.float() for k, v in out.items()}
    parts = {}
    qw = torch.tensor([1, 1, 1.5, 1.5, 1.3, 1.5, 1.5, 1.5, 2, 2, 1.0], device=y.device)
    parts["root"] = F.cross_entropy(out["root"].flatten(0, 1), y[:, 0].flatten(), label_smoothing=0.05)
    parts["quality"] = F.cross_entropy(out["quality"].flatten(0, 1), y[:, 1].flatten(), weight=qw, label_smoothing=0.05)
    per_frame = F.cross_entropy(out["bass"].flatten(0, 1), y[:, 2].flatten(), label_smoothing=0.05, reduction="none")
    fw = 1 + (slash_weight - 1) * (y[:, 2] != y[:, 0]).flatten().float()
    parts["bass"] = (per_frame * fw).sum() / fw.sum()
    for i, (name, pos) in enumerate((("beat", 4.0), ("downbeat", 8.0), ("change", 6.0)), 3):
        parts[name] = soft_focal(out[name][..., 0], widen(y[:, i]), pos)
    parts["key"] = F.cross_entropy(out["key"], key, ignore_index=-1) if (key >= 0).any() else out["key"].sum() * 0
    known = (meter >= 0).any()
    parts["meter"] = F.cross_entropy(out["meter"], meter, ignore_index=-1) if known else out["meter"].sum() * 0
    return sum(w[k] * v for k, v in parts.items()), parts


@torch.no_grad()
def validate(model, clips, device, amp, limit=None):
    model.eval()
    ok = np.zeros(4)
    n = keys = kn = meters = 0
    tp = fp = fn = 0
    for i in range(min(limit or len(clips), len(clips))):
        x, y, k, mt = make_batch(None, clips, [i], 0, train=False)
        with torch.autocast(device, torch.bfloat16 if device == "cpu" else torch.float16, enabled=amp):
            o = model(x.to(device))
        o = {a: b.float().cpu() for a, b in o.items()}
        r, q, b = (o[h][0].argmax(-1) == y[0, j] for j, h in enumerate(("root", "quality", "bass")))
        slash = (y[0, 2] != y[0, 0])
        ok += [r.sum(), (r & q).sum(), (b & slash).sum(), 0]
        ok[3] += slash.sum()
        n += len(r)
        if k[0] >= 0:
            keys += int(o["key"][0].argmax() == k[0]); kn += 1
        meters += int(o["meter"][0].argmax() == mt[0])
        a = o["beat"][0, :, 0]
        peak = torch.nonzero((a > 0) & (a == F.max_pool1d(a[None], 9, 1, 4)[0]))[:, 0].numpy()
        ref = torch.nonzero(y[0, 3])[:, 0].numpy()
        hit = sum(np.abs(peak - f).min() <= 3 for f in ref) if len(peak) else 0
        tp += hit; fn += len(ref) - hit; fp += max(0, len(peak) - hit)
    return {"root_acc": ok[0] / n, "symbol_acc": ok[1] / n, "slash_bass_acc": ok[2] / max(1, ok[3]),
            "key_head": keys / max(1, kn), "meter_head": meters / min(limit or len(clips), len(clips)),
            "beat_peak_f": 2 * tp / max(1, 2 * tp + fp + fn)}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default="ml_training/data/cache")
    p.add_argument("--run", required=True)
    p.add_argument("--epochs", type=int, default=14)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--frames", type=int, default=512)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--ch", type=int, default=32)
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--blocks", type=int, default=3)
    p.add_argument("--init", help="start from another run's weights")
    p.add_argument("--weights", default="{}", help='loss weights to change, e.g. {"beat": 2}')
    p.add_argument("--slash-weight", type=float, default=4.0, help="extra weight of frames whose bass is not the root")
    p.add_argument("--val-limit", type=int, default=100)
    p.add_argument("--max-minutes", type=float, default=1e9, help="stop cleanly after the epoch that passes this")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp = True
    torch.manual_seed(a.seed)
    os.makedirs(a.run, exist_ok=True)
    train, val = Clips(os.path.join(a.data, "train")), Clips(os.path.join(a.data, "val"))
    model = AudioModel(ch=a.ch, layers=a.layers, blocks=a.blocks).to(device)
    ema = {k: v.detach().clone() for k, v in model.state_dict().items()}
    decay = [q for q in model.parameters() if q.ndim > 1]
    rest = [q for q in model.parameters() if q.ndim <= 1]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.02}, {"params": rest, "weight_decay": 0}], lr=a.lr, betas=(0.9, 0.98))
    scaler = torch.amp.GradScaler(enabled=device == "cuda")
    steps = len(train) // a.batch
    total = steps * a.epochs
    weights = {**WEIGHTS, **json.loads(a.weights)}
    ck_path = os.path.join(a.run, "last.pt")
    epoch0, best, lr_scale, accum = 0, -1.0, 1.0, 1
    if os.path.exists(ck_path):
        ck = torch.load(ck_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        ema, epoch0, best, lr_scale = ck["ema"], ck["epoch"] + 1, ck["best"], ck["lr_scale"]
        print(f"continuing at epoch {epoch0}", flush=True)
    elif a.init:
        sd = torch.load(a.init, map_location=device, weights_only=False)
        model.load_state_dict(sd["model"], strict=False)  # a head added since then starts fresh
        ema = {k: v.detach().clone() for k, v in model.state_dict().items()}
    print(f"{device}, {len(train)} train / {len(val)} val clips, {sum(q.numel() for q in model.parameters()) / 1e6:.2f} M parameters", flush=True)

    t0 = time.time()
    for epoch in range(epoch0, a.epochs):
        rng = np.random.default_rng(a.seed * 1000 + epoch)
        order = rng.permutation(len(train))
        model.train()
        run, te = {}, time.time()
        for s in range(steps):
            g = epoch * steps + s
            warm = min(1.0, (g + 1) / 300)
            lr = a.lr * lr_scale * warm * (0.02 + 0.98 * 0.5 * (1 + np.cos(np.pi * g / total)))
            for grp in opt.param_groups:
                grp["lr"] = lr
            x, y, k, mt = make_batch(rng, train, order[s * a.batch: (s + 1) * a.batch], a.frames)
            try:
                bad = False
                for xb, yb, kb, mb in zip(x.chunk(accum), y.chunk(accum), k.chunk(accum), mt.chunk(accum)):
                    with torch.autocast(device, torch.bfloat16 if device == "cpu" else torch.float16, enabled=amp):
                        out = model(xb.to(device))
                    loss, parts = loss_fn(out, yb.to(device), kb.to(device), mb.to(device), weights, a.slash_weight)
                    if not torch.isfinite(loss):
                        bad = True
                        break
                    scaler.scale(loss / accum).backward()
                if not bad:
                    scaler.unscale_(opt)
                    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    bad = device == "cpu" and not torch.isfinite(norm)
                if bad:
                    lr_scale *= 0.5
                    print(f"non-finite loss at step {g}: step skipped, LR halved to x{lr_scale}", flush=True)
                else:
                    scaler.step(opt); scaler.update()
            except RuntimeError as e:
                if "out of memory" not in str(e).lower() and "alloc" not in str(e).lower():
                    raise
                accum = min(a.batch, accum * 2)
                print(f"out of memory: now {accum} micro-batches per step", flush=True)
                if device == "cuda":
                    torch.cuda.empty_cache()
            opt.zero_grad(set_to_none=True)
            d = min(0.998, (1 + g) / (10 + g))
            with torch.no_grad():
                for name, v in model.state_dict().items():
                    if v.dtype.is_floating_point:
                        ema[name].lerp_(v, 1 - d)
                    else:
                        ema[name].copy_(v)
            for n_, v in parts.items():
                run[n_] = 0.98 * run.get(n_, float(v.detach())) + 0.02 * float(v.detach())
            if s % 100 == 0:
                print(f"e{epoch} {s}/{steps} lr {lr:.1e} {(time.time() - te) / (s + 1):.2f}s/step " +
                      " ".join(f"{n_}={v:.3f}" for n_, v in run.items()), flush=True)
        live = {k_: v.clone() for k_, v in model.state_dict().items()}
        model.load_state_dict(ema)
        m = validate(model, val, device, amp, a.val_limit)
        model.load_state_dict(live)
        score = m["root_acc"] + m["symbol_acc"] + 0.5 * m["beat_peak_f"] + 0.5 * m["key_head"]
        row = {"epoch": epoch, "minutes": round((time.time() - te) / 60, 1), **{k_: round(float(v), 4) for k_, v in m.items()},
               **{f"loss_{k_}": round(v, 4) for k_, v in run.items()}}
        print("VAL", json.dumps(row), flush=True)
        with open(os.path.join(a.run, "log.jsonl"), "a") as f:
            f.write(json.dumps(row) + "\n")
        if score > best:
            best = score
            torch.save({"model": ema, "config": model.config, "epoch": epoch, "val": m}, os.path.join(a.run, "best.pt"))
        torch.save({"model": live, "ema": ema, "opt": opt.state_dict(), "epoch": epoch, "best": best, "lr_scale": lr_scale}, ck_path)
        if (time.time() - t0) / 60 > a.max_minutes:
            print("time limit reached; run the same command to continue", flush=True)
            break


if __name__ == "__main__":
    main()
