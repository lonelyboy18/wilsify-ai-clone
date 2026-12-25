"""
Chooses decoder settings on synthetic songs kept apart from the ones used for reporting.

    python -m ml_training.tune_decoder dump --count 160 --out nets.pkl     (network outputs, slow part)
    python -m ml_training.tune_decoder report nets.pkl                      (scores + meter / tempo mistakes)
"""
import argparse
import collections
import os
import pickle
from multiprocessing import Pool

import numpy as np

from ml_training import features as F
from ml_training.data import synth_dataset as S

SECONDS = 40


def dump_one(job):
    seed, split = job
    from services.wavo import engine, features
    y, song = S.make_song(seed, split, SECONDS)
    net = engine.run_network(features.log_vqt(y)[1])
    n = int(SECONDS * F.FPS)
    return {"seed": seed, "song": song, "labels": S.frame_labels(song, n), "net": {k: v.astype(np.float32) for k, v in net.items()}}


def score(rows, cfg=None, beat_kw=None, meter_kw=None):
    from evaluation import metrics as M
    from services.wavo import decode as D
    out = collections.defaultdict(list)
    confusion, tempo = collections.Counter(), collections.Counter()
    for r in rows:
        net, song, lab = r["net"], r["song"], r["labels"]
        emit = D.chord_logp(net["root"], net["quality"])
        c = {**D.DEFAULTS, **(cfg or {})}
        tonic, mode, _, _ = D.pick_key(net["key"], emit, c["key_head"])
        k = tonic + 12 * (mode == "minor")
        if song["key"] >= 0:
            out["key"].append(k == song["key"])
        segs = D.decode_chords(net["root"], net["quality"], net["bass"], net["change"][:, 0], tonic, mode, F.FPS, cfg)
        n = lab.shape[1]
        st = np.concatenate([[s["state"]] * (s["end"] - s["start"]) for s in segs])[:n]
        bs = np.concatenate([[s["bass"] if s["state"] < 120 else 12] * (s["end"] - s["start"]) for s in segs])[:n]
        ref = np.where(lab[0] == 12, 120, lab[0] * 10 + lab[1])[: len(st)]
        rb = lab[2][: len(st)]
        out["root"].append((np.where(st == 120, 12, st // 10) == lab[0][: len(st)]).mean())
        out["symbol"].append(((st == ref) & (bs == rb)).mean())
        slash = (rb != lab[0][: len(st)])
        if slash.any():
            out["slash"].append((bs == rb)[slash].mean())
        out["false_slash"].append(((bs != np.where(st == 120, 12, st // 10)) & ~slash).mean())
        out["density"].append(len(segs) * 60 / SECONDS)
        beats = D.track_beats(net["beat"][:, 0], F.FPS, **(beat_kw or {}))
        per_bar, starts = D.track_downbeats(net["downbeat"][:, 0], beats, F.FPS, net.get("meter"), **(meter_kw or {}))
        tb, td = (song[k_][song[k_] < SECONDS] for k_ in ("beats", "downbeats"))
        out["beat_f"].append(M.point_scores(list(beats), list(tb), 0.07)["f"])
        out["down_f"].append(M.point_scores(list(beats[starts]), list(td), 0.07)["f"])
        ratio = D.tempo_of(beats) / song["bpm"]
        near = min((0.5, 2 / 3, 1, 1.5, 2, 3, 1 / 3), key=lambda f: abs(np.log(ratio / f)) if ratio else 9)
        tempo[(song["meter"], round(near, 2) if abs(ratio / near - 1) < 0.05 else "other")] += 1
        out["bpm"].append(abs(ratio - 1) < 0.04)
        out["meter"].append(per_bar == song["bpb"])
        confusion[(song["meter"], {4: "4/4", 3: "3/4", 2: "6/8"}[per_bar])] += 1
    return {k: round(float(np.mean(v)), 4) for k, v in out.items()}, confusion, tempo


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("dump")
    d.add_argument("--start", type=int, default=20000)
    d.add_argument("--count", type=int, default=160)
    d.add_argument("--split", choices=["train", "val"], default="val")
    d.add_argument("--out", required=True)
    r = sub.add_parser("report")
    r.add_argument("file")
    a = p.parse_args()
    if a.cmd == "dump":
        with Pool(os.cpu_count()) as pool:
            rows = pool.map(dump_one, [(a.start + i, a.split) for i in range(a.count)], 1)
        pickle.dump(rows, open(a.out, "wb"))
        return
    s, c, t = score(pickle.load(open(a.file, "rb")))
    print(s, "\nmeter (true, found):", dict(c), "\ntempo ratio:", dict(t))


if __name__ == "__main__":
    main()
