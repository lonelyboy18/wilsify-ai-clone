"""
Scores a whole engine (audio in, chord timeline out) on validation songs it has never seen.

    python -m ml_training.score_synth --engine wavo --count 100

Uses the same metric functions as backend/evaluation, so the numbers mean the same thing.
"""
import argparse
import json
import os
import time
from multiprocessing import Pool

import numpy as np

from ml_training import features as F
from ml_training.data import synth_dataset as S
from ml_training.data import theory as T

NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
SUFFIX = ["", "m", "7", "maj7", "m7", "sus2", "sus4", "add9", "dim", "aug"]


def one(args):
    seed, engine, seconds = args
    from evaluation import metrics as M
    y, song = S.make_song(seed, "val", seconds)
    started = time.perf_counter()
    if engine == "v2":
        import librosa
        from services import analysis_engine as v2
        r = v2.analyze_from_array(librosa.resample(y, orig_sr=F.SR, target_sr=v2.ANALYSIS_SR), v2.ANALYSIS_SR)
    else:
        from services.wavo import engine as net
        r = net.analyze_from_array(y, F.SR)
    took = time.perf_counter() - started
    ref = [{"start": max(0, a), "end": min(seconds, b), "chord": NAMES[q0] + SUFFIX[q] + (f"/{NAMES[bs]}" if bs != q0 else "")}
           for a, b, q0, q, bs in song["chords"] if a < seconds and b > 0]
    est = [{k: c[k] for k in ("start", "end", "chord")} for c in r["chordTimeline"]]
    slash = [c for c in ref if "/" in c["chord"]]
    beats, downs = (list(song[k][song[k] < seconds]) for k in ("beats", "downbeats"))
    ratio = r["bpm"] / song["bpm"]
    row = {"seed": seed, "kind": song["kind"], "true_key": song["key"], "key": r["key"], "seconds": took,
           "bpm_ok": float(abs(ratio - 1) < 0.04), "bpm_ok_or_octave": float(min(abs(ratio / f - 1) for f in (0.5, 1, 2)) < 0.04),
           "meter_ok": float(song["meter"] == r["timeSignature"]), "chords_per_min": len(est) * 60 / seconds,
           "true_chords_per_min": len(ref) * 60 / seconds, **M.chord_scores(est, ref),
           "beat_f": M.point_scores(r["beats"], beats, 0.07)["f"], "downbeat_f": M.point_scores(r["downbeats"], downs, 0.07)["f"]}
    if slash:
        def strip(chords):  # keep only the sounding bass note
            return [{**c, "chord": c["chord"].split("/")[-1]} for c in chords]
        row["slash_bass_acc"] = M.chord_scores(strip(est), strip(slash))["chord_root_acc"]
    if song["key"] >= 0:
        row.update(M.key_scores(r["key"], NAMES[song["key"] % 12] + (" major" if song["key"] < 12 else " minor")))
    return row


def summary(rows):
    skip = {"seed", "true_key"}
    names = sorted({k for r in rows for k, v in r.items() if isinstance(v, (int, float)) and k not in skip})
    return {k: round(float(np.mean([r[k] for r in rows if r.get(k) is not None])), 4) for k in names}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--engine", choices=["v2", "wavo"], default="wavo")
    p.add_argument("--start", type=int, default=5000)
    p.add_argument("--count", type=int, default=100)
    p.add_argument("--seconds", type=float, default=40)
    p.add_argument("--workers", type=int, default=os.cpu_count())
    p.add_argument("--out")
    a = p.parse_args()
    with Pool(a.workers) as pool:
        rows = pool.map(one, [(a.start + i, a.engine, a.seconds) for i in range(a.count)], 1)
    s = summary(rows)
    print(json.dumps(s, indent=1))
    if a.out:
        with open(a.out, "w") as f:
            json.dump({"summary": s, "rows": rows}, f, indent=1)


if __name__ == "__main__":
    main()
