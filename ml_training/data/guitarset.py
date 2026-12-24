"""
Real guitar recordings with chord and beat labels: GuitarSet (CC-BY-4.0, https://zenodo.org/records/3371780).

`python -m evaluation.open_music --download` (from backend/) fetches it. Then:

    python -m ml_training.data.guitarset --source <folder>/guitarset --out ml_training/data/cache

All six players play the same 30 pieces, built on three chord progressions, so a new player is not enough for a fair test:
    guitar_train   players 00-02, progressions 1 and 2, eight versions each (faster, slower, with a melody, through a phone)
    guitar_pick    players 00-02, progression 3: for choosing settings
    (not written)  players 03-05: the TEST players of evaluation/open_music.py. Never train or tune on them.
"""
import argparse
import glob
import json
import os
import re

import numpy as np

from ml_training import features as F
from ml_training.data import synth_dataset as S
from ml_training.data import theory as T

PLAYERS = ("00", "01", "02")
HARTE = {"maj": 0, "": 0, "min": 1, "7": 2, "maj7": 3, "min7": 4, "sus2": 5, "sus4": 6, "maj(9)": 7, "dim": 8,
         "hdim7": 8, "dim7": 8, "aug": 9, "maj6": 0, "min6": 1, "9": 2, "maj9": 3, "min9": 4, "5": 0}
DEGREE = {"1": 0, "b2": 1, "2": 2, "b3": 3, "3": 4, "4": 5, "b5": 6, "5": 7, "#5": 8, "b6": 8, "6": 9, "b7": 10, "7": 11}
MINOR = (1, 4, 8)


def _pc(name: str) -> int:
    return (T.NOTE[name[0]] + name.count("#") - name.count("b")) % 12


def parse_harte(label: str):
    """'Eb:min7/b7' -> (root, quality index, bass), or None for no chord."""
    m = re.match(r"^([A-G][#b]*)(?::([^/]*))?(?:/(.+))?$", label.strip())
    if not m:
        return None
    root, qual = _pc(m[1]), m[2] or ""
    q = HARTE.get(qual, HARTE.get(re.sub(r"\(.*\)", "", qual), 0))
    return root, q, (root + DEGREE.get(m[3] or "1", 0)) % 12


def _agreed(lead: str, played: str | None):
    """The lead sheet's chord, with the colour or bass the player gave it when both name the same chord."""
    chord = parse_harte(lead)
    own = parse_harte(played) if played and ":" in played and not played.split(":")[1].startswith("(") else None
    if chord is None or own is None or own[0] != chord[0]:
        return chord
    if (own[1] in MINOR) == (chord[1] in MINOR) and own[1] != 0:
        return own
    return chord if own[2] == own[0] else (chord[0], chord[1], own[2])


def read_jams(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        notes = json.load(f)["annotations"]
    lead, played = [a["data"] for a in notes if a["namespace"] == "chord"][:2]

    def at(track, t):
        return next((c["value"] for c in track if c["time"] <= t < c["time"] + c["duration"]), None)

    cuts = sorted({round(t, 4) for c in [*lead, *played] for t in (c["time"], c["time"] + c["duration"])})
    chords: list = []
    for a, b in zip(cuts, cuts[1:]):
        label = at(lead, (a + b) / 2)
        chord = _agreed(label, at(played, (a + b) / 2)) if label and b - a >= 0.03 else None
        if chord is None:
            continue
        if chords and chords[-1][2:] == [*chord]:
            chords[-1][1] = b
        else:
            chords.append([a, b, *chord])
    beats = next(a["data"] for a in notes if a["namespace"] == "beat_position")
    tonic, _, mode = next(a["data"][0]["value"] for a in notes if a["namespace"] == "key_mode").partition(":")
    return {"chords": chords, "beats": np.array([o["time"] for o in beats]),
            "downbeats": np.array([o["time"] for o in beats if int(o["value"]["position"]) == 1]), "silent": [],
            "key": _pc(tonic) + (12 if mode.startswith("min") else 0)}


def slower(song: dict, times: float) -> dict:
    return {**song, "chords": [[a * times, b * times, *c] for a, b, *c in song["chords"]], "beats": song["beats"] * times,
            "downbeats": song["downbeats"] * times}


def versions(rng, song: dict, comp: np.ndarray, solo: np.ndarray, count: int):
    """The recording itself, then with the player's own solo on top, at other speeds and through a phone."""
    import librosa
    for take in range(count):
        y, s = comp, song
        if take % 2:
            n = min(len(comp), len(solo))
            y = comp[:n] + rng.uniform(0.4, 1.0) * solo[:n]
        if take >= 2:
            times = float(rng.uniform(0.8, 1.3))
            y, s = librosa.effects.time_stretch(y, rate=1 / times), slower(song, times)
        if take >= 4:
            y = S.phone(rng, y.astype(np.float32), F.SR)
        yield np.asarray(y, np.float32), s


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--seconds", type=float, default=24)
    a = p.parse_args()
    import librosa
    jams = {os.path.basename(f)[:-5]: f for f in glob.glob(os.path.join(a.source, "**", "*_comp.jams"), recursive=True)}
    wavs = {os.path.basename(f)[:-8]: f for f in glob.glob(os.path.join(a.source, "**", "*_mic.wav"), recursive=True)}
    n = int(a.seconds * F.FPS)
    rng = np.random.default_rng(0)
    sets: dict = {"guitar_train": ([], [], []), "guitar_pick": ([], [], [])}
    for name in sorted(jams):
        solo = name.replace("_comp", "_solo")
        if name[:2] not in PLAYERS or name not in wavs or solo not in wavs:
            continue
        split = "guitar_pick" if re.match(r"\d+_[A-Za-z]+3", name) else "guitar_train"
        song = read_jams(jams[name])
        comp, melody = (librosa.load(wavs[k], sr=F.SR, mono=True)[0] for k in (name, solo))
        for y, s in versions(rng, song, comp, melody, 8 if split == "guitar_train" else 1):
            _, spec = F.log_vqt(y)
            labels = S.frame_labels(s, spec.shape[1])
            for b in range(0, max(1, spec.shape[1] - n // 2), n):
                x, lab = spec[:, b: b + n], labels[:, b: b + n]
                if x.shape[1] < n:
                    pad = n - x.shape[1]
                    x = np.pad(x, ((0, 0), (0, pad)))
                    lab = np.concatenate([lab, np.tile(np.array([[12], [10], [12], [0], [0], [0]], np.int8), pad)], axis=1)
                for dst, v in zip(sets[split], (x, lab, song["key"])):
                    dst.append(v)
    for split, (x, lab, k) in sets.items():
        if x:
            os.makedirs(os.path.join(a.out, split), exist_ok=True)
            np.save(os.path.join(a.out, split, "x_0.npy"), np.stack(x))
            np.save(os.path.join(a.out, split, "y_0.npy"), np.stack(lab).astype(np.int8))
            np.savez(os.path.join(a.out, split, "meta_0.npz"), key=np.array(k), meter=np.array(["4/4"] * len(k)))
        print(split, len(x), "clips")


if __name__ == "__main__":
    main()
