"""
TEST-ONLY songs in thirteen genres. Never train on them, tune with them or choose settings by them.

    python -m ml_training.data.genre_test make --out <folder> --fonts FluidR3Mono_GM.sf3 GeneralUser-GS.sf2
    python -m ml_training.data.genre_test check --out <folder>

They are made songs, not real songs: our own chord patterns, played by a computer from two soundfonts (licences: LICENSES.md).
What makes a genre here (rhythm, tempo, instruments, typical chords) is general knowledge that nobody has checked by ear.
Real records have singers, bands and mixes that these songs don't have.

`make` writes each song as FLAC with its labels as JSON, and genre_test_manifest.json next to this file: every song's setup and the
fingerprints of its sound and labels. The manifest is committed before any engine is scored; evaluation/score_genres.py refuses
songs that don't match it.
"""
import argparse
import hashlib
import json
import os
from multiprocessing import Pool

import numpy as np

from ml_training import features as F
from ml_training.data import synth_dataset as S
from ml_training.data import theory as T

HERE = os.path.dirname(os.path.abspath(__file__))
MANIFEST = os.path.join(HERE, "genre_test_manifest.json")
PURPOSE = "TEST ONLY: never train on these songs, tune with them or choose settings by them. Made songs, not real songs."
SEED = 20261229
SONGS, SECONDS = 16, 40.0  # songs per genre, seconds per song
COLOURS = (3, 4, 5, 6, 7)  # maj7, m7, sus2, sus4, add9: at least a quarter of every genre

# Chords are written in C major / A minor, one bar each ("X,Y" = half a bar each). A song plays pattern A twice, then B.
# hits: when the chords are struck, one letter per stroke of the bar: X held, x short, . nothing. bass: R bass note, 5 fifth, O octave.
# drums: as in synth_dataset.BEATS. band: [(program, how it plays)], one of each line is chosen. lead: a melody on top in half of the songs.
GENRES = {
    "pop": dict(bpm=(84, 128), bars="4/4", div=2, hits=["X..X..X.", "X.XXX.XX", "X...X.X."], bass=["R..R..R.", "R...R.RR"], kit={36: "X..x.x..", 38: "..X...X.", 42: "xgxgxgxg"},
                band=[[(25, "strum"), (4, "hits")], [(0, "hits"), (89, "hold")]], bassist=[33, 38], lead=[80, 73],
                maj="Cadd9 Em7 Fmaj7 Gsus4,G | Fmaj7 C/E Dm7 Gsus4 | Am7 Fmaj7 Cadd9 G/B | C Gsus4,G Am7 Fadd9 | Dm7 Fmaj7 C Gsus4",
                min="Am7 Fmaj7 Cadd9 Gsus4 | Am Em7 Fmaj7 Cadd9 | Fmaj7 Gsus4 Am7 Em7"),
    "rock": dict(bpm=(104, 148), bars="4/4", div=2, hits=["XxxXxxXx", "X.xX.xX.", "xxxxxxxx"], bass=["RRRRRRRR", "R.RR.RR."], kit={36: "X.x..xX.", 38: "..X...X.", 42: "xxxxxxxx", 49: "g......."},
                 band=[[(29, "strum"), (27, "pick")], [(30, "hits"), (18, "hold")], [(29, "strum")]], bassist=[34, 33], lead=[30, 29],
                 maj="C Bb Fadd9 C | Csus4,C F Am7 G | C Eb Bb F | Gsus4 F C C | Cadd9 Bb Fsus2 G",
                 min="Am7 Fsus2 Cadd9 Gsus4 | Am Dm7 F Esus4,E | Am G Dsus2 F"),
    "blues": dict(bpm=(66, 112), bars="4/4", div=2, swing=True, hits=["X.X.X.X.", "X..x..X.", "X...X..x"], bass=["R.5.O.5.", "R.R.5.O."], kit={36: "X...x...", 38: "..X...X.", 51: "x.xxx.xx"},
                  band=[[(26, "hits"), (0, "hits")], [(27, "strum"), (16, "hold")]], bassist=[32, 33], lead=[22, 65],
                  maj="C7 F7 C7 C7 F7 F7 C7 Am7 Dm7 G7 Cmaj7 G7 | C7 Em7,A7 Dm7 G7 | Cmaj7 C7 F7 Fm7 Em7 A7 Dm7 G7 | C7 Bb7 F7 C7 Gsus4 G7 C7 C7",
                  min="Am7 Dm7 Am7 Am7 Dm7 Dm7 Am7 Fmaj7 Bdim E7 Am7 E7 | Am7 Am7 Fmaj7 E7 | Am7 C7 Dm7 E7"),
    "jazz": dict(bpm=(96, 208), bars="4/4", div=2, swing=True, hits=["X..x....", "..X..x..", "X.....x."], bass=["R.5.O.5.", "R.3.5.3."], kit={51: "x.xxx.xx", 44: "..x...x.", 36: "g.g.g.g."},
                 band=[[(0, "hits")], [(26, "hits")], [(4, "hits"), (26, "hits")]], bassist=[32], drumkit=32, lead=[66, 56, 11],
                 maj="Dm7 G7 Cmaj7 Am7 Fmaj7 Em7,A7 Dm7,G7 Cmaj7 | Fmaj7 Fm7 Em7 A7 Dm7 G7 Cmaj7 Cmaj7 | Cmaj7 Ebdim Dm7 G7 | Cmaj7 Gm7,C7 Fmaj7 Bb7 | Em7 Am7 Dm7 Gsus4,G7",
                 min="Am7 F7 Bdim E7 | Dm7 G7 Cmaj7 Fmaj7 Bdim E7 Am7 A7 | Am7 Gm7,C7 Fmaj7 E7"),
    "bossa_samba": dict(bpm=(108, 176), bars="4/4", div=2, hits=["X..x..X.", ".X..X.X.", "X.x..X.x"], bass=["R..5R..5", "R.5.R.5."], kit={36: "x..xx..x", 37: "x..x..x.", 70: "xxxxxxxx"},
                        band=[[(24, "hits")], [(24, "pick"), (0, "hits")], [(24, "hits"), (4, "hits")]], bassist=[32], lead=[73, 65, 11],
                        maj="Cmaj7 D7 Dm7 G7 | Cmaj7 C#dim Dm7 G7 Em7 A7 Dm7 G7 | Fmaj7 Bb7 Em7 Am7 | Cmaj7 Fm7 Cmaj7 Fm7,Bb7 | Dm7 Gsus4 Cmaj7 Am7",
                        min="Am7 Bdim,E7 Am7 Dm7 | Am7 Dm7 Fmaj7 E7 | Dm7 G7 Cmaj7 Bdim,E7"),
    "reggae": dict(bpm=(66, 90), bars="4/4", div=2, hits=[".x.x.x.x", "..x...x.", ".xx..xx."], bass=["R..R.5..", "R.R...5.", "..R.5.R."], kit={36: "....X...", 38: "....X...", 42: "xgxgxgxg", 37: "g..g..g."},
                   band=[[(27, "hits"), (16, "hits")], [(28, "hits"), (18, "hold")], [(0, "hits"), (27, "hits")]], bassist=[33], lead=[22, 56, 65],
                   maj="Cmaj7 Dm7 | C F Gsus4 G | Cadd9 Am7 Fmaj7 Gsus4 | C Em7 F Dm7 | Fmaj7 Em7 Dm7 C",
                   min="Am7 Dm7 Em7 Dm7 | Am7 G Fmaj7 G | Dm7 Am7 Dm7 E7"),
    "gospel_rnb": dict(bpm=(58, 96), bars="4/4", div=4, hits=["X.....x...X.....", "X..x..X.....X...", "X.......X..x..X."], bass=["R.....R...5.....", "R..R......R...5.", "R.......R..5...."],
                       kit={36: "X.....x...x.....", 38: "....X.......X...", 42: "x.xgx.xgx.xgx.xg"}, band=[[(4, "hits"), (16, "hold")], [(0, "hits"), (18, "hold")], [(5, "hits"), (27, "pick")]], bassist=[33, 36], lead=[65, 52],
                       maj="Cmaj7 Em7 Fmaj7 Gsus4,G7 | Fmaj7 Em7,A7 Dm7 Gsus4 | C C7 Fmaj7 Fm7 | Cmaj7 Bdim,E7 Am7 Gm7,C7 | Fadd9 G/B,Em7 Am7 Dm7,Gsus4",
                       min="Am7 Dm7 Gsus4,G7 Cmaj7 | Fmaj7 E7 Am7 D7 | Dm7 Em7 Fmaj7 Am7"),
    "latin": dict(bpm=(84, 116), bars="4/4", div=4, hits=["X..x..x...x.x...", "x.xx.xx.x.xx.xx.", "X..X..X...X..X.."], bass=["R.....5.....O...", "R..R..5...5.O..."],
                  kit={56: "x...x...x...x...", 63: "x.gxx.g.x.gxx.gx", 64: "..x...xx..x...xx", 75: "x..x..x...x.x...", 36: "X.......x......."},
                  band=[[(0, "hits")], [(0, "hits"), (24, "strum")], [(61, "hits"), (0, "hits")]], bassist=[32, 33], lead=[56, 73],
                  maj="C F Gsus4,G7 C | Cmaj7 Am7 Dm7 G7 Em7 Am7 Fmaj7 Gsus4 | Dm7 G7 Cadd9 Fmaj7 | C C7 Fmaj7 G7",
                  min="Am7 Dm7 G Cmaj7 | Am7 D7 Fmaj7 E7 | Am Dm7 E7 Fmaj7 | Dm7 Am7 Esus4,E7 Am7"),
    "afrobeat": dict(bpm=(96, 120), bars="4/4", div=4, hits=["x..x..x.x..x..x.", "..x..x..x.x..x..", "x.x..x.x..x.x..."], bass=["R..R..R.....5.R.", "R.....R.R..5....", "R.R...5...R....."],
                     kit={36: "X..x..x.X..x....", 38: "....g..x....x..g", 42: "x.xxx.xxx.xxx.xx", 63: "g.x..xg...x..xg.", 70: "xgxgxgxgxgxgxgxg"},
                     band=[[(28, "hits"), (16, "hold")], [(27, "pick"), (4, "hits")], [(28, "hits"), (61, "hits")]], bassist=[33, 34], lead=[65, 56],
                     maj="Fmaj7 Em7 Am7 Am7 | Cmaj7 Am7 Fmaj7 Dm7 | Cadd9 Fadd9 Am7 G | Fmaj7 G Em7 Am7",
                     min="Am7 Dm7 Fmaj7 Dm7 | Am7 Fmaj7 Dm7 Em7 | Am7 Am7 Gsus4 Fmaj7 | Dm7 Dm7 Am7 Asus4"),
    "electronic": dict(bpm=(112, 136), bars="4/4", div=4, hits=["..x...x...x...x.", "X..X..X.X..X..X.", "x.x.x.x.x.x.x.x."], bass=["..R...R...R...R.", "RRRRRRRRRRRRRRRR", "R..R..R.R..R..R."],
                       kit={36: "X...X...X...X...", 39: "....X.......X...", 46: "..x...x...x...x.", 42: "x.xxx.xxx.xxx.xx"}, band=[[(81, "hits"), (89, "hold")], [(90, "hits")], [(50, "hold"), (81, "arp")]], bassist=[38, 39], drumkit=25, lead=[80, 81],
                       maj="Fmaj7 G Am7 Em7 | Cadd9 Gsus4 Fmaj7 Am7 | Fadd9 Cadd9 G Am7 | Dm7 Fmaj7 Cmaj7 Gsus4",
                       min="Am7 Fmaj7 Cadd9 G | Am7 Cmaj7 Em7 Dm7 | Asus2 Fmaj7 Am7 Gsus4 | Fmaj7 Fmaj7 Am7 Em7"),
    "country_folk": dict(bpm=(76, 132), bars="4/4", div=2, hits=["X.X.X.X.", "X..XX.XX", "X.XX.XX."], bass=["R...5...", "R...5.R."], kit={36: "X...X...", 38: "..x...x.", 42: "g.g.g.g."},
                         band=[[(25, "strum")], [(25, "pick")], [(25, "strum"), (105, "arp")]], bassist=[32, 33], lead=[40, 22, 110],
                         maj="Cadd9 G/B Am7 Fadd9 | C Csus4,C F Gsus4,G | Cadd9 Cadd9 G Dsus4,D | F C/E Dm7 G7 | C Am7 Dsus2 G",
                         min="Am7 Cadd9 G Dsus4,D | Am Fmaj7 C Em7 | Asus2 Am G Fadd9"),
    "bollywood": dict(bpm=(80, 120), bars="4/4", div=4, hits=["X.....X.....X...", "X...x...X...x.x.", "X..x..X..x..X.x."], bass=["R.....R...5.....", "R.......R.....5."],
                      kit={64: "X..x....X..x....", 60: "...x..xx...x..xx", 62: "g.g.g.g.g.g.g.g.", 54: "....x.......x..."}, band=[[(48, "hold"), (25, "strum")], [(48, "hold"), (21, "hits")], [(24, "pick"), (50, "hold")]], bassist=[33], lead=[73, 104, 40],
                      maj="Cadd9 Am7 Dm7 Gsus4,G | Fmaj7 Em7 Dm7 Cadd9 | C Em7 Am7 Fadd9 | C Gm7,C7 Fmaj7 Fm",
                      min="Am7 Fmaj7 G Dm7 | Am Dm7 G Cmaj7 Fmaj7 Bdim E7 Am | Am7 Gsus4 Fmaj7 Esus4,E7 | Dm7 Gsus4 Cadd9 Am"),
    "waltz_68": dict(bpm=(84, 168), bars="3/4", div=2, hits=["X.x.x.", "X...x.", "X.xxx."], bass=["R.....", "R...5."], kit={36: "X.....", 38: "..x.x.", 42: "x.x.x."},
                     band=[[(0, "hits")], [(25, "strum"), (21, "hold")], [(24, "pick")], [(48, "hold"), (0, "hits")]], bassist=[32, 33], lead=[40, 73, 21],
                     maj="Cmaj7 Am7 Fmaj7 G7 | Cadd9 Em7 F Gsus4,G | C G7 G7 C | Fmaj7 C/E Dm7 Cmaj7 | C Am7 Fadd9 Gsus4",
                     min="Am7 Dm7 E7 Am | Am Fmaj7 Cadd9 G | Dm7 Am7 Fmaj7 Esus4,E"),
}
SIX_EIGHT = dict(bpm=(46, 76), div=3, hits=["X.xX.x", "XxxXxx", "X..X.x"], bass=["R..R..", "R..5.."], kit={36: "X..x..", 38: "...X..", 42: "xgxxgx"})  # every second waltz_68 song; the beat is a dotted quarter


def lines(genre: str) -> list[tuple[bool, list[str]]]:
    return [(mode == "maj", p.split()) for mode in ("maj", "min") for p in GENRES[genre][mode].split("|")]


def setup(genre: str, number: int) -> dict:
    """What song `number` of a genre is: spread evenly over keys, tempos, patterns and soundfonts, not drawn at random."""
    g, at = GENRES[genre], list(GENRES).index(genre)
    rng = np.random.default_rng([SEED, at, number])
    pool = lines(genre)
    major, first = pool[number % len(pool)]
    same = [p for m, p in pool if m == major and p != first]
    six = genre == "waltz_68" and number % 2 == 1
    low, high = (SIX_EIGHT if six else g)["bpm"]
    step = (number * 7 % SONGS + rng.uniform(0.2, 0.8)) / SONGS  # each song has its own slice of the tempo range
    return {"genre": genre, "number": number, "major": major, "tonic": (number * 5 + at * 7) % 12, "a": first, "b": same[int(rng.integers(len(same)))],
            "meter": "6/8" if six else g["bars"], "bpm": round(float(low * (high / low) ** step), 1), "font": (number // 2 + number) % 2, "seed": [SEED, at, number]}


def compose(s: dict) -> dict:
    rng = np.random.default_rng([*s["seed"], 1])
    bpb = {"4/4": 4, "3/4": 3, "6/8": 2}[s["meter"]]
    shift = s["tonic"] if s["major"] else s["tonic"] - 9
    n = int(SECONDS / 60 * s["bpm"] * 1.2) + 3 * bpb
    periods = 60 / s["bpm"] * (1 + rng.normal(0, 0.003, n))
    beats = 0.4 + np.concatenate([[0], np.cumsum(periods)])
    chords, bar, plan = [], 0, (s["a"] * 2 + s["b"]) * 100
    while (bar + 1) * bpb < n:
        cuts = [int(round(x)) for x in np.concatenate([[0], np.cumsum([w for _, w in T.bars_of(plan[bar])])]) * bpb]
        for (name, _), i, j in zip(T.bars_of(plan[bar]), cuts, cuts[1:]):
            root, q, bass = T.parse(name)
            chord = [(root + shift) % 12, q, (bass + shift) % 12]
            if chords and chords[-1][2:] == chord:
                chords[-1][1] = beats[bar * bpb + j]
            else:
                chords.append([beats[bar * bpb + i], beats[bar * bpb + j], *chord])
        bar += 1
    beats = beats[: bar * bpb]
    keep = beats < SECONDS + 1
    return {"chords": [c for c in chords if c[0] < SECONDS + 1], "beats": beats[keep], "downbeats": beats[keep & (np.arange(len(beats)) % bpb == 0)], "bpb": bpb, "meter": s["meter"],
            "bpm": s["bpm"], "period": 60 / s["bpm"], "pos": (np.arange(len(beats)) % bpb)[keep], "key": s["tonic"] + (0 if s["major"] else 12)}


def _hits(rng, song, pattern, div, swing, how, centre):
    """Keys, horns or a second guitar: the whole chord, close together, on the pattern's strokes."""
    ev, n = [], 0
    for t, k, step, c, first in S._strokes(song, div, swing):
        room, mark = c[1] - t, pattern[k % len(pattern)] if k >= 0 else "."
        notes, loud = S._voicing(rng, c, centre), float(rng.uniform(0.7, 0.9))
        if how == "hold":
            if first or k == 0:
                ev += [(t, room, m, 0.8 * loud) for m in notes]
        elif how == "arp":
            n = 0 if first else n + 1
            ev.append((t, min(room, 2.2 * step), notes[n % len(notes)] + 12 * (n // len(notes) % 2), loud))
        elif first or mark != ".":
            ev += [(t, min(room, step * (3.5 if mark == "X" or first else 0.9)), m, loud) for m in notes]
    return ev


def _bass(rng, song, pattern, div, swing):
    ev = []
    for t, k, step, c, first in S._strokes(song, div, swing):
        mark = "R" if first else pattern[k % len(pattern)] if k >= 0 else "."
        if mark == ".":
            continue
        low = 28 + (c[4] - 28) % 12
        third, fifth = T.Q_INTERVALS[c[3]][1], next(i for i in T.Q_INTERVALS[c[3]] if i in (6, 7, 8))
        note = {"R": low, "O": low + 12, "5": 28 + (c[2] + fifth - 28) % 12, "3": 28 + (c[2] + third - 28) % 12}[mark]
        ev.append((t, min(c[1] - t, 1.8 * step), note, float(rng.uniform(0.85, 1))))
    return ev


def _drums(rng, song, rows, div, swing):
    return [(max(0, t + float(rng.normal(0, 0.003))), 0.15, note, {"X": 1.0, "x": 0.7, "g": 0.35}[row[k % len(row)]] * float(rng.uniform(0.85, 1)))
            for t, k, *_ in S._strokes(song, div, swing) if k >= 0 for note, row in rows.items() if row[k % len(row)] != "."]


def play(s: dict, song: dict) -> tuple[list, list]:
    """-> (parts to render, the accompaniment's notes). Every label is what sounds, or this raises."""
    g = {**GENRES[s["genre"]], **(SIX_EIGHT if s["meter"] == "6/8" else {})}
    rng = np.random.default_rng([*s["seed"], 2])
    div, swing, dur = g["div"], bool(g.get("swing")), SECONDS + 0.1
    band, parts = g["band"][s["number"] % len(g["band"])], []
    s["instruments"] = [p for p, _ in band]
    for i, (program, how) in enumerate(band):
        pattern = g["hits"][int(rng.integers(len(g["hits"])))]
        if how == "strum":
            letters = "".join("." if p == "." else "U" if k % 2 and p == "x" else "D" for k, p in enumerate(pattern))
            ev = S._strum(rng, song, letters, div, swing, False, int(rng.choice([0, 0, 3, 5])), int(rng.integers(0, 5)))
        elif how == "pick":
            ev = S._pick(rng, song, min(div, 3), swing, "pimami" if s["meter"] != "4/4" else "pima", int(rng.choice([0, 0, 3])), int(rng.integers(0, 5)))
        else:
            ev = _hits(rng, song, pattern, div, swing, how, int(rng.integers(55, 62)))
        parts.append((ev, program, False, 0.9 if i == 0 else 0.65))
    bassist = int(rng.choice(g["bassist"]))
    parts.append((_bass(rng, song, g["bass"][int(rng.integers(len(g["bass"])))], div, swing), bassist, False, 1.0))
    s["instruments"].append(bassist)
    for i, _ in S.check_labels(song, [e for p in parts for e in p[0]], dur):  # what the pattern left out is struck once, as the chord starts
        a, b, *_ = song["chords"][i]
        parts[0][0].extend((a + 0.01 * j, b - a, m, 0.7) for j, m in enumerate(S._voicing(rng, song["chords"][i], 55)))
    wrong = S.check_labels(song, [e for p in parts for e in p[0]], dur)
    if wrong:
        raise ValueError(f"{s['genre']} {s['number']}: labels are not what is played: {wrong[:3]}")
    accompaniment = [e for p in parts for e in p[0]]
    parts.append((_drums(rng, song, g["kit"], div, swing), g.get("drumkit", 0), True, 0.7))
    if s["number"] % 4 < 2:  # a melody: real songs have notes on top that aren't in the chord
        lead = int(rng.choice(g["lead"]))
        parts.append((S.melody(rng, song, dur, 64, 82), lead, False, 0.7))
        s["instruments"].append(lead)
    return parts, accompaniment


def make(s: dict, fonts: list[str]) -> tuple[np.ndarray, dict]:
    import tinysoundfont
    song = compose(s)
    parts, _ = play(s, song)
    synth = tinysoundfont.Synth(samplerate=F.SR, gain=-6)
    S._synth_cache["synth"] = synth, synth.sfload(fonts[s["font"]])
    try:
        # Instruments of a soundfont are not equally loud, so the mix is set here: chords 0 and -4 dB, bass +2, drums -2, melody -1.
        chords = next(i for i, part in enumerate(parts) if part[2]) - 1  # the order is: chords, bass, drums, melody
        y = np.zeros(int(SECONDS * F.SR) + 1, np.float32)
        for i, part in enumerate(parts):
            z = S.render_sf([part], SECONDS, 0.0)
            level = (0 if i == 0 else -4) if i < chords else 2 if i == chords else -2 if part[2] else -1
            y += z / S._rms(z) * 10 ** (level / 20)
    finally:
        S._synth_cache.pop("synth")
    return y[: int(SECONDS * F.SR)] / (np.abs(y).max() + 1e-9) * 0.9, song


def name(s: dict) -> str:
    return f"{s['genre']}_{s['number']:02d}"


def labels(song: dict) -> list:
    return [[round(float(a), 3), round(float(min(b, SECONDS)), 3), S.NAMES[r] + S.SUFFIX[q] + (f"/{S.NAMES[bs]}" if bs != r else "")] for a, b, r, q, bs in song["chords"] if a < SECONDS]


def sha(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def _job(job):
    import soundfile as sf
    s, fonts, out = job
    y, song = make(s, fonts)
    base = os.path.join(out, name(s))
    sf.write(base + ".flac", y, F.SR)
    with open(base + ".json", "w", encoding="utf-8", newline="\n") as f:
        json.dump({"purpose": PURPOSE, "song": name(s), "genre": s["genre"], "chords": labels(song)}, f)
    kept = {k: v for k, v in s.items() if k not in ("seed", "number", "major", "tonic", "a", "b")}
    return {"song": name(s), **kept, "key": S.NAMES[s["tonic"]] + (" major" if s["major"] else " minor"), "a": " ".join(s["a"]), "b": " ".join(s["b"]),
            "font": os.path.basename(fonts[s["font"]]), "audio_sha256": sha(base + ".flac"), "labels_sha256": sha(base + ".json")}


def verify(folder: str, manifest: str = MANIFEST) -> list[dict]:
    """The locked songs, or an error when a file is missing or was changed."""
    with open(manifest, encoding="utf-8") as f:
        songs = json.load(f)["songs"]
    for s in songs:
        for end, key in ((".flac", "audio_sha256"), (".json", "labels_sha256")):
            path = os.path.join(folder, s["song"] + end)
            if not os.path.exists(path) or sha(path) != s[key]:
                raise ValueError(f"{s['song']}{end} is not the locked file")
    return songs


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=["make", "check"])
    p.add_argument("--out", required=True)
    p.add_argument("--fonts", nargs=2)
    p.add_argument("--workers", type=int, default=os.cpu_count())
    a = p.parse_args()
    if a.what == "check":
        print(len(verify(a.out)), "songs, all as locked")
        return
    os.makedirs(a.out, exist_ok=True)
    with Pool(a.workers) as pool:
        songs = pool.map(_job, [(setup(g, i), a.fonts, a.out) for g in GENRES for i in range(SONGS)], 1)
    with open(MANIFEST, "w", encoding="utf-8", newline="\n") as f:
        json.dump({"purpose": PURPOSE, "made": "2026-12-29", "seconds": SECONDS, "fonts": [{"file": os.path.basename(x), "sha256": sha(x)} for x in a.fonts], "songs": songs}, f, indent=1)
    print(len(songs), "songs")


if __name__ == "__main__":
    main()
