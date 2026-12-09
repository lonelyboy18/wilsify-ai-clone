"""Synthetic grooves in 4/4, 3/4 and 6/8 (with optional pickup) for the rhythm/meter tests. No samples, no models."""

import numpy as np

SR = 22050
CHORDS = {"C": [48, 60, 64, 67], "G": [43, 59, 62, 67], "Am": [45, 60, 64, 69], "F": [41, 60, 65, 69],
          "D": [38, 57, 62, 66], "Em": [40, 59, 64, 67], "Bb": [46, 58, 62, 65], "Gm": [43, 58, 62, 67],
          "Eb": [39, 58, 63, 67]}


def hz(m):
    return 440.0 * 2 ** ((m - 69) / 12)


def tone(midi, seconds, level=1.0, decay=2.0, sr=SR):
    t = np.arange(int(seconds * sr)) / sr
    y = sum((0.6 ** (k - 1)) * np.sin(2 * np.pi * hz(midi) * k * t) for k in range(1, 5))
    n = min(y.size, int(0.02 * sr))
    y[-n:] *= np.linspace(1, 0, n)
    return level * y * np.exp(-t * decay)


def kick(sr=SR, level=1.0):
    k = np.arange(int(0.12 * sr))
    return level * np.sin(2 * np.pi * 60 * k / sr) * np.exp(-k / (0.03 * sr))


def hat(sr=SR, level=0.3, seed=0):
    rng = np.random.default_rng(seed)
    k = np.arange(int(0.04 * sr))
    return level * rng.standard_normal(k.size) * np.exp(-k / (0.008 * sr))


def groove(meter="4/4", bpm=120.0, chords=("C", "G", "Am", "F"), repeats=3, pickup=False, sr=SR):
    """
    Bars of `meter`: a chord (bass + pad) at each bar start, a strong kick on beat 1, lighter
    chord stabs on the other beats (the 6/8 bar has a medium accent on its 4th eighth). With
    `pickup`, one melody note sounds one beat before bar 1. Returns (audio, bar1_time, beat_seconds).
    """
    per_bar = {"4/4": 4, "3/4": 3, "6/8": 6}[meter]
    beat = 60.0 / bpm
    lead = beat if pickup else 0.0
    bars = list(chords) * repeats
    total = lead + len(bars) * per_bar * beat + 1.0
    out = np.zeros(int(total * sr))

    def add(t, sig):
        a = int(t * sr)
        b = min(out.size, a + sig.size)
        out[a:b] += sig[: b - a]
    if pickup:
        add(0.0, tone(76, beat * 0.9, level=0.5))
    for i, name in enumerate(bars):
        t0 = lead + i * per_bar * beat
        notes = CHORDS[name]
        add(t0, tone(notes[0], per_bar * beat, level=1.0, decay=1.0))  # bass, held for the bar
        for k in range(per_bar):
            t = t0 + k * beat
            strong = k == 0
            medium = meter == "6/8" and k == 3
            level = 0.6 if strong else 0.4 if medium else 0.2
            for m in notes[1:]:
                add(t, tone(m, beat * 0.95, level=level, decay=4.0))
            add(t, kick(level=1.0) if strong else hat(seed=i * 10 + k))
            if medium:  # the 6/8 bar's second, weaker pulse: a kick under the hat
                add(t, kick(level=0.6))
                add(t, hat(level=0.45, seed=99))
    return (0.8 * out / np.abs(out).max()).astype(np.float32), lead, beat
