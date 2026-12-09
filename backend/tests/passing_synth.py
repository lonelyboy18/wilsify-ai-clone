"""Synthetic chord progressions for the passing-chord tests: pads + a bass line, ornaments, vocal noise."""
import numpy as np

SR = 22050
BEATS = [0.5 * i for i in range(40)]  # 120 BPM

C, AM, E7, CS_DIM7, DM = [60, 64, 67], [57, 60, 64], [56, 59, 62, 64], [61, 64, 67, 70], [62, 65, 69]
D, DSUS4, DSUS2, G = [62, 66, 69], [62, 67, 69], [62, 64, 69], [55, 59, 62]


def tone(midi, seconds, harmonics=(1, .6, .4, .25), decay=1.0, level=1.0, sr=SR):
    t = np.arange(int(seconds * sr)) / sr
    f = 440 * 2 ** ((midi - 69) / 12)
    y = sum(a * np.sin(2 * np.pi * f * k * t) for k, a in enumerate(harmonics, 1)) * np.exp(-t * decay) * level
    n = min(y.size, int(0.01 * sr))
    if n:
        y[-n:] *= np.linspace(1, 0, n)  # no click at the cut
    return y


def segment(pad, bass, seconds):
    y = sum(tone(m, seconds, decay=0.8) for m in pad) / len(pad) * 0.6
    if bass is not None:
        y = y + 0.6 * tone(bass, seconds, harmonics=(1, .8, .6, .4, .3), decay=1.5)
    return y


def progression(items):
    """[(pad notes, bass midi or None, seconds), ...] -> float32 audio."""
    return np.concatenate([segment(p, b, d) for p, b, d in items]).astype(np.float32)


def held_g(seconds_each=2.0, times=3):
    """G (G2 bass) re-strummed every 2 s, as a held chord rings."""
    return np.concatenate([segment(G, 43, seconds_each) for _ in range(times)])


def with_ornaments(held, seed, level, first=0.3, step=0.45, notes=(69, 72, 76, 77, 64, 65, 60, 57)):
    """150 ms single melody notes over `held` at random pitches."""
    rng = np.random.default_rng(seed)
    orn = np.zeros_like(held)
    for t in np.arange(first, held.size / SR - 0.4, step):
        a = int(t * SR)
        s = tone(int(rng.choice(notes)), 0.15, decay=6, level=level)
        orn[a:a + s.size] += s[:orn.size - a]
    return (held + orn).astype(np.float32)


def with_vocal_noise(held, seed=1, step=0.7):
    """150 ms breathy formant-filtered noise bursts (a singer's consonants and breaths)."""
    from scipy.signal import lfilter

    rng = np.random.default_rng(seed)
    out = np.zeros_like(held)
    for t in np.arange(0.3, held.size / SR - 0.4, step):
        a, n = int(t * SR), int(0.15 * SR)
        burst = rng.standard_normal(n)
        for f in (700, 1200, 2600):
            r = np.exp(-np.pi * 150 / SR)
            burst = lfilter([1 - r], [1, -2 * r * np.cos(2 * np.pi * f / SR), r * r], burst)
        out[a:a + n] += 0.4 * burst / np.abs(burst).max() * np.hanning(n)
    return (held + out).astype(np.float32)


def normalized(y):
    return (y / np.abs(y).max()).astype(np.float32)
