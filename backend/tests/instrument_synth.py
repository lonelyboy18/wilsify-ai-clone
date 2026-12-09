"""Synthetic plucked strings, strums and piano chords for the phase 2 tests. No samples, no models."""

import numpy as np

SR = 22050
GUITAR_G = [43, 47, 50, 55, 59, 67]  # open G chord, low to high (3 2 0 0 0 3)


def hz(m):
    return 440.0 * 2 ** ((m - 69) / 12)


def string(midi, seconds=1.0, sr=SR, bright=1.0, seed=0):
    """A plucked string: decaying harmonics (upper ones die faster) plus a 3 ms pick click."""
    t = np.arange(int(seconds * sr)) / sr
    f = hz(midi)
    y = np.zeros_like(t)
    for k in range(1, 9):
        if f * k > sr / 2.5:
            break
        y += (bright ** (k - 1)) * (0.7 ** (k - 1)) * np.sin(2 * np.pi * f * k * t) * np.exp(-t * (1.5 + 0.8 * k))
    rng = np.random.default_rng(seed + midi)
    n = int(0.003 * sr)
    y[:n] += 0.3 * rng.standard_normal(n) * np.linspace(1, 0, n)
    return y


def strum(notes, *, direction="down", gap=0.007, seconds=0.6, sr=SR, level=1.0):
    """Strings struck one after another, `gap` apart: low->high for a downstroke, high->low for up."""
    order = notes if direction == "down" else notes[::-1]
    out = np.zeros(int((seconds + gap * len(notes)) * sr))
    for i, m in enumerate(order):
        s = fade(string(m, seconds, sr), sr)
        a = int(i * gap * sr)
        out[a:a + s.size] += s
    return level * out


def piano_chord(notes, seconds=0.6, sr=SR):
    """All notes at once with a sharp hammer attack (no sweep)."""
    t = np.arange(int(seconds * sr)) / sr
    y = sum(sum((0.6 ** (k - 1)) * np.sin(2 * np.pi * hz(m) * k * t) for k in range(1, 6)) for m in notes)
    return fade(y * np.exp(-t * 3.0) * np.minimum(1.0, t / 0.001), sr)


def fade(sig, sr=SR, seconds=0.03):
    """Fades a note's tail out, so cutting it off does not click (a click is an attack)."""
    n = min(sig.size, int(seconds * sr))
    out = sig.copy()
    out[-n:] *= np.linspace(1, 0, n)
    return out


def place(events, total, sr=SR):
    """Mixes (start_seconds, signal) pairs into one track of `total` seconds."""
    out = np.zeros(int(total * sr))
    for start, sig in events:
        sig = fade(sig, sr)
        a = int(start * sr)
        b = min(out.size, a + sig.size)
        out[a:b] += sig[: b - a]
    return (0.8 * out / np.abs(out).max()).astype(np.float32)
