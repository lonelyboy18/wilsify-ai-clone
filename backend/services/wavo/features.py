"""
Audio -> log variable-Q spectrogram, shared by training and by the production engine.

It is a plain FFT plus one kernel matrix (numpy/scipy only), so it is fast on a CPU and does
not depend on the librosa version. Layout: 36 bins per octave, hop 512 at 22.05 kHz (23.2 ms).

    log_vqt(y)            -> (tuning_semitones, uint8 array (N_STORE, frames))
    model_input(stored)   -> float32 array (N_BINS, frames), C1..B6

N_STORE has half an octave of spare bins on each side, so training can transpose a clip by
-6..+5 semitones just by moving the window.

The filters are a little wider than strict constant-Q at the bottom (GAMMA): a true C1 filter
at 36 bins/octave is 1.6 s long and would smear every chord change.
"""
from functools import lru_cache

import numpy as np
from scipy import fft as sfft
from scipy import sparse

SR = 22050
HOP = 512
FPS = SR / HOP
BPO = 36
N_BINS = 216
MARGIN = 18
N_STORE = N_BINS + 2 * MARGIN
N_FFT = 8192
GAMMA = 3.0
FMIN = 32.70319566257483 * 2 ** (-MARGIN / BPO)
DB_RANGE = 80.0


@lru_cache(maxsize=32)
def _kernel(tuning_cents: int) -> sparse.csr_matrix:
    alpha = 2 ** (1 / BPO) - 1
    freqs = FMIN * 2 ** (np.arange(N_STORE) / BPO + tuning_cents / 1200)
    rows = []
    for f in freqs:
        length = min(N_FFT, SR / (alpha * f + GAMMA) * 1.5)
        n = int(length) // 2 * 2
        t = np.arange(-n // 2, n // 2)
        win = np.hanning(n + 2)[1:-1]
        k = np.zeros(N_FFT, dtype=np.complex128)
        k[N_FFT // 2 + t] = win / win.sum() * np.exp(2j * np.pi * f * t / SR)
        spec = np.conj(np.fft.fft(k))[: N_FFT // 2 + 1]
        spec[np.abs(spec) < 0.01 * np.abs(spec).max()] = 0
        rows.append(sparse.csr_matrix(spec[None].astype(np.complex64)))
    return sparse.vstack(rows).tocsr()


def _stft(y: np.ndarray) -> np.ndarray:
    pad = np.pad(y.astype(np.float32), N_FFT // 2)
    frames = np.lib.stride_tricks.sliding_window_view(pad, N_FFT)[::HOP]
    return frames


def estimate_tuning(y: np.ndarray, max_frames: int = 300) -> float:
    """Offset from A440 in semitones, -0.5..0.5 (peak-interpolated, magnitude-weighted)."""
    frames = _stft(y)
    if len(frames) > max_frames:
        frames = frames[np.linspace(0, len(frames) - 1, max_frames).astype(int)]
    S = np.abs(sfft.rfft(frames * np.hanning(N_FFT).astype(np.float32), axis=1, workers=-1))
    lo, hi = int(80 * N_FFT / SR), int(1600 * N_FFT / SR)
    a, b, c = S[:, lo - 1:hi - 1], S[:, lo:hi], S[:, lo + 1:hi + 1]
    peak = (b > a) & (b >= c) & (b > 0.1 * b.max(axis=1, keepdims=True)) & (b > 1e-6)
    if not peak.any():
        return 0.0
    la, lb, lc = (np.log(v[peak] + 1e-9) for v in (a, b, c))
    shift = 0.5 * (la - lc) / (la - 2 * lb + lc - 1e-12)
    f = (np.nonzero(peak)[1] + lo + np.clip(shift, -0.5, 0.5)) * SR / N_FFT
    dev = 12 * np.log2(f / 440.0)
    z = (np.sqrt(b[peak]) * np.exp(2j * np.pi * dev)).sum()
    return float(np.angle(z) / (2 * np.pi))


def log_vqt(y: np.ndarray, tuning: float | None = None) -> tuple[float, np.ndarray]:
    """y: mono float audio at SR."""
    if tuning is None:
        tuning = estimate_tuning(y)
    kernel = _kernel(int(round(tuning * 100 / 2) * 2))
    frames = _stft(y)
    out = np.empty((N_STORE, len(frames)), dtype=np.float32)
    for s in range(0, len(frames), 512):
        spec = sfft.rfft(frames[s: s + 512], axis=1, workers=-1)
        out[:, s: s + 512] = np.abs(kernel @ spec.T)
    db = 20 * np.log10(out + 1e-7)
    ref = np.percentile(db.max(axis=0), 95)
    stored = np.clip((db - ref) / DB_RANGE + 1.0, 0, 1.1) * (255 / 1.1)
    return tuning, stored.round().astype(np.uint8)


def model_input(stored: np.ndarray, semitones: int = 0) -> np.ndarray:
    """Window C1..B6; semitones > 0 makes the clip sound that much higher."""
    start = MARGIN - 3 * semitones
    return stored[start: start + N_BINS].astype(np.float32) * (1.1 / 255)
