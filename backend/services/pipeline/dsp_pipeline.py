"""
DSP front end: cleaned harmonic signal -> pitch salience and three band chromagrams.

    audio (mono, any rate)
      -> resample to 22.05 kHz
      -> 28 Hz high-pass                       (rumble, DC, handling noise)
      -> HPSS: harmonic part -> pitch features; percussive part -> onset envelope
      -> kick removal on the harmonic part: while a kick hits, each 45-90 Hz STFT bin
         loses the share of its level the sidechain (drum stem when we have one, else the
         percussive part) has in it. Kick thumps are not read as bass notes, and a held
         bass note in another bin is not chopped up by them
      -> tuning estimate (reference A, e.g. 432-445 Hz recordings)
      -> 36-bin/octave CQT (C1-B7, ~11.6 ms hop), tuned to the recording
      -> spectral peak picking: only bins that are local maxima along pitch (and within
         PEAK_FLOOR_DB of the frame's loudest) count, as in HPCP; the skirts of a CQT
         filter otherwise leak 20-30 % into neighbouring semitones after log compression
      -> HPCP-style folding: 3 bins per semitone weighted 0.5 / 1 / 0.5, so pitches a
         little sharp or flat still land in the right semitone
      -> log compression (no harmonic summation: summing each pitch's harmonics also gives
         every note phantom energy a fifth below, C -> F, F -> Bb, which fakes out-of-key
         notes and pulls key and chord estimates towards the subdominant)
      -> chromagrams for three bands:
           bass   30-250 Hz     true bass note (slash chords: G/B, D/F#, Am/G)
           core   250-1200 Hz   chord voicings
           upper  1200-4200 Hz  melody, riffs, lead fills

Fast bass (for walk-ups and passing slash chords). A 36-bin CQT resolves semitones at
55 Hz only with a ~0.9 s window, so bass changes smear. Separately, a 12-bin VQT
(gamma 0, a quarter of the window) scores each candidate bass note by its overtones:
    score(p) = sqrt(S[p+12] * (S[p] + S[p+19] + S[p+24]))
The 2nd harmonic (110-330 Hz) is where short windows still separate semitones, so it
is required; the product also rejects the "fifth below" ghost of a higher note (it has
no octave partial). Measured on a synthetic bass line over a pad: 88 % of frames right
with 100 ms notes, every change seen within 28 ms (the 36-bin CQT: 33 %, up to 9 s
late). gamma > 0 (shorter low windows still) scored lower here, so gamma stays 0.

Everything returned is on one frame grid (`times`), so later stages (key tracker,
chord engine, strum detector) can index frames without resampling.

Choosing the input: analyse the full mix, or one Demucs stem. The pipeline writes
vocals / no_vocals / drums; chords should use no_vocals (vocals carry melody, not
harmony), and `drums` is used here only as the kick sidechain.

Pure numpy/scipy/librosa: no models, so it is safe to run on every request and in a
live loop. A 3-minute song takes a few seconds on a laptop CPU.
"""

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from scipy.ndimage import maximum_filter1d, uniform_filter1d
from scipy.signal import butter, sosfiltfilt

from .audio_ingest import resample, to_mono

ANALYSIS_SR = 22050
HOP = 256  # 11.6 ms at 22.05 kHz; a multiple of 2**(octaves-1) as librosa's CQT needs
BINS_PER_OCTAVE = 36
N_OCTAVES = 7
FMIN_MIDI = 24  # C1, 32.7 Hz
N_PITCHES = 12 * N_OCTAVES  # MIDI 24..107

HIGHPASS_HZ = 28.0
KICK_LOW_HZ = 45.0
KICK_HIGH_HZ = 90.0
KICK_DEPTH = 0.9  # fraction of the 45-90 Hz band removed at a full kick hit
KICK_HOLD_SECONDS = 0.09  # how long a thump rings before the gate opens again

HPSS_N_FFT = 2048
# HPSS runs on its own 23 ms grid (it outputs audio, not frames): median filtering is most of the
# DSP cost, and at hop 512 the same 360 ms kernel is half as many frames.
HPSS_HOP = 512
HPSS_KERNEL = 15  # frames at HPSS_HOP (~350 ms); longer = more strictly "sustained" harmonic part
LIVE_HPSS_KERNEL = 7  # live steps (~160 ms): windows are short

BANDS = {
    "bass": (30.0, 250.0),
    "core": (250.0, 1200.0),
    "upper": (1200.0, 4200.0),
}

PEAK_FLOOR_DB = -40.0
BAND_FLOOR_DB = -40.0  # a band this far under its own loud level counts as silent in that frame
SILENCE_DB = -60.0  # frames quieter than this (relative to full scale) are "unvoiced"
FAST_BASS_MIN_MIDI = 28  # E1, 41 Hz (bass guitar low E)
FAST_BASS_MAX_MIDI = 52  # E3; above this a note is a chord tone, not "the bass"
FAST_BASS_GAMMA = 0.0
FAST_BASS_GUARD = 3  # semitones above the range that are scored but never reported
FAST_BASS_MIN_FUNDAMENTAL = 0.15  # fundamental's linear level as a share of its octave partial's
BASS_GATE_FLOOR_DB = -48.0  # dBFS: quieter bass fundamentals are never reported
BASS_GATE_BELOW_CORE_DB = 18.0  # ... nor ones this far under the same frame's core-band level
CORE_BOTTOM_MIDI = 59  # B3, ~247 Hz: the core harmony band for the bass gate (250-1200 Hz)
CORE_TOP_MIDI = 86  # D6, ~1175 Hz

STEM_NAMES = ("mix", "no_vocals", "vocals", "drums", "bass", "other")


@dataclass
class DSPFeatures:
    sr: int
    hop: int
    times: np.ndarray  # (T,) frame centres in seconds
    tuning_semitones: float  # offset of the recording from A440, in semitones (-0.5..0.5)
    tuning_hz: float  # the recording's reference A
    pitch_salience: np.ndarray  # (84, T) MIDI 24..107, log-compressed
    chroma_bass: np.ndarray  # (12, T), C=0; each frame scaled to max 1 (0 when silent)
    chroma_core: np.ndarray  # (12, T)
    chroma_upper: np.ndarray  # (12, T)
    band_energy: dict[str, np.ndarray]  # band -> (T,) linear energy of the band's spectral peaks
    voiced: np.ndarray  # (T,) bool: harmonic content above SILENCE_DB
    onset_envelope: np.ndarray  # (T,) percussive spectral flux (strum detector input)
    bass_salience: np.ndarray  # (25, T) fast overtone bass score for MIDI 28..52
    bass_midi: np.ndarray  # (T,) int: the fast bass note, -1 where there is no clear bass
    kick_activity: np.ndarray  # (T,) 0..1, where the kick gate acted
    source: str = "mix"
    warnings: list[str] = field(default_factory=list)

    @property
    def chroma(self) -> np.ndarray:
        """Bass + core, the usual input for key and chord estimation."""
        return _normalize_frames(self.chroma_core + 0.5 * self.chroma_bass)

    @property
    def chroma_bass_fast(self) -> np.ndarray:
        """(12, T) one-hot-ish bass pitch class from the fast tracker (0 where no bass)."""
        out = np.zeros((12, self.bass_midi.size), dtype=np.float32)
        on = self.bass_midi >= 0
        out[self.bass_midi[on] % 12, np.where(on)[0]] = 1.0
        return out

    @property
    def frame_rate(self) -> float:
        return self.sr / self.hop


# ── filters ──────────────────────────────────────────────────────────────

def highpass(y: np.ndarray, sr: int, cutoff: float = HIGHPASS_HZ) -> np.ndarray:
    """4th-order zero-phase Butterworth high-pass (no time shift: timestamps stay exact)."""
    if y.size < 64:
        return y.astype(np.float32)
    sos = butter(4, cutoff, btype="highpass", fs=sr, output="sos")
    return sosfiltfilt(sos, y).astype(np.float32)


def _band(y: np.ndarray, sr: int, lo: float, hi: float) -> np.ndarray:
    sos = butter(4, [lo, hi], btype="bandpass", fs=sr, output="sos")
    return sosfiltfilt(sos, y).astype(np.float32)


def kick_envelope(sidechain: np.ndarray, sr: int, *, hold_seconds: float = KICK_HOLD_SECONDS) -> np.ndarray:
    """
    Per-sample 0..1 activity of kick hits in `sidechain` (the drum stem, or the
    percussive part of the mix): the 45-90 Hz band's envelope, compared with its own
    loud level, held for `hold_seconds` after each hit so the thump's tail is covered.
    """
    if sidechain.size < 64:
        return np.zeros(sidechain.size, dtype=np.float32)
    low = np.abs(_band(sidechain, sr, KICK_LOW_HZ, KICK_HIGH_HZ))
    env = uniform_filter1d(low, size=max(1, int(0.005 * sr)))  # 5 ms smoothing
    loud = float(np.percentile(env, 99))
    if loud < 1e-5:
        return np.zeros(sidechain.size, dtype=np.float32)
    activity = np.clip((env / loud - 0.1) / 0.4, 0.0, 1.0)  # >= 50 % of a loud hit counts fully
    return maximum_filter1d(activity, size=max(1, int(hold_seconds * sr)), origin=0).astype(np.float32)


def remove_kick(y: np.ndarray, sr: int, sidechain: np.ndarray, activity: np.ndarray,
                depth: float = KICK_DEPTH) -> np.ndarray:
    """
    Soft spectral subtraction in the 45-90 Hz band, only while a kick hits: each STFT bin
    loses the share of its magnitude that the sidechain (drum stem / percussive part) has
    there. A bass note in a different bin keeps its level, so it is not chopped up by the
    kicks (a plain gated notch does chop it, and the chroma then reads the pulsing as
    extra notes).
    """
    import librosa

    if y.size < 64 or not np.any(activity > 0):
        return y
    n_fft = 4096  # 5.4 Hz bins at 22.05 kHz: a 55 Hz bass note and a 70 Hz kick land apart
    hop = n_fft // 4
    Y = librosa.stft(y, n_fft=n_fft, hop_length=hop)
    S = np.abs(librosa.stft(sidechain[: y.size], n_fft=n_fft, hop_length=hop))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    rows = (freqs >= KICK_LOW_HZ) & (freqs <= KICK_HIGH_HZ)
    gate = activity[: y.size]
    gate = np.pad(gate, (0, max(0, Y.shape[1] * hop - gate.size)))
    gate_frames = np.array([gate[max(0, i * hop - hop // 2): i * hop + hop // 2 + 1].max(initial=0.0)
                            for i in range(Y.shape[1])])
    mag = np.abs(Y[rows]) + 1e-9
    mask = np.clip(1.0 - depth * gate_frames * np.minimum(S[rows] / mag, 1.0), 1.0 - depth, 1.0)
    Y[rows] *= mask
    return librosa.istft(Y, hop_length=hop, length=y.size).astype(np.float32)


# ── pitch features ───────────────────────────────────────────────────────

def _normalize_frames(c: np.ndarray) -> np.ndarray:
    peak = c.max(axis=0, keepdims=True)
    return np.where(peak > 1e-9, c / np.maximum(peak, 1e-9), 0.0).astype(np.float32)


def peak_pick(cqt_mag: np.ndarray, floor_db: float = PEAK_FLOOR_DB) -> np.ndarray:
    """Zeroes every bin that is not a local maximum along pitch, or is far below the frame's peak."""
    up = np.vstack([cqt_mag[1:], np.zeros((1, cqt_mag.shape[1]))])
    down = np.vstack([np.zeros((1, cqt_mag.shape[1])), cqt_mag[:-1]])
    floor = cqt_mag.max(axis=0, keepdims=True) * 10.0 ** (floor_db / 20.0)
    return np.where((cqt_mag >= up) & (cqt_mag > down) & (cqt_mag > floor), cqt_mag, 0.0)


def _hpcp_fold(cqt_mag: np.ndarray) -> np.ndarray:
    """(252, T) at 3 bins/semitone -> (84, T). Bin 3k is semitone k's centre (fmin=C1, tuned)."""
    padded = np.pad(cqt_mag, ((1, 1), (0, 0)))
    centre = padded[1:-1:3][:N_PITCHES]
    below = padded[0:-2:3][:N_PITCHES]
    above = padded[2::3][:N_PITCHES]
    return centre + 0.5 * (below + above)


def _band_rows(lo_hz: float, hi_hz: float) -> np.ndarray:
    midi = np.arange(FMIN_MIDI, FMIN_MIDI + N_PITCHES)
    hz = 440.0 * 2.0 ** ((midi - 69) / 12.0)
    return np.where((hz >= lo_hz) & (hz < hi_hz))[0]


def _fold_chroma(salience: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """Pitch rows of one band -> (12, T) chroma (C=0), each frame scaled to max 1."""
    chroma = np.zeros((12, salience.shape[1]), dtype=np.float32)
    for r in rows:
        chroma[(FMIN_MIDI + r) % 12] += salience[r]
    return _normalize_frames(chroma)


def estimate_tuning(y: np.ndarray, sr: int) -> float:
    """Recording's offset from A440 in semitones (-0.5..0.5). 0 for silence."""
    import librosa

    if y.size < sr // 4 or float(np.max(np.abs(y))) < 1e-4:
        return 0.0
    t = float(librosa.estimate_tuning(y=y, sr=sr, bins_per_octave=12))
    return 0.0 if not np.isfinite(t) else t


def _empty(source: str, warnings: list[str]) -> DSPFeatures:
    z12, z = np.zeros((12, 0), np.float32), np.zeros(0, np.float32)
    return DSPFeatures(sr=ANALYSIS_SR, hop=HOP, times=z, tuning_semitones=0.0, tuning_hz=440.0,
                       pitch_salience=np.zeros((N_PITCHES, 0), np.float32), chroma_bass=z12, chroma_core=z12,
                       chroma_upper=z12, band_energy={b: z for b in BANDS}, voiced=np.zeros(0, bool),
                       onset_envelope=z, kick_activity=z, bass_salience=np.zeros((25, 0), np.float32),
                       bass_midi=np.zeros(0, np.int16), source=source, warnings=warnings)


_VQT_FULL_SCALE: Optional[float] = None


def _vqt_full_scale() -> float:
    """VQT magnitude of a full-scale (amplitude 1) sine at a bin centre: the 0 dBFS reference."""
    global _VQT_FULL_SCALE
    if _VQT_FULL_SCALE is None:
        import librosa

        f = librosa.midi_to_hz(57)
        t = np.arange(ANALYSIS_SR) / ANALYSIS_SR
        V = np.abs(librosa.vqt(np.sin(2 * np.pi * f * t).astype(np.float32), sr=ANALYSIS_SR, hop_length=HOP,
                               fmin=librosa.midi_to_hz(FAST_BASS_MIN_MIDI), n_bins=36, bins_per_octave=12,
                               gamma=FAST_BASS_GAMMA))
        _VQT_FULL_SCALE = float(V[57 - FAST_BASS_MIN_MIDI, V.shape[1] // 2])
    return _VQT_FULL_SCALE


def fast_bass(y_harm: np.ndarray, n_frames: int) -> tuple[np.ndarray, np.ndarray]:
    """(25, T) overtone bass salience for MIDI 28..52 and (T,) best bass MIDI (-1 = none)."""
    import librosa

    n_cand = FAST_BASS_MAX_MIDI - FAST_BASS_MIN_MIDI + 1
    n_scored = n_cand + FAST_BASS_GUARD  # notes just above the range are scored too, see below
    n_bins = max(n_scored + 24, CORE_TOP_MIDI - FAST_BASS_MIN_MIDI + 1)
    V = np.abs(librosa.vqt(y_harm, sr=ANALYSIS_SR, hop_length=HOP, fmin=librosa.midi_to_hz(FAST_BASS_MIN_MIDI),
                           n_bins=n_bins, bins_per_octave=12, gamma=FAST_BASS_GAMMA))
    V = np.pad(V, ((0, 0), (0, max(0, n_frames - V.shape[1]))))[:, :n_frames]
    S = np.log1p(100.0 * V / (V.max() + 1e-12))
    S = np.pad(S, ((0, 25), (0, 0)))  # room for p + 24
    Vp = np.pad(V, ((0, 25), (0, 0)))
    k = np.arange(n_scored)
    score = np.sqrt(S[k + 12] * (S[k] + S[k + 19] + S[k + 24]))
    # A bass note must also sound at its own fundamental (linear level, vs its octave partial);
    # otherwise upper notes an octave and a twelfth apart (D4 + A4 + D5 in a melody) would
    # invent a "D3" bass under a bass-less pad.
    score = np.where(Vp[k] >= FAST_BASS_MIN_FUNDAMENTAL * Vp[k + 12], score, 0.0).astype(np.float32)
    best_k = np.argmax(score, axis=0)
    cols = np.arange(score.shape[1])

    # Adaptive gate: the fundamental must reach max(-48 dBFS, this frame's core-band level - 18 dB).
    # Relative to the same frame, so quiet fingerpicking keeps its bass notes while a fixed
    # song-relative cut (the old -24 dB under the loud parts) dropped them; the absolute floor
    # keeps near-silence from producing roots.
    ref = _vqt_full_scale()
    fund_db = 20.0 * np.log10(Vp[best_k, cols] / ref + 1e-12)
    core = V[CORE_BOTTOM_MIDI - FAST_BASS_MIN_MIDI:CORE_TOP_MIDI - FAST_BASS_MIN_MIDI + 1]
    core_db = 10.0 * np.log10(((core / ref) ** 2).sum(axis=0) + 1e-24)
    gate = np.maximum(BASS_GATE_FLOOR_DB, core_db - BASS_GATE_BELOW_CORE_DB)
    # A chord tone just above the range (F3) leaks into the top candidate (E3); when a note
    # above the range wins, the lowest sound is a chord tone, not a bass line.
    present = (score.max(axis=0) > 0) & (fund_db >= gate) & (best_k < n_cand)
    midi = np.where(present, FAST_BASS_MIN_MIDI + best_k, -1).astype(np.int16)
    return score[:n_cand], midi


def analyze_signal(y: np.ndarray, sr: int, *, drums: Optional[np.ndarray] = None, source: str = "mix",
                   tuning: Optional[float] = None, hpss_kernel: int = HPSS_KERNEL) -> DSPFeatures:
    """
    `y`: the audio to analyse (mono or (n, ch)); `drums`: the drum stem at the same rate
    and length, used only as the kick sidechain. `tuning` (semitones) skips estimation,
    for a live stream that keeps one tuning once it is known; live steps also pass
    LIVE_HPSS_KERNEL, which is ~3x cheaper and separates slightly less strictly.
    """
    import librosa

    warnings: list[str] = []
    y = resample(to_mono(y), sr, ANALYSIS_SR)
    if y.size < HOP * 4:
        return _empty(source, ["Too little audio to analyse."])
    y = highpass(y, ANALYSIS_SR)

    y_harm, y_perc = librosa.effects.hpss(y, kernel_size=hpss_kernel, n_fft=HPSS_N_FFT, hop_length=HPSS_HOP)
    y_harm = np.pad(y_harm, (0, max(0, y.size - y_harm.size)))[: y.size]

    # Kick gate on the harmonic part (a long 808 or boomy kick leaks into it). The drum stem is
    # the clean sidechain; without one, the percussive half of the same HPSS stands in.
    if drums is not None:
        side = highpass(resample(to_mono(drums), sr, ANALYSIS_SR), ANALYSIS_SR)[: y.size]
        side = np.pad(side, (0, y.size - side.size))
    else:
        side = np.pad(y_perc, (0, max(0, y.size - y_perc.size)))[: y.size]
    activity = kick_envelope(side, ANALYSIS_SR)
    y_harm = remove_kick(y_harm, ANALYSIS_SR, side, activity)

    if tuning is None:
        tuning = estimate_tuning(y_harm, ANALYSIS_SR)
    tuning_hz = round(440.0 * 2.0 ** (tuning / 12.0), 2)
    if abs(tuning) > 0.15:
        warnings.append(f"The recording is tuned to A={tuning_hz:.1f} Hz; notes are read relative to that.")

    cqt = _tuned_cqt(y_harm, tuning)
    linear = _hpcp_fold(peak_pick(cqt))
    energy_db = librosa.amplitude_to_db(linear.max(axis=0) + 1e-10, ref=1.0)
    salience = np.log1p(100.0 * linear).astype(np.float32)

    chromas, energies = {}, {}
    for band, (lo, hi) in BANDS.items():
        rows = _band_rows(lo, hi)
        chromas[band] = _fold_chroma(salience, rows)
        # Linear energy of the band's peaks (before log compression, which would flatten it).
        energies[band] = (linear[rows] ** 2).sum(axis=0).astype(np.float32)

    n = salience.shape[1]
    onset = librosa.onset.onset_strength(y=y_perc, sr=ANALYSIS_SR, hop_length=HOP)
    onset = np.pad(onset, (0, max(0, n - onset.size)))[:n].astype(np.float32)
    kick_frames = activity[: n * HOP].reshape(-1, HOP).max(axis=1) if activity.size >= n * HOP else \
        np.pad(activity, (0, n * HOP - activity.size)).reshape(-1, HOP).max(axis=1)

    bass_sal, bass_midi = fast_bass(y_harm, n)
    voiced = energy_db > SILENCE_DB
    for band in BANDS:  # silent frames (whole spectrum, or just this band) carry no pitch, not noise
        e = energies[band]
        loud = float(np.percentile(e[voiced], 95)) if np.any(voiced) else 0.0
        quiet = e < loud * 10.0 ** (BAND_FLOOR_DB / 10.0)
        chromas[band][:, ~voiced | quiet] = 0.0

    return DSPFeatures(
        sr=ANALYSIS_SR, hop=HOP,
        times=librosa.frames_to_time(np.arange(n), sr=ANALYSIS_SR, hop_length=HOP).astype(np.float32),
        tuning_semitones=round(float(tuning), 3), tuning_hz=tuning_hz,
        pitch_salience=salience,
        chroma_bass=chromas["bass"], chroma_core=chromas["core"], chroma_upper=chromas["upper"],
        band_energy=energies, voiced=voiced, onset_envelope=onset,
        bass_salience=bass_sal, bass_midi=np.where(voiced, bass_midi, -1).astype(np.int16),
        kick_activity=kick_frames.astype(np.float32), source=source, warnings=warnings,
    )


def _tuned_cqt(y: np.ndarray, tuning: float) -> np.ndarray:
    """36-bin CQT from C1 with the recording's tuning applied (librosa's `tuning` is in bins)."""
    import librosa

    return np.abs(librosa.cqt(
        y=y, sr=ANALYSIS_SR, hop_length=HOP, fmin=librosa.midi_to_hz(FMIN_MIDI),
        n_bins=BINS_PER_OCTAVE * N_OCTAVES, bins_per_octave=BINS_PER_OCTAVE,
        tuning=tuning * BINS_PER_OCTAVE / 12.0,  # semitones -> bins
    ))


def analyze_stems(stem_paths: dict[str, str], *, source: str = "no_vocals", mix_path: Optional[str] = None) -> DSPFeatures:
    """
    Features for one Demucs stem (default no_vocals, the chord input) or the full mix
    (`source="mix"` with `mix_path`). The drum stem, when present, drives the kick gate.
    """
    import soundfile as sf

    if source not in STEM_NAMES:
        raise ValueError(f"source must be one of {STEM_NAMES}")
    path = mix_path if source == "mix" else stem_paths.get(source)
    if not path:
        raise ValueError(f"no audio for source {source!r}")
    y, sr = sf.read(path, dtype="float32", always_2d=True)
    drums = None
    if source != "drums" and stem_paths.get("drums"):
        d, dsr = sf.read(stem_paths["drums"], dtype="float32", always_2d=True)
        drums = resample(to_mono(d), dsr, sr)
    return analyze_signal(y, sr, drums=drums, source=source)
