"""
Every strum, pluck and key attack, including repeated strums on an unchanged chord.

Input: the pitched instruments' signal. With Demucs stems that is no_vocals - drums
(the pipeline keeps vocals / no_vocals / drums; the two subtract sample-exactly), so
kicks and snares are not counted as strums. A plain mix also works, with drums included.

Detection, on the same 11.6 ms grid as dsp_pipeline (22.05 kHz, hop 256):
  * spectral flux: rise of log magnitude summed over bins (any new energy);
  * HFC (high-frequency content): rise of sum(k * |X_k|^2), which leans on the bright
    pick/hammer noise of an attack and ignores slow swells;
  * novelty = both, normalised; peaks above a moving median (+ a margin) and a global
    floor, at least MIN_GAP_SECONDS apart. A held chord's sustain has no peaks, so eight
    strums of one G chord give eight events.

Description of each attack, from a finer 1.45 ms analysis of its first ~50 ms:
  * time: the steepest rise of new energy near the peak (sub-frame);
  * strength 0..1: novelty peak against the song's loud attacks;
  * spread (sweep): how far apart 8 bands (75-1200 Hz) start receiving new energy. A
    strum sweeps 20-40 ms; a piano chord or a single pluck starts within ~5 ms;
  * direction: from the audio when the sweep clearly runs high -> low (an upstroke) or
    low -> high; otherwise from the beat grid, as guitarists strum: down on the beat, up
    on the "and" (16th feel: down on 0 and 1/2, up on 1/4 and 3/4). Measured on synthetic
    strums, the audio reliably recognises upstrokes but seldom confirms a downstroke (a
    low string's partials reach every band at once), so with no beats most downstrokes
    have direction None, unless the spectral-tilt fallback decides (see tilt_direction).
    Each event says which source decided ("audio" / "beat_grid" / "spectral_tilt");
  * notes: how many distinct pitches start (new-energy peaks, minus their harmonics).
Articulation (the four spec labels): arpeggio_pluck (1-2 new notes), key_strike (3+ notes
starting together, no sweep), up_light (upward sweep), down_heavy (downward sweep, or a
sweep too short to judge). Direction, strength and spread are returned separately, so a
light downstroke is "down_heavy" with strength 0.3, not hidden.

These are heuristics measured on synthetic strings and keys, not a trained classifier.
"""

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from scipy.ndimage import maximum_filter1d, median_filter

from .audio_ingest import resample, to_mono

SR = 22050
HOP = 256
N_FFT = 1024

FINE_HOP = 32  # 1.45 ms: attack timing and spread
FINE_N_FFT = 256  # 11.6 ms window (its length is subtracted from the measured spread)
DIRECTION_HOP = 32
DIRECTION_N_FFT = 1024  # 21.5 Hz bins: string fundamentals land in separate bands
DIRECTION_BANDS = 8
DIRECTION_BAND_LEVEL = 0.05
DIRECTION_MIN_RHO = 0.7  # rank correlation of band frequency vs arrival time
BAND_ARRIVAL_LEVEL = 0.25  # a band "arrives" at this share of its own peak new energy

THRESHOLD_SECONDS = 0.5  # moving-median window
THRESHOLD_DELTA = 0.08
GLOBAL_FLOOR = 0.1  # share of the song's loud novelty
MIN_GAP_SECONDS = 0.05
MASK_SECONDS = 0.1  # 16th-note strums at 120 BPM are 125 ms apart
MASK_RATIO = 0.5
PEAK_RADIUS = 2  # frames either side

ATTACK_SECONDS = 0.05
REFINE_BEFORE_SECONDS = 0.015  # the attack starts at most this far before its novelty peak
SPREAD_LEVEL = 0.3  # new energy above this share of its peak counts as "still arriving"
SWEEP_MIN_SECONDS = 0.008  # shorter attacks have no measurable direction
PLUCK_MAX_NOTES = 2
NOTE_PEAK_LEVEL = 0.2

ARTICULATIONS = ("down_heavy", "up_light", "arpeggio_pluck", "key_strike")
GRID_TOLERANCE = 0.1  # of a beat
TILT_SECONDS = 0.025
TILT_LATER = 0.03
TILT_DOWN_BELOW = 1.2  # centroid ratio (first 25 ms / 30-55 ms); see tilt_direction
TILT_UP_ABOVE = 1.4
TILT_PRE_SUBTRACT = 0.5
SIXTEENTH_SHARE = 0.2  # share of attacks on 1/4 or 3/4 of a beat that makes the feel "16ths"


@dataclass
class StrumEvent:
    time: float
    strength: float
    articulation: str
    direction: Optional[str]  # "down" | "up" | None
    spread_ms: float  # sweep: how far apart the strings/bands started
    notes: int
    direction_source: Optional[str] = None  # "audio" | "beat_grid" | "spectral_tilt" | None

    def to_dict(self) -> dict:
        return {"time": round(self.time, 3), "is_hit": True, "strength": round(self.strength, 2),
                "articulation": self.articulation, "direction": self.direction,
                "direction_source": self.direction_source,
                "spread_ms": round(self.spread_ms, 1), "notes": self.notes}


@dataclass
class StrumResult:
    events: list[StrumEvent]
    novelty: np.ndarray  # (T,) on the 11.6 ms grid
    times: np.ndarray
    warnings: list[str] = field(default_factory=list)

    def to_dicts(self) -> list[dict]:
        return [e.to_dict() for e in self.events]


def _stft_mag(y: np.ndarray, n_fft: int, hop: int) -> np.ndarray:
    import librosa

    return np.abs(librosa.stft(y, n_fft=n_fft, hop_length=hop, center=True))


def novelty_curve(y: np.ndarray) -> np.ndarray:
    """(T,) 0..~1 attack novelty (flux + HFC) on the HOP grid."""
    mag = _stft_mag(y, N_FFT, HOP)
    log = np.log1p(100.0 * mag)
    flux = np.r_[0.0, np.maximum(np.diff(log, axis=1), 0).sum(axis=0)]
    k = np.arange(mag.shape[0])[:, None]
    hfc = (k * mag ** 2).sum(axis=0)
    hfc_rise = np.r_[0.0, np.maximum(np.diff(np.log1p(hfc)), 0)]

    def norm(x):
        ref = float(np.percentile(x, 99.5)) if x.size else 0.0
        return x / ref if ref > 0 else x
    return (0.5 * norm(flux) + 0.5 * norm(hfc_rise)).astype(np.float32)


def pick_peaks(nov: np.ndarray, frame_rate: float) -> np.ndarray:
    if nov.size == 0:
        return np.zeros(0, dtype=int)
    local_max = nov >= maximum_filter1d(nov, 2 * PEAK_RADIUS + 1)
    win = max(3, int(THRESHOLD_SECONDS * frame_rate) | 1)
    adaptive = median_filter(nov, size=win) + THRESHOLD_DELTA
    loud = float(np.percentile(nov[nov > 0], 95)) if np.any(nov > 0) else 0.0
    cand = np.flatnonzero(local_max & (nov > adaptive) & (nov > GLOBAL_FLOOR * loud))
    keep: list[int] = []
    gap = MIN_GAP_SECONDS * frame_rate
    mask = MASK_SECONDS * frame_rate
    for i in cand:
        if keep and i - keep[-1] < gap:
            if nov[i] > nov[keep[-1]]:
                keep[-1] = i
            continue
        # Forward masking: a much weaker peak shortly after a strong attack is that attack's
        # ringing (strings settling, partials beating), not a new strum.
        if keep and i - keep[-1] < mask and nov[i] < MASK_RATIO * nov[keep[-1]]:
            continue
        keep.append(int(i))
    return np.array(keep, dtype=int)


def _count_new_notes(new_energy: np.ndarray, freqs: np.ndarray) -> int:
    """Distinct pitches in a new-energy spectrum: spectral peaks in 70-1400 Hz, minus harmonics and leakage."""
    band = (freqs >= 70) & (freqs <= 1400)
    spec = np.where(band, new_energy, 0.0)
    if spec.max() <= 0:
        return 0
    peaks = np.flatnonzero((spec > NOTE_PEAK_LEVEL * spec.max()) & (spec >= np.r_[0, spec[:-1]])
                           & (spec >= np.r_[spec[1:], 0]))
    level: dict[int, float] = {}
    for p in peaks:
        m = int(round(69 + 12 * np.log2(freqs[p] / 440.0)))
        level[m] = max(level.get(m, 0.0), float(spec[p]))
    # An 80 ms window's main lobe spans ~2 semitones below middle C (and one above it): a peak
    # that close to a stronger one is the same note's leakage.
    real = [m for m in level if not any(level[o] > level[m] and (abs(m - o) <= 1 or (abs(m - o) <= 2 and min(m, o) < 60))
                                        for o in level)]
    notes: list[int] = []
    for m in sorted(real):  # skip partials 2-8 of a lower note (octave, twelfth, ... three octaves)
        if any(m - n in (12, 19, 24, 28, 31, 34, 36) for n in notes):
            continue
        notes.append(m)
    return len(notes)


def _band_arrivals(seg: np.ndarray, seg_start: float, t: float) -> tuple[Optional[str], float]:
    """
    (audio direction or None, sweep seconds) for an attack at `t`. Each of DIRECTION_BANDS
    bands (75-1200 Hz) gets an arrival time: its first fine frame with BAND_ARRIVAL_LEVEL
    of its own peak new energy. Sweep = spread of the arrivals (a strum 20-40 ms, a piano
    chord or a single pluck under ~5 ms). Direction = rank correlation of band frequency
    vs arrival: strongly negative means high strings first (an upstroke). Measured on
    synthetic strums, upstrokes read clearly (rho ~ -0.8) but downstrokes do not: a low
    string's partials reach every band at once, so a downstroke rarely scores above
    DIRECTION_MIN_RHO and is usually left to the beat grid (see infer_from_grid).
    """
    import librosa

    if seg.size < DIRECTION_N_FFT:
        return None, 0.0
    mag = _stft_mag(seg, DIRECTION_N_FFT, DIRECTION_HOP)
    freqs = librosa.fft_frequencies(sr=SR, n_fft=DIRECTION_N_FFT)
    rise = np.maximum(np.diff(mag, axis=1), 0)
    ft = seg_start + (np.arange(rise.shape[1]) + 1) * DIRECTION_HOP / SR
    win = (ft >= t - 0.03) & (ft <= t + ATTACK_SECONDS + 0.03)
    if win.sum() < 4:
        return None, 0.0
    edges = np.geomspace(75.0, 1200.0, DIRECTION_BANDS + 1)
    arrivals, energies = [], []
    for lo, hi in zip(edges, edges[1:]):
        band = rise[(freqs >= lo) & (freqs < hi)][:, win].sum(axis=0)
        if band.max() <= 0:
            continue
        arrivals.append(float(ft[win][int(np.argmax(band >= BAND_ARRIVAL_LEVEL * band.max()))]))
        energies.append(float(band.sum()))
    if len(arrivals) < 3:
        return None, 0.0
    keep = np.asarray(energies) >= DIRECTION_BAND_LEVEL * max(energies)
    arr = np.asarray(arrivals)[keep]
    if arr.size < 3:
        return None, 0.0
    sweep = float(np.ptp(arr))
    if sweep < SWEEP_MIN_SECONDS:
        return None, sweep
    rho = float(np.corrcoef(np.arange(arr.size), np.argsort(np.argsort(arr)))[0, 1])
    if rho >= DIRECTION_MIN_RHO:
        return "down", sweep
    if rho <= -DIRECTION_MIN_RHO:
        return "up", sweep
    return None, sweep


def describe_attack(y: np.ndarray, t: float) -> tuple[float, Optional[str], float, int]:
    """(refined time, direction, spread seconds, new-note count) for an attack near `t`."""
    seg_start = max(0.0, t - 0.06)
    a = int(seg_start * SR)
    b = min(y.size, int((t + ATTACK_SECONDS + 0.08) * SR))
    seg = y[a:b]
    if seg.size < FINE_N_FFT:
        return t, None, 0.0, 0

    # Timing on a short window (11.6 ms): the earliest fine frame with substantial new energy
    # (a strum has small gaps between strings, so walking back from the loudest string stops late).
    mag = _stft_mag(seg, FINE_N_FFT, FINE_HOP)
    rise = np.maximum(np.diff(mag, axis=1), 0)
    total = rise.sum(axis=0)
    fine_t = seg_start + (np.arange(rise.shape[1]) + 1) * FINE_HOP / SR
    win = (fine_t >= t - REFINE_BEFORE_SECONDS) & (fine_t <= t + ATTACK_SECONDS)
    if not np.any(win) or total[win].max() <= 0:
        return t, None, 0.0, 0
    # Measured above the pre-attack level: a previous chord still ringing (and beating) has
    # new-energy blips of its own, which would otherwise start the attack too early.
    before = (fine_t >= t - 0.06) & (fine_t < t - REFINE_BEFORE_SECONDS)
    base = float(np.percentile(total[before], 90)) if np.any(before) else 0.0
    level = base + SPREAD_LEVEL * max(total[win].max() - base, 0.0)
    above = np.flatnonzero(win & (total >= level))
    # A loud ringing background (drums in a full mix) can sit above this attack's own rise;
    # then the strongest frame near the novelty peak is the best estimate.
    first = int(above[0]) if above.size else int(np.flatnonzero(win)[np.argmax(total[win])])
    onset_time = float(fine_t[first] - 0.5 * FINE_N_FFT / SR)

    direction, spread = _band_arrivals(seg, seg_start, onset_time + 0.5 * FINE_N_FFT / SR)

    # Notes: new energy over the whole attack, at a fine frequency resolution.
    long_a = max(0, int((onset_time - 0.005) * SR))
    long_b = min(y.size, int((onset_time + 0.08) * SR))
    post = y[long_a:long_b]
    pre = y[max(0, long_a - post.size):long_a]  # same length: a ringing note then looks the same in both
    notes = 0
    if post.size >= 1024:
        n_fft = 4096
        spec_post = np.abs(np.fft.rfft(post * np.hanning(post.size), n_fft)) / post.size
        spec_pre = np.abs(np.fft.rfft(pre * np.hanning(pre.size), n_fft)) / pre.size if pre.size > 1 else 0.0
        notes = _count_new_notes(np.maximum(spec_post - spec_pre, 0), np.fft.rfftfreq(n_fft, 1 / SR))
    return max(0.0, onset_time), direction, spread, notes


def _spectrum(y: np.ndarray, a: float, b: float) -> Optional[np.ndarray]:
    seg = y[max(0, int(a * SR)):max(0, int(b * SR))]
    if seg.size < 64:
        return None
    return np.abs(np.fft.rfft(seg * np.hanning(seg.size), 4096))


def _centroid(spec: Optional[np.ndarray]) -> float:
    if spec is None:
        return 0.0
    freqs = np.fft.rfftfreq(4096, 1 / SR)
    band = (freqs >= 60) & (freqs <= 5000)
    total = spec[band].sum()
    return float((freqs[band] * spec[band]).sum() / total) if total > 0 else 0.0


def tilt_direction(y: np.ndarray, onset: float) -> tuple[Optional[str], float]:
    """
    Strum direction without a beat grid, from the attack's spectral tilt: the centroid of
    its first TILT_SECONDS against the centroid of the same strum TILT_LATER later.
    An upstroke starts on the thin strings, so it opens bright and darkens as the low
    strings join (ratio well above 1); a downstroke opens on the low strings (ratio
    lower). Returns (direction or None, ratio).

    Why a ratio and not the absolute rule (a downstroke starts below 300 Hz, an upstroke
    above 1.5 kHz, slope sign): the pick click is broadband, so a downstroke's first
    25 ms measured ~870 Hz and an upstroke's ~1.4 kHz, and the click decays, so both
    slopes were negative; that rule labelled 0 of 12 synthetic strums correctly. The ratio,
    measured on synthetic strums (4 chord shapes, 3 strum speeds, 2 dynamics): isolated
    strums 34/48 right, 0 wrong; strums over a still-ringing chord 32/48 right, 3 wrong
    (6 %); the rest stay undecided (direction None). Calibrated on synthetic strings
    only: check on real recordings before trusting it.
    """
    a = max(0.0, onset - 0.01)
    seg = y[int(a * SR):int((onset + 0.05) * SR)]
    if seg.size < 64:
        return None, 0.0
    env = np.convolve(np.abs(seg), np.ones(32) / 32, "same")
    start = a + float(np.argmax(env >= 0.1 * env.max())) / SR  # the first moment with real energy
    # A chord still ringing from before pulls the first window towards its own centroid; half
    # of the spectrum just before the attack is taken off that window (all of it, or taking it
    # off both windows, over-corrects: low strings ring longest; measured below).
    before = _spectrum(y, a - TILT_SECONDS, a)
    first = _spectrum(y, start, start + TILT_SECONDS)
    second = _spectrum(y, start + TILT_LATER, start + TILT_LATER + TILT_SECONDS)
    if first is None or second is None:
        return None, 0.0
    if before is not None:
        first = np.maximum(first - TILT_PRE_SUBTRACT * before, 0)
    later = _centroid(second)
    if later <= 0:
        return None, 0.0
    ratio = _centroid(first) / later
    if ratio < TILT_DOWN_BELOW:
        return "down", ratio
    if ratio > TILT_UP_ABOVE:
        return "up", ratio
    return None, ratio


def classify(direction: Optional[str], sweep: float, notes: int, instrument: Optional[str]) -> str:
    if notes and notes <= PLUCK_MAX_NOTES:
        return "arpeggio_pluck"
    no_sweep = sweep < SWEEP_MIN_SECONDS
    if instrument == "piano" or (no_sweep and instrument not in ("guitar", "ukulele")):
        return "key_strike"
    return "up_light" if direction == "up" else "down_heavy"


def infer_from_grid(times: list[float], beats: list[float]) -> list[Optional[str]]:
    """
    Strumming-hand direction from position in the beat: the hand moves down on the beat
    and up between beats. 8th feel: down on the beat, up on the "and". 16th feel (any
    attack near a quarter or three-quarter beat): down on 0 and 1/2, up on 1/4 and 3/4.
    Attacks far from every grid point get None.
    """
    b = np.asarray(sorted(beats), dtype=float)
    if b.size < 2:
        return [None] * len(times)
    phases = []
    for t in times:
        i = int(np.clip(np.searchsorted(b, t, side="right") - 1, 0, b.size - 2))
        length = b[i + 1] - b[i]
        phases.append(((t - b[i]) / length) % 1.0 if length > 0 else None)
    tol = GRID_TOLERANCE

    def near(ph, x):
        return ph is not None and min(abs(ph - x), 1 - abs(ph - x)) <= tol
    quarter_hits = sum(1 for ph in phases if near(ph, 0.25) or near(ph, 0.75))
    sixteenth = quarter_hits >= 2 and quarter_hits >= SIXTEENTH_SHARE * len(phases)
    out: list[Optional[str]] = []
    for ph in phases:
        if near(ph, 0.0) or near(ph, 1.0):
            out.append("down")
        elif near(ph, 0.5):
            out.append("down" if sixteenth else "up")
        elif sixteenth and (near(ph, 0.25) or near(ph, 0.75)):
            out.append("up")
        else:
            out.append(None)
    return out


def detect_strums(y: np.ndarray, sr: int, *, instrument: Optional[str] = None,
                  beats: Optional[list[float]] = None) -> StrumResult:
    """
    `y`: pitched-instrument audio (mono or (n, ch)). `instrument`: "guitar" / "ukulele" /
    "piano" / None; only used to break ties (a sweepless attack is a key strike on piano,
    a fast downstroke on guitar). `beats`: the beat grid, used for strum direction where the
    audio is not conclusive (see infer_from_grid).
    """
    y = resample(to_mono(y), sr, SR)
    if y.size < N_FFT:
        return StrumResult(events=[], novelty=np.zeros(0, np.float32), times=np.zeros(0, np.float32),
                           warnings=["Too little audio to find attacks."])
    nov = novelty_curve(y)
    frame_rate = SR / HOP
    times = (np.arange(nov.size) * HOP / SR).astype(np.float32)
    peaks = pick_peaks(nov, frame_rate)
    loud = float(np.percentile(nov[peaks], 90)) if peaks.size else 1.0
    events = []
    for p in peaks:
        t, direction, sweep, notes = describe_attack(y, float(times[p]))
        strength = float(np.clip(nov[p] / (loud + 1e-9), 0.0, 1.0))
        events.append(StrumEvent(time=max(0.0, t), strength=strength, articulation="", direction=direction,
                                 spread_ms=sweep * 1000.0, notes=notes,
                                 direction_source="audio" if direction else None))
    strummed = instrument in (None, "guitar", "ukulele")
    if beats and strummed:
        for e, d in zip(events, infer_from_grid([e.time for e in events], beats)):
            if e.direction is None and d is not None and e.notes > PLUCK_MAX_NOTES:
                e.direction, e.direction_source = d, "beat_grid"
    elif strummed:  # no beat grid yet (live solo, rubato intro): the attack's spectral tilt
        for e in events:
            if e.direction is None and e.notes > PLUCK_MAX_NOTES:
                d, _ratio = tilt_direction(y, e.time)
                if d:
                    e.direction, e.direction_source = d, "spectral_tilt"
    for e in events:
        e.articulation = classify(e.direction, e.spread_ms / 1000.0, e.notes, instrument)
        if e.articulation in ("arpeggio_pluck", "key_strike"):
            e.direction, e.direction_source = None, None
    return StrumResult(events=events, novelty=nov, times=times)


def detect_strums_from_stems(stem_paths: dict[str, str], *, instrument: Optional[str] = None,
                             beats: Optional[list[float]] = None) -> StrumResult:
    """no_vocals - drums (the pitched instruments) when both stems exist, else no_vocals."""
    import soundfile as sf

    y, sr = sf.read(stem_paths["no_vocals"], dtype="float32", always_2d=True)
    if stem_paths.get("drums"):
        d, dsr = sf.read(stem_paths["drums"], dtype="float32", always_2d=True)
        if dsr == sr and d.shape == y.shape:
            y = y - d
    return detect_strums(y, sr, instrument=instrument, beats=beats)
