"""
Layer 1 of a transcription: beat grid, tempo, meter, bar 1, and the capo to play it with.

Musicians judge a transcription in layers (rhythm -> key/capo -> chords -> notes): if the
grid is wrong, every chord and note lands in the wrong place. So this runs first and the
chord engine and timeline quantize onto it.

Beats and tempo. Novelty = percussive onset flux + harmonic change flux (core chroma +
bass note changes), so a song without drums still has a pulse (its chord changes and
strums). librosa's dynamic-programming beat tracker locks beats to it.

Meter (4/4, 3/4, 6/8). Each beat gets an accent: its onset strength, the harmonic change
at it, and whether a bass note starts there. Bars are where accents repeat: for groupings
of 3 and 4 beats, the best phase's contrast (mean accent on that phase minus the rest)
is compared; 4 wins ties (it is far more common). A 3-grouping with a fast pulse
(>= COMPOUND_MIN_BPM, the tracker following eighth notes) and a secondary accent half a
bar later reads as 6/8 (two dotted-quarter beats of three eighths). Heuristic, measured
on synthetic grooves; real recordings need the benchmark (tests/benchmark_evaluator.py).

Bar 1. The first sound is not necessarily beat 1 (pickup notes, a half-bar strum). Bar 1
starts at the first beat of the bar phase that has a structural chord onset there: a
chord change within the window, a bass note, and at least median onset strength. Beats
before it are bar 0 (the pickup).

Quantization. Main chord changes snap to the nearest beat, passing chords to the nearest
8th or 16th, both only within QUANTIZE_SECONDS (35 ms); further away they stay where they
were heard (a rubato change is not forced onto the grid). Positions read "bar.beat"
("1.3"), or with the sub-beat: "1.4.5" (the "and" of 4), "1.4.25", "1.4.75".

Capo. For each capo 0-7 the chords are transposed down by the capo and scored: share of
the song's time on easy open shapes (G C D E A Am Em Dm and their 7ths and common slash
voicings), a bonus when the shapes' key is a guitar-friendly key (G C D E A / Em Am),
a cost for barre shapes and a small cost per fret of capo. A capo that would put the
lowest guitar note detected below the capo'd low E string is ruled out.
"""

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

SHARP = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
FLAT = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"]

QUANTIZE_SECONDS = 0.035
REFINE_SECONDS = 0.06
BAR1_STRUCTURAL_MIN = 0.6  # share of the median accent a chord+bass onset needs to start bar 1
CHORD_ONSET_WINDOW = 0.08  # a chord change counts for a beat within this distance
COMPOUND_MIN_BPM = 140.0
METER_THREE_MARGIN = 1.15  # 3-grouping must beat 4-grouping's contrast by this factor
SIX_EIGHT_SECONDARY = 0.25  # secondary-accent share for 6/8 vs 3/4
MAX_CAPO = 7

# Open-position chord vocabulary (symbols in the shapes' key, i.e. after transposing down by the capo).
OPEN_SHAPES = {
    "C", "D", "E", "G", "A", "Am", "Em", "Dm", "C7", "D7", "E7", "G7", "A7", "B7", "Am7", "Em7", "Dm7",
    "Cmaj7", "Fmaj7", "Gmaj7", "Dmaj7", "Amaj7", "Emaj7", "Asus2", "Asus4", "Dsus2", "Dsus4", "Esus4", "Csus2",
    "Cadd9", "Gsus4", "E5", "A5", "D5", "G5", "Am/G", "C/G", "C/E", "C/B", "D/F#", "G/B", "G/D", "Em/D", "A/C#",
    "D/A", "Am/E", "E/G#", "Fmaj7/C",
}
BARRE_SHAPES = {"F", "Bm", "B", "F#m", "Bb", "Fm", "Gm", "Cm", "C#m", "G#m", "Ab", "Eb", "Db", "F#", "Bbm", "Ebm"}
FRIENDLY_KEYS = {"G Major", "C Major", "D Major", "E Major", "A Major", "E Minor", "A Minor"}


# ── grid ─────────────────────────────────────────────────────────────────

@dataclass
class RhythmGrid:
    bpm: Optional[float]  # pulse of `beats`: quarter notes, or eighth notes in 6/8
    meter: Optional[str]  # "4/4" | "3/4" | "6/8"
    beats_per_bar: int
    beats: list[float]  # every beat (for 6/8: every eighth note)
    downbeats: list[float]
    bar1_time: Optional[float]
    pickup_beats: int  # beats before bar 1
    beat_unit_seconds: Optional[float]
    warnings: list[str] = field(default_factory=list)

    def position(self, t: float) -> Optional[str]:
        """"bar.beat" or "bar.beat.sub" for `t`, using the nearest grid point (16ths)."""
        if len(self.beats) < 2 or self.bar1_time is None:
            return None
        b = np.asarray(self.beats)
        i = int(np.clip(np.searchsorted(b, t + 1e-6, side="right") - 1, 0, b.size - 1))
        nxt = b[i + 1] if i + 1 < b.size else b[i] + (b[i] - b[i - 1])
        frac = float(np.clip((t - b[i]) / max(nxt - b[i], 1e-6), 0.0, 1.0))
        quarter = round(frac * 4) / 4
        if quarter >= 1.0:
            i, quarter = i + 1, 0.0
        bar1 = int(np.argmin(np.abs(b - self.bar1_time)))
        offset = i - bar1
        bar = offset // self.beats_per_bar + 1 if offset >= 0 else 0
        beat = offset % self.beats_per_bar + 1 if offset >= 0 else self.beats_per_bar + offset + 1
        if bar == 0 and beat < 1:
            beat = 1
        if quarter == 0.0:
            return f"{bar}.{beat}"
        sub = {0.25: "25", 0.5: "5", 0.75: "75"}[quarter]
        return f"{bar}.{beat}.{sub}"

    def to_dict(self) -> dict:
        return {"bpm": self.bpm, "meter": self.meter, "beats_per_bar": self.beats_per_bar, "beats": self.beats,
                "downbeats": self.downbeats, "bar1_time": self.bar1_time, "pickup_beats": self.pickup_beats}


def novelty_curve(features) -> np.ndarray:
    """(T,) percussive onset flux + harmonic change flux, each normalised to its loud level."""
    onset = features.onset_envelope.astype(float)
    core = features.chroma_core
    flux = np.r_[0.0, np.maximum(np.diff(core, axis=1), 0).sum(axis=0)]
    bass = features.bass_midi
    bass_change = np.r_[0.0, ((bass[1:] != bass[:-1]) & (bass[1:] >= 0)).astype(float)]

    def norm(x):
        ref = float(np.percentile(x, 98)) if x.size and np.any(x > 0) else 0.0
        return np.clip(x / ref, 0, 2) if ref > 0 else x
    return norm(onset) + 0.6 * norm(flux) + 0.4 * bass_change


def _beat_accents(features, beats_frames: np.ndarray, novelty: np.ndarray,
                  chord_starts: Optional[list[float]]) -> np.ndarray:
    """One accent per beat: onset strength, harmonic change, bass onset and chord change near it."""
    times = features.times
    n = novelty.size
    acc = []
    for f in beats_frames:
        a, b = max(0, f - 2), min(n, f + 3)
        strength = float(novelty[a:b].max()) if b > a else 0.0
        bass = features.bass_midi
        bass_on = float(f > 0 and f < bass.size and bass[f] >= 0 and bass[max(0, f - 4)] != bass[f])
        chord = 0.0
        if chord_starts:
            t = float(times[min(f, times.size - 1)])
            chord = float(any(abs(c - t) <= CHORD_ONSET_WINDOW for c in chord_starts))
        acc.append(strength + 0.8 * bass_on + 1.0 * chord)
    return np.asarray(acc)


def _extend_back(frames: np.ndarray, features) -> np.ndarray:
    """Adds beats before the first tracked one, back to the first sound (trackers skip the opening beat)."""
    period = float(np.median(np.diff(frames)))
    voiced = np.flatnonzero(features.voiced | (features.onset_envelope > 0.2 * features.onset_envelope.max()))
    first_sound = int(voiced[0]) if voiced.size else 0
    out = list(frames)
    while out[0] - period >= first_sound - 0.4 * period:
        out.insert(0, int(round(out[0] - period)))
    return np.asarray([max(0, f) for f in out], dtype=int)


def _refine_to_onsets(frames: np.ndarray, features) -> np.ndarray:
    """
    Each beat moves to the strongest percussive onset within REFINE_SECONDS. The harmonic part
    of the novelty comes from the CQT, whose long windows react ~40 ms early; the percussive
    onset envelope (short STFT) is where the attack is.
    """
    env = features.onset_envelope
    r = max(1, int(round(REFINE_SECONDS * features.frame_rate)))
    out = []
    for f in frames:
        a, b = max(0, f - r), min(env.size, f + r + 1)
        seg = env[a:b]
        out.append(int(a + np.argmax(seg)) if seg.size and seg.max() > 0.1 * env.max() else int(f))
    return np.asarray(out, dtype=int)


def _subdivide(frames: np.ndarray) -> np.ndarray:
    mids = ((frames[:-1] + frames[1:]) // 2).astype(int)
    out = np.empty(frames.size + mids.size, dtype=int)
    out[0::2], out[1::2] = frames, mids
    return out


def _six_eight_phase(eighths: np.ndarray, features, novelty: np.ndarray,
                     chord_starts: Optional[list[float]]) -> Optional[int]:
    """
    Phase of 6/8 on an eighth-note grid, or None if 3/4 fits better. 6/8 accents eighths 1 and 4
    of each six (3+3); 3/4 accents 1, 3 and 5 (three quarter-note beats, 2+2+2).
    """
    acc = _beat_accents(features, eighths, novelty, chord_starts)
    if acc.size < 12:
        return None

    def contrast(positions):
        on = np.concatenate([acc[p::6] for p in positions])
        mask = np.ones(acc.size, bool)
        for p in positions:
            mask[p::6] = False
        return float(on.mean() - acc[mask].mean()) if mask.any() else 0.0
    best68 = max(((contrast([p, (p + 3) % 6]), p) for p in range(6)), key=lambda x: x[0])
    best34 = max(contrast([p, (p + 2) % 6, (p + 4) % 6]) for p in range(6))
    if best68[0] <= best34:
        return None
    p = best68[1]
    return p if acc[p::6].mean() >= acc[(p + 3) % 6::6].mean() else (p + 3) % 6


def _grouping_contrast(acc: np.ndarray, period: int) -> tuple[float, int]:
    """(best contrast, phase) for bars of `period` beats."""
    if acc.size < 2 * period:
        return 0.0, 0
    best, phase = -np.inf, 0
    for p in range(period):
        on = acc[p::period]
        off = np.delete(acc, np.arange(p, acc.size, period))
        c = float(on.mean() - off.mean()) if off.size else 0.0
        if c > best:
            best, phase = c, p
    return best, phase


def track_rhythm(features, *, chord_starts: Optional[list[float]] = None, offset: float = 0.0) -> RhythmGrid:
    """Beats, tempo, meter and bar 1 for a DSPFeatures (times shifted by `offset`)."""
    import librosa

    novelty = novelty_curve(features)
    if novelty.size < 32 or float(novelty.max()) <= 0:
        return RhythmGrid(None, None, 4, [], [], None, 0, None, ["Too little rhythm to find a beat."])
    tempo, frames = librosa.beat.beat_track(onset_envelope=novelty, sr=features.sr, hop_length=features.hop,
                                            trim=False)
    bpm = float(np.atleast_1d(tempo)[0])
    frames = np.asarray(frames, dtype=int)
    if not np.isfinite(bpm) or bpm <= 0 or frames.size < 4:
        return RhythmGrid(None, None, 4, [], [], None, 0, None, ["No steady beat was found."])
    frames = _extend_back(frames, features)
    frames = _refine_to_onsets(frames, features)
    local_chords = [c - offset for c in chord_starts] if chord_starts else None
    acc = _beat_accents(features, frames, novelty, local_chords)

    c4, p4 = _grouping_contrast(acc, 4)
    c3, p3 = _grouping_contrast(acc, 3)
    beat_frames = frames
    if c3 > METER_THREE_MARGIN * max(c4, 1e-6):
        if bpm >= COMPOUND_MIN_BPM and acc.size >= 12:
            # Tracking eighth notes: 6/8 has a second, weaker accent half a bar after the first (3+3).
            a, b = acc[p3::6], acc[(p3 + 3) % 6::6]
            rest = np.delete(acc, np.arange(p3, acc.size, 3))
            contrast = float(acc[p3::3].mean() - rest.mean()) if rest.size else 0.0
            compound = abs(float(a.mean() - b.mean())) > SIX_EIGHT_SECONDARY * contrast
            meter, per_bar = ("6/8", 6) if compound else ("3/4", 3)
            phase = (p3 if a.mean() >= b.mean() else (p3 + 3) % 6) if compound else p3
        elif (six := _six_eight_phase(_subdivide(frames), features, novelty, local_chords)) is not None:
            # Tracking every other eighth: on the eighth-note grid the accents fall on 1 and 4 of
            # six (3+3), not on 1, 3 and 5 (3/4's beats). Beats become eighth notes.
            beat_frames = _subdivide(frames)
            meter, per_bar, phase, bpm = "6/8", 6, six, bpm * 2
        else:
            meter, per_bar, phase = "3/4", 3, p3
    else:
        meter, per_bar, phase = "4/4", 4, p4
    if beat_frames is not frames:
        frames = beat_frames
        acc = _beat_accents(features, frames, novelty, local_chords)
    beats = [round(float(t) + offset, 3) for t in librosa.frames_to_time(frames, sr=features.sr, hop_length=features.hop)]

    # Bar 1: first beat of the bar phase with a structural onset (chord change + bass + strong onset).
    med = float(np.median(acc))
    bar1_idx = None
    for i in range(phase, len(beats), per_bar):
        f = frames[i]
        bass_here = f < features.bass_midi.size and features.bass_midi[f] >= 0
        chord_here = bool(local_chords) and any(abs(c - (beats[i] - offset)) <= CHORD_ONSET_WINDOW for c in local_chords)
        # A chord change with a bass note is structural on its own (at the song's first frame the
        # onset strength is underestimated: there is nothing before it to rise from).
        structural = chord_here and bass_here and acc[i] >= BAR1_STRUCTURAL_MIN * med
        if structural or (acc[i] >= med and (chord_here or not local_chords) and (bass_here or chord_here)):
            bar1_idx = i
            break
    warnings = []
    if bar1_idx is None:
        bar1_idx = phase
        warnings.append("Bar 1 could not be tied to a chord onset; it starts on the strongest beat phase.")
    downbeats = beats[bar1_idx::per_bar]
    return RhythmGrid(bpm=round(bpm, 1), meter=meter, beats_per_bar=per_bar, beats=beats, downbeats=downbeats,
                      bar1_time=beats[bar1_idx], pickup_beats=bar1_idx,
                      beat_unit_seconds=round(60.0 / bpm, 4), warnings=warnings)


# ── quantization ─────────────────────────────────────────────────────────

def subdivision_grid(beats: list[float], per_beat: int) -> np.ndarray:
    b = np.asarray(sorted(beats), dtype=float)
    if b.size < 2:
        return b
    pts = [b[:-1] + (b[1:] - b[:-1]) * k / per_beat for k in range(per_beat)]
    return np.sort(np.concatenate(pts + [b[-1:]]))


def snap(t: float, grid: np.ndarray, tolerance: float = QUANTIZE_SECONDS) -> float:
    if grid.size == 0:
        return t
    g = grid[int(np.argmin(np.abs(grid - t)))]
    return round(float(g), 3) if abs(g - t) <= tolerance else t


def quantize_chords(chords: list[dict], grid: RhythmGrid) -> list[dict]:
    """Main chord starts -> nearest beat, passing chords -> nearest 8th/16th, each within 35 ms."""
    if len(grid.beats) < 2 or not chords:
        return chords
    beats = np.asarray(grid.beats)
    fine = subdivision_grid(grid.beats, 4)
    out = [dict(c) for c in chords]
    for i in range(1, len(out)):
        c = out[i]
        t = snap(c["start"], fine if c.get("is_passing") else beats)
        if out[i - 1]["start"] < t < c["end"]:
            out[i - 1]["end"] = t
            c["start"] = t
    for c in out:
        c["beat_position"] = grid.position(c["start"])
    return out


# ── capo ─────────────────────────────────────────────────────────────────

def _pc(name: str) -> int:
    """Any spelling, also Cb, Fb, E# and B#, which Wavo writes in keys with many flats or sharps."""
    return ("C.D.EF.G.A.B".index(name[0]) + name.count("#") - name[1:].count("b")) % 12


def transpose_symbol(symbol: str, semitones: int, flats: bool = False) -> str:
    """"Bb" -> "G" (semitones=-3); slash bass moves too ("F/A" -> "D/F#")."""
    if not symbol or symbol == "N":
        return symbol
    names = FLAT if flats else SHARP

    def move(note: str) -> str:
        return names[(_pc(note) + semitones) % 12]
    main, _, bass = symbol.partition("/")
    root = main[:2] if len(main) > 1 and main[1] in "#b" else main[:1]
    out = move(root) + main[len(root):]
    return f"{out}/{move(bass)}" if bass else out


def _key_name_shift(key: str, semitones: int) -> str:
    name, mode = key.rsplit(" ", 1)
    pc = (_pc(name) + semitones) % 12
    flat_major = {5, 10, 3, 8, 1}
    flat_minor = {2, 7, 0, 5, 10, 3}
    flats = pc in (flat_major if mode.lower() == "major" else flat_minor)
    return f"{(FLAT if flats else SHARP)[pc]} {mode.capitalize()}"


@dataclass
class CapoAdvice:
    concert_key: Optional[str]
    recommended_capo: int
    shapes_key: Optional[str]
    capo_chords: dict[str, str]  # concert symbol -> symbol to finger with the capo on
    open_share: float  # share of the song's time on open shapes at this capo
    alternatives: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"concert_key": self.concert_key, "recommended_capo": self.recommended_capo,
                "shapes_key": self.shapes_key, "capo_chords": self.capo_chords,
                "open_share": round(self.open_share, 2), "alternatives": self.alternatives}


def solve_capo(chords: list[dict], concert_key: Optional[str], *, lowest_guitar_midi: Optional[int] = None) -> CapoAdvice:
    """Best capo (0-7) for `chords` ([{start, end, symbol}]) in `concert_key`."""
    spans = [c for c in chords if c.get("symbol") not in (None, "N")]
    total = sum(c["end"] - c["start"] for c in spans)
    options = []
    for capo in range(MAX_CAPO + 1):
        if lowest_guitar_midi is not None and lowest_guitar_midi < 40 + capo:
            continue  # a note below the capo'd low E cannot be played
        shapes_key = _key_name_shift(concert_key, -capo) if concert_key else None
        sharp_key = not shapes_key or "b" not in shapes_key.split()[0]
        open_t = barre_t = 0.0
        for c in spans:
            s = transpose_symbol(c["symbol"], -capo, flats=not sharp_key)
            d = c["end"] - c["start"]
            base = s.split("/")[0]
            if s in OPEN_SHAPES or base in OPEN_SHAPES:
                open_t += d
            elif base in BARRE_SHAPES or base.rstrip("7") in BARRE_SHAPES:
                barre_t += d
        open_share = open_t / total if total else 0.0
        score = open_share - 0.5 * (barre_t / total if total else 0.0) - 0.03 * capo \
            + (0.15 if shapes_key in FRIENDLY_KEYS else 0.0)
        options.append((score, capo, shapes_key, open_share, not sharp_key))
    if not options:
        return CapoAdvice(concert_key, 0, concert_key, {c["symbol"]: c["symbol"] for c in spans}, 0.0)
    options.sort(key=lambda o: (-o[0], o[1]))
    score, capo, shapes_key, open_share, flats = options[0]
    mapping = {c["symbol"]: transpose_symbol(c["symbol"], -capo, flats=flats) for c in spans}
    alts = [{"capo": o[1], "shapes_key": o[2], "open_share": round(o[3], 2)} for o in options[1:3]]
    return CapoAdvice(concert_key, capo, shapes_key, mapping, open_share, alts)
