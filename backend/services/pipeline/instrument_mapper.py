"""
Notes -> where to play them: guitar / bass / ukulele string + fret, piano hand.

1. Polyphonic notes (extract_notes): peaks of dsp_pipeline's pitch salience (MIDI
   24-107), minus partials of lower notes, tracked into notes; a strum re-attacks every
   ringing note, so notes are split at strum times. Template-based like the chord
   engine; Basic Pitch (already used by sheet_generation) is the model-based
   alternative and produces the same note dicts, so either can feed step 2.

2. Fretboard solver (place_on_fretboard), the same for guitar, bass and ukulele. Notes
   that start together (within SLICE_SECONDS) are a slice. Every slice gets candidate
   fingerings, and a Viterbi pass picks the cheapest sequence:
     * one note per string per slice, always (a hard rule, not a cost): a chord's tones
       and the melody note on top of it stack on different strings;
     * span: fretted notes within 4 frets are comfortable; wider gets expensive fast;
     * open strings get a bonus (fret 0), as the spec asks;
     * chord-box prior: when a chord is active, positions of its usual shape (open G,
       C, D, ... or a barre E/A shape) are cheaper, and notes near the box are cheaper
       than notes far from it, so a melody note is played where the hand already is;
     * no string crossing: a lower note does not go on a thinner string than a higher
       note of the same slice;
     * movement between slices: hand position (mean fretted fret) changes cost a little,
       and a jump of more than 4 frets within 150 ms costs a lot;
     * a note still ringing from the previous slice is cut if its string is reused, which
       costs a little: chords ring under a melody when they can;
     * a doubled chord tone (never the melody or the bass) may be left out for a small
       cost, as a player does when the melody needs its string.
   A slice with more notes than strings drops octave doublings first, then the inner
   chord tones; the melody and the bass are kept. Dropped notes are reported.

3. Instruments: guitar (E A D G B e, 24 frets) gets everything in its range; bass (E A D
   G, 20 frets) gets the bass line an octave down, as bass parts sound; ukulele (G C E
   A, re-entrant, 15 frets) gets chord tones and melody folded into its octave; piano
   splits hands at middle C with limits on how much one hand can hold.

String numbers follow tab convention: 1 = the thinnest string (high e on guitar, A on
ukulele, G on bass).
"""

from dataclasses import dataclass, field
from itertools import product
from typing import Optional

import numpy as np

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

INSTRUMENTS = {
    # strings listed from string 1 (thinnest) to the last
    "guitar": {"open": [64, 59, 55, 50, 45, 40], "names": ["E", "B", "G", "D", "A", "E"], "frets": 24},
    "bass": {"open": [43, 38, 33, 28], "names": ["G", "D", "A", "E"], "frets": 20},
    "ukulele": {"open": [69, 64, 60, 67], "names": ["A", "E", "C", "G"], "frets": 15},
}

# Usual chord shapes, frets per string from string 1; -1 = not played.
GUITAR_SHAPES = {
    "G": [3, 0, 0, 0, 2, 3], "C": [0, 1, 0, 2, 3, -1], "D": [2, 3, 2, 0, -1, -1], "A": [0, 2, 2, 2, 0, -1],
    "E": [0, 0, 1, 2, 2, 0], "Am": [0, 1, 2, 2, 0, -1], "Em": [0, 0, 0, 2, 2, 0], "Dm": [1, 3, 2, 0, -1, -1],
    "F": [1, 1, 2, 3, 3, 1], "G7": [1, 0, 0, 0, 2, 3], "C7": [0, 1, 3, 2, 3, -1], "D7": [2, 1, 2, 0, -1, -1],
    "A7": [0, 2, 0, 2, 0, -1], "E7": [0, 0, 1, 0, 2, 0], "Am7": [0, 1, 0, 2, 0, -1], "Em7": [0, 0, 0, 0, 2, 0],
    "Dm7": [1, 1, 2, 0, -1, -1], "Cmaj7": [0, 0, 0, 2, 3, -1], "Fmaj7": [0, 1, 2, 3, -1, -1],
    "B7": [2, 0, 2, 1, 2, -1], "Bm": [2, 3, 4, 4, 2, -1], "Gmaj7": [2, 0, 0, 0, 2, 3], "Asus4": [0, 3, 2, 2, 0, -1],
    "Dsus4": [3, 3, 2, 0, -1, -1], "Esus4": [0, 0, 2, 2, 2, 0], "Asus2": [0, 0, 2, 2, 0, -1], "Dsus2": [0, 3, 2, 0, -1, -1],
}
UKULELE_SHAPES = {
    "C": [3, 0, 0, 0], "G": [2, 3, 2, 0], "D": [0, 2, 2, 2], "Am": [0, 0, 0, 2], "F": [0, 1, 0, 2],
    "Em": [2, 3, 4, 0], "A": [0, 0, 1, 2], "Dm": [0, 1, 2, 2], "G7": [2, 1, 2, 0], "C7": [1, 0, 0, 0],
    "A7": [0, 0, 1, 0], "Bb": [1, 1, 2, 3], "E7": [2, 0, 2, 1], "Fmaj7": [0, 0, 5, 5], "Am7": [0, 0, 0, 0],
}
# Movable barre shapes: (string-6 or string-5 root) -> frets relative to the root fret.
E_SHAPES = {"maj": [0, 0, 1, 2, 2, 0], "min": [0, 0, 0, 2, 2, 0], "7": [0, 0, 1, 0, 2, 0], "min7": [0, 0, 0, 0, 2, 0]}
A_SHAPES = {"maj": [0, 2, 2, 2, 0, -1], "min": [0, 1, 2, 2, 0, -1], "7": [0, 2, 0, 2, 0, -1], "min7": [0, 1, 0, 2, 0, -1]}
QUALITY_SUFFIX = {"maj": "", "min": "m", "7": "7", "min7": "m7", "maj7": "maj7", "sus4": "sus4", "sus2": "sus2"}

SLICE_SECONDS = 0.03
MAX_CANDIDATES = 40

COMFORT_SPAN = 4
SPAN_COST = 0.3
WIDE_SPAN_COST = 10.0
HEIGHT_COST = 0.05
OPEN_BONUS = 0.6
SHAPE_BONUS = 0.8
NEAR_BOX_BONUS = 0.2
FAR_FROM_BOX_COST = 0.3
CROSSING_COST = 1.5
MOVE_COST = 0.15
FAST_SECONDS = 0.15
FAST_JUMP_FRETS = 4
FAST_JUMP_COST = 5.0
RING_CUT_COST = 0.8
DROP_COST = 1.0  # leaving out a doubled chord tone
MAX_OPTIONAL_DROPS = 2

PIANO_SPLIT = 60
HAND_MAX_NOTES = 5
HAND_MAX_SPAN = 14  # a ninth-and-a-bit: the most most hands reach


def note_name(midi: int) -> str:
    return f"{NOTE_NAMES[midi % 12]}{midi // 12 - 1}"


# ── 1. notes from audio ──────────────────────────────────────────────────

NOTE_LEVEL = 0.55  # share of the frame's strongest pitch (log salience) for a note to start
NOTE_SUSTAIN_LEVEL = 0.35  # ... and to keep sounding once started
NOTE_FLOOR = 0.75  # share of the local loud level (log salience) a note must reach to start
LOUDNESS_SECONDS = 1.0
NOTE_SUSTAIN_FLOOR = 0.8  # ... share of that floor to keep sounding
MIN_NOTE_SECONDS = 0.06
PRE_ONSET_SECONDS = 0.1  # how far the CQT window reaches ahead of an attack
ONSET_SEARCH_SECONDS = 0.4  # a note's start moves to its steepest salience rise within this
MAX_GAP_SECONDS = 0.1  # re-attacks are cut at strum times, so bridging is safe
PARTIAL_OFFSETS = (12, 19, 24, 28)
PARTIAL_RATIO = 0.75  # an octave/twelfth above a louder lower note, weaker than this share, is its partial


def extract_notes(features, *, strum_times: Optional[list[float]] = None, min_midi: int = 28,
                  max_midi: int = 100) -> list[dict]:
    """Polyphonic notes [{start, end, midi, note, salience}] from a DSPFeatures."""
    from .dsp_pipeline import FMIN_MIDI

    S = features.pitch_salience
    n = S.shape[1]
    if n == 0:
        return []
    peak = S.max(axis=0, keepdims=True)
    up = np.vstack([S[1:], np.zeros((1, n))])
    down = np.vstack([np.zeros((1, n)), S[:-1]])
    # Local loudness floor: in near-silent frames (just before an attack, in a decay) the loudest
    # pitch is itself faint, and leakage/pre-echo would pass a purely per-frame test as ghost
    # notes. The floor follows the loudest frame within +-LOUDNESS_SECONDS, so a quiet passage
    # keeps its notes (a song-wide floor would erase it).
    from scipy.ndimage import maximum_filter1d as _maxf
    span = max(1, int(round(2 * LOUDNESS_SECONDS * features.frame_rate)) | 1)
    floor = NOTE_FLOOR * _maxf(peak[0], size=span)[None, :]
    active = (S >= NOTE_LEVEL * peak) & (S >= up) & (S >= down) & (peak > 0) & (S >= floor) & features.voiced[None, :n]
    lin = np.expm1(S) / 100.0
    for p in range(S.shape[0]):  # partials of lower active notes
        for off in PARTIAL_OFFSETS:
            if p - off >= 0:
                partial = active[p] & active[p - off] & (lin[p] < PARTIAL_RATIO * lin[p - off])
                active[p] &= ~partial
    # Hysteresis: a note needs NOTE_LEVEL to start but only NOTE_SUSTAIN_LEVEL to go on, so a held
    # chord tone does not drop out (and come back as a new note) while a louder melody note plays.
    from scipy.ndimage import label as _label
    sustain = ((S >= NOTE_SUSTAIN_LEVEL * peak) & (S >= up) & (S >= down) & (peak > 0) & (S >= NOTE_SUSTAIN_FLOOR * floor)
               & features.voiced[None, :n])
    for p in range(S.shape[0]):
        runs, count = _label(sustain[p] | active[p])
        if count:
            keep = np.unique(runs[active[p]])
            active[p] = np.isin(runs, keep[keep > 0])
    times = features.times
    hop = 1.0 / features.frame_rate
    cuts = np.searchsorted(times, np.asarray(strum_times or [], dtype=float))
    notes = []
    min_frames = max(1, int(round(MIN_NOTE_SECONDS * features.frame_rate)))
    max_gap = max(1, int(round(MAX_GAP_SECONDS * features.frame_rate)))
    pre_frames = int(round(PRE_ONSET_SECONDS * features.frame_rate))
    onset_frames = int(round(ONSET_SEARCH_SECONDS * features.frame_rate))
    for p in range(S.shape[0]):
        midi = FMIN_MIDI + p
        if not min_midi <= midi <= max_midi:
            continue
        row = active[p].copy()
        # Bridge short dropouts (a frame or two where a partial briefly outweighed the note).
        gaps = np.flatnonzero(np.diff(np.r_[1, row.astype(int), 1]))
        for a, b in zip(gaps[::2], gaps[1::2]):
            if 0 < a and b < n and b - a <= max_gap:
                row[a:b] = True
        # A strum ends the ringing note and starts a new one. A note that only begins just
        # before a strum is the CQT window reaching ahead of the attack: it belongs to the strum.
        for c in cuts[(cuts > 0) & (cuts < n)]:
            a = c
            while a > 0 and row[a - 1]:
                a -= 1
            if c - a <= pre_frames:
                row[a:c] = False
            else:
                row[c - 1] = False
        edges = np.flatnonzero(np.diff(np.r_[0, row.astype(int), 0]))
        for a, b in zip(edges[::2], edges[1::2]):
            # A low note's long CQT window "hears" it before it is played: its salience ramps up
            # early. The attack is where it rises fastest, so the start moves there.
            look = min(b, a + onset_frames)
            if look - a >= 3:
                rise = np.diff(S[p, a:look])
                a = a + int(np.argmax(rise)) + 1 if rise.max() > 0 else a
            if b - a >= min_frames:
                notes.append({"start": round(float(times[a]), 3), "end": round(float(times[b - 1] + hop), 3),
                              "midi": int(midi), "note": note_name(midi),
                              "salience": round(float(S[p, a:b].mean()), 3)})
    notes.sort(key=lambda x: (x["start"], x["midi"]))
    return notes


# ── chord helpers ────────────────────────────────────────────────────────

def _pc(name: Optional[str]) -> Optional[int]:
    if not name:
        return None
    flats = {"Db": 1, "Eb": 3, "Gb": 6, "Ab": 8, "Bb": 10, "Cb": 11, "Fb": 4}
    return NOTE_NAMES.index(name) if name in NOTE_NAMES else flats.get(name)


def chord_at(chords: Optional[list[dict]], t: float) -> Optional[dict]:
    if not chords:
        return None
    for c in chords:
        if c["start"] - 1e-6 <= t < c["end"] and c.get("type") != "no_chord" and c.get("root"):
            return c
    return None


def chord_pcs(chord: Optional[dict]) -> set[int]:
    if not chord:
        return set()
    from .chord_engine import QUALITIES

    root = _pc(chord["root"])
    out = {(root + iv) % 12 for iv in QUALITIES.get(chord.get("quality") or "maj", QUALITIES["maj"])[0]}
    bass = _pc(chord.get("bass"))
    if bass is not None:
        out.add(bass)
    return out


def chord_shape(instrument: str, chord: Optional[dict]) -> Optional[list[int]]:
    """The usual shape for `chord` on guitar / ukulele (frets per string from string 1), or None."""
    if not chord or instrument not in ("guitar", "ukulele"):
        return None
    root = _pc(chord["root"])
    quality = chord.get("quality") or "maj"
    name = NOTE_NAMES[root] + QUALITY_SUFFIX.get(quality, "\0")
    flat_name = {1: "Db", 3: "Eb", 6: "Gb", 8: "Ab", 10: "Bb"}.get(root, NOTE_NAMES[root]) + QUALITY_SUFFIX.get(quality, "\0")
    shapes = GUITAR_SHAPES if instrument == "guitar" else UKULELE_SHAPES
    for n in (name, flat_name):
        if n in shapes:
            return list(shapes[n])
    if instrument != "guitar" or quality not in E_SHAPES:
        return None
    e_fret = (root - 40) % 12 or 12  # root on string 6
    a_fret = (root - 45) % 12 or 12  # root on string 5
    if e_fret <= a_fret:
        return [f + e_fret if f >= 0 else -1 for f in E_SHAPES[quality]]
    return [f + a_fret if f >= 0 else -1 for f in A_SHAPES[quality]]


def assign_roles(slice_notes: list[dict], chord: Optional[dict], ringing: list[dict]) -> None:
    """Fills note["role"] where missing: chord_bass, chord_tone or melody."""
    pcs = chord_pcs(chord)
    bass_pc = _pc(chord.get("bass") or chord["root"]) if chord else None
    lowest = min(n["midi"] for n in slice_notes)
    highest = max(n["midi"] for n in slice_notes)
    chord_held = len(ringing) >= 2
    for n in slice_notes:
        if n.get("role"):
            continue
        pc = n["midi"] % 12
        if n["midi"] == lowest and len(slice_notes) > 1 and (bass_pc is None or pc == bass_pc):
            n["role"] = "chord_bass"
        elif pcs and pc not in pcs:
            n["role"] = "melody"
        elif n["midi"] == highest and len(slice_notes) == 1 and (chord_held or not pcs):
            n["role"] = "melody"  # a lone note over a ringing chord, or with no chord at all
        else:
            n["role"] = "chord_tone"


# ── 2. fretboard solver ──────────────────────────────────────────────────

@dataclass
class Fingering:
    positions: tuple[tuple[int, int], ...]  # per note (string index from 0, fret)
    cost: float
    hand: float  # mean fretted fret (or None-ish: previous position kept by the caller)


@dataclass
class Placement:
    instrument: str
    notes: list[dict]  # placed notes, each with string / string_name / fret
    dropped: list[dict] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def _slices(notes: list[dict]) -> list[list[dict]]:
    out: list[list[dict]] = []
    for n in sorted(notes, key=lambda x: (x["start"], x["midi"])):
        if out and n["start"] - out[-1][0]["start"] <= SLICE_SECONDS:
            out[-1].append(n)
        else:
            out.append([n])
    return out


def _thin(slice_notes: list[dict], n_strings: int) -> tuple[list[dict], list[dict]]:
    """Keeps at most n_strings notes: octave doublings go first, then inner chord tones."""
    notes = sorted(slice_notes, key=lambda x: x["midi"])
    if len(notes) <= n_strings:
        return notes, []
    dropped = []
    protected = {id(notes[0]), id(notes[-1])} | {id(n) for n in notes if n.get("role") == "melody"}
    while len(notes) > n_strings:
        seen, victim = {}, None
        for n in notes:  # a doubled pitch class, inner first (the upper copy of a pair)
            pc = n["midi"] % 12
            if pc in seen and id(n) not in protected:
                victim = n
                break
            seen[pc] = n
        if victim is None:
            inner = [n for n in notes if id(n) not in protected]
            if not inner:
                break
            victim = inner[len(inner) // 2]
        notes.remove(victim)
        dropped.append(victim)
    return notes, dropped


def _candidates(slice_notes: list[dict], tuning: list[int], max_fret: int) -> list[list[tuple[int, int]]]:
    out = []
    for n in slice_notes:
        opts = [(s, n["midi"] - o) for s, o in enumerate(tuning) if 0 <= n["midi"] - o <= max_fret]
        out.append(opts)
    return out


def _shape_cost(positions, notes, shape: Optional[list[int]]) -> float:
    if not shape:
        return 0.0
    played = [f for f in shape if f > 0]
    lo, hi = (min(played), max(played)) if played else (0, 3)
    cost = 0.0
    for (s, f) in positions:
        if s < len(shape) and shape[s] == f:
            cost -= SHAPE_BONUS
        elif f == 0 or lo - 1 <= f <= hi + 1:
            cost -= NEAR_BOX_BONUS
        else:
            cost += FAR_FROM_BOX_COST
    return cost


def _local_cost(positions, notes, shape) -> tuple[float, Optional[float]]:
    fretted = [f for _, f in positions if f > 0]
    cost = 0.0
    if fretted:
        span = max(fretted) - min(fretted)
        cost += SPAN_COST * span
        if span > COMFORT_SPAN:
            cost += WIDE_SPAN_COST * (span - COMFORT_SPAN) ** 2
        cost += HEIGHT_COST * float(np.mean(fretted))
    low_position = not fretted or min(fretted) <= 5
    cost -= sum(OPEN_BONUS if low_position else OPEN_BONUS / 2 for _, f in positions if f == 0)
    for (s1, _), n1 in zip(positions, notes):  # lower note on a thinner string than a higher one
        for (s2, _), n2 in zip(positions, notes):
            if n1["midi"] < n2["midi"] and s1 < s2:
                cost += CROSSING_COST
    cost += _shape_cost(positions, notes, shape)
    return cost, (float(np.mean(fretted)) if fretted else None)


def _droppable(slice_notes: list[dict]) -> list[int]:
    """Indexes of notes a player may leave out: octave doublings of another chord tone,
    never the melody and never the lowest note."""
    lowest = min(n["midi"] for n in slice_notes)
    out = []
    for i, n in enumerate(slice_notes):
        if n.get("role") == "melody" or n["midi"] == lowest:
            continue
        if any(j != i and m["midi"] % 12 == n["midi"] % 12 for j, m in enumerate(slice_notes)):
            out.append(i)
    return out


def _fingerings(slice_notes, tuning, max_fret, shape) -> list[Fingering]:
    """
    Candidate fingerings, best first. Besides playing every note, the solver may leave out
    up to MAX_OPTIONAL_DROPS doubled chord tones (DROP_COST each), as a guitarist does when a
    melody note needs the string the doubling sat on. Fingering.positions has (-1, -1) for
    a left-out note.
    """
    options = [()] + [(i,) for i in _droppable(slice_notes)]
    if MAX_OPTIONAL_DROPS >= 2:
        d = _droppable(slice_notes)
        options += [(a, b) for k, a in enumerate(d) for b in d[k + 1:]]
    out = []
    for drop in options:
        kept = [n for i, n in enumerate(slice_notes) if i not in drop]
        cands = _candidates(kept, tuning, max_fret)
        if any(not c for c in cands):
            continue
        for combo in product(*cands):
            strings = [s for s, _ in combo]
            if len(set(strings)) != len(strings):  # the collision rule: one note per string
                continue
            cost, hand = _local_cost(combo, kept, shape)
            full, it = [], iter(combo)
            for i in range(len(slice_notes)):
                full.append((-1, -1) if i in drop else next(it))
            out.append(Fingering(tuple(full), cost + DROP_COST * len(drop), hand if hand is not None else -1.0))
    out.sort(key=lambda f: f.cost)
    return out[:MAX_CANDIDATES]


def _fit_range(midi: int, lo: int, hi: int) -> tuple[int, int]:
    """Octave-shifts `midi` into [lo, hi]; returns (new midi, octaves moved)."""
    shift = 0
    while midi < lo:
        midi += 12
        shift += 1
    while midi > hi:
        midi -= 12
        shift -= 1
    return midi, shift


def place_on_fretboard(notes: list[dict], instrument: str = "guitar", *,
                       chords: Optional[list[dict]] = None) -> Placement:
    """String/fret for every note (see the module docstring for the costs)."""
    spec = INSTRUMENTS[instrument]
    tuning, max_fret = spec["open"], spec["frets"]
    lo, hi = min(tuning), max(tuning) + max_fret
    work, warnings = [], []
    for n in notes:
        m, shift = _fit_range(int(n["midi"]), lo, hi)
        w = {**n, "midi": m}
        if shift:
            w["octave_shift"] = shift
        work.append(w)
    if any("octave_shift" in w for w in work):
        warnings.append(f"Some notes are outside the {instrument}'s range and were moved by octaves.")

    slices = _slices(work)
    layers: list[list[Fingering]] = []
    kept_slices, dropped_all = [], []
    ringing: list[dict] = []
    for sl in slices:
        t = sl[0]["start"]
        chord = chord_at(chords, t)
        ringing = [r for r in ringing if r["end"] > t + 1e-3]
        assign_roles(sl, chord, ringing)
        sl, dropped = _thin(sl, len(tuning))
        dropped_all.extend(dropped)
        sl = _dedupe(sl)
        shape = chord_shape(instrument, chord)
        fings = _fingerings(sl, tuning, max_fret, shape)
        if not fings:
            dropped_all.extend(sl)
            continue
        kept_slices.append((sl, list(ringing)))
        layers.append(fings)
        ringing.extend(sl)
    path = _viterbi(layers, kept_slices)
    placed = []
    for (sl, _), fing in zip(kept_slices, path):
        for n, (s, f) in zip(sl, fing.positions):
            if s < 0:
                dropped_all.append(n)
                continue
            placed.append({**n, "string": s + 1, "string_name": spec["names"][s], "fret": int(f),
                           "note": note_name(n["midi"])})
    placed.sort(key=lambda x: (x["start"], x["string"]))
    if dropped_all:
        warnings.append(f"{len(dropped_all)} note(s) left out on {instrument}: doubled chord tones, or more notes "
                        "than strings at once.")
    return Placement(instrument=instrument, notes=placed, dropped=dropped_all, warnings=warnings)


def _dedupe(sl: list[dict]) -> list[dict]:
    """The same pitch twice in one slice is one note (two detections of one sound)."""
    out, seen = [], set()
    for n in sl:
        if n["midi"] not in seen:
            out.append(n)
            seen.add(n["midi"])
    return out


def _viterbi(layers: list[list[Fingering]], slices) -> list[Fingering]:
    if not layers:
        return []
    cost = [f.cost for f in layers[0]]
    hands = [f.hand for f in layers[0]]
    back = []
    for i in range(1, len(layers)):
        sl, ringing = slices[i]
        prev_sl = slices[i - 1][0]
        dt = sl[0]["start"] - prev_sl[0]["start"]
        still = [n for n in prev_sl if n["end"] > sl[0]["start"] + 1e-3]
        new_cost, new_hands, ptr = [], [], []
        for cur in layers[i]:
            best, arg = np.inf, 0
            for j, prev in enumerate(layers[i - 1]):
                ring_strings = {s for (s, _), n in zip(prev.positions, prev_sl) if s >= 0 and n in still}
                c = cost[j] + cur.cost
                ph = hands[j]
                if ph >= 0 and cur.hand >= 0:
                    move = abs(cur.hand - ph)
                    c += MOVE_COST * move
                    if dt < FAST_SECONDS and move > FAST_JUMP_FRETS:
                        c += FAST_JUMP_COST * (move - FAST_JUMP_FRETS)
                c += RING_CUT_COST * len({s for s, _ in cur.positions} & ring_strings)
                if c < best:
                    best, arg = c, j
            new_cost.append(best)
            # An all-open slice keeps the hand where it was.
            new_hands.append(cur.hand if cur.hand >= 0 else hands[arg])
            ptr.append(arg)
        cost, hands = new_cost, new_hands
        back.append(ptr)
    j = int(np.argmin(cost))
    path = [layers[-1][j]]
    for i in range(len(layers) - 1, 0, -1):
        j = back[i - 1][j]
        path.append(layers[i - 1][j])
    return path[::-1]


# ── 3. per instrument ────────────────────────────────────────────────────

BASS_TOP = 40  # E2: bass lines are moved down until they sit at or below this (G2 -> G1)


def bass_line(notes: list[dict], chords: Optional[list[dict]] = None) -> list[dict]:
    """
    The lowest note of each slice, in the bass register, role root / bass. Slices that are
    only melody (a tune note on its own) have no bass note.
    """
    out = []
    for sl in _slices(notes):
        harmony = [n for n in sl if n.get("role") != "melody"]
        if not harmony:
            continue
        low = min(harmony, key=lambda x: x["midi"])
        m = low["midi"]
        while m > BASS_TOP and m - 12 >= INSTRUMENTS["bass"]["open"][-1]:
            m -= 12
        chord = chord_at(chords, low["start"])
        root = _pc(chord["root"]) if chord else None
        out.append({**{k: v for k, v in low.items() if k != "role"}, "midi": m,
                    "role": "root" if root is not None and m % 12 == root else "bass"})
    return out


def piano_hands(notes: list[dict]) -> list[dict]:
    """Left/right hand per note: split at middle C, then rebalanced so each hand can hold its notes."""
    out = []
    for sl in _slices(notes):
        sl = sorted(_dedupe(sl), key=lambda x: x["midi"])
        left = [n for n in sl if n["midi"] < PIANO_SPLIT]
        right = [n for n in sl if n["midi"] >= PIANO_SPLIT]
        while right and (len(right) > HAND_MAX_NOTES or right[-1]["midi"] - right[0]["midi"] > HAND_MAX_SPAN) \
                and len(left) < HAND_MAX_NOTES:
            left.append(right.pop(0))
        while left and (len(left) > HAND_MAX_NOTES or left[-1]["midi"] - left[0]["midi"] > HAND_MAX_SPAN) \
                and len(right) < HAND_MAX_NOTES:
            right.insert(0, left.pop())
        for hand, group in (("left", left), ("right", right)):
            for n in group:
                out.append({**n, "hand": hand, "note": note_name(n["midi"])})
    return out


def ukulele_notes(notes: list[dict]) -> list[dict]:
    """Chord tones and melody folded into the ukulele's register (C4 and up)."""
    out = []
    for n in notes:
        m, shift = _fit_range(int(n["midi"]), 60, 69 + INSTRUMENTS["ukulele"]["frets"])
        out.append({**n, "midi": m, **({"octave_shift": shift} if shift else {})})
    return out


def map_instruments(notes: list[dict], *, chords: Optional[list[dict]] = None,
                    instruments: tuple[str, ...] = ("guitar", "bass", "ukulele", "piano")) -> dict:
    """{instrument: [placed notes]} plus "warnings"."""
    result: dict = {"warnings": []}
    for inst in instruments:
        if inst == "piano":
            result["piano"] = piano_hands(notes)
            continue
        source = bass_line(notes, chords) if inst == "bass" else ukulele_notes(notes) if inst == "ukulele" else notes
        placement = place_on_fretboard(source, inst, chords=chords)
        result[inst] = placement.notes
        result["warnings"].extend(placement.warnings)
    return result
