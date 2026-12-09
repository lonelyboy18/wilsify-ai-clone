"""
Chord timeline from dsp_pipeline features: every chord, fast passing chords, slash bass.

Two heads, decoded together:
  * Quality head: the core-harmony chromagram (250-1200 Hz) against 19 chord
    templates (maj ... 13, 5) on all 12 roots, cosine similarity minus a small
    complexity prior (a plain triad wins over its add9 when the 9th is weak).
  * Root/bass head: the fast overtone bass tracker (dsp_pipeline.fast_bass, changes
    seen within ~30 ms). A chord whose root is in the bass gets a bonus; afterwards the
    bass also labels inversions and slash chords (C/B, D/F#, Am/G).

This is a template ("mathematical") engine, not a trained network: there is no
labelled data in the repo to train one on. The existing BTC model
(services/pipeline/chords/btc_adapter.py) remains the neural option; both produce
the same span format, so the two can be benchmarked against each other.

Decoding: Viterbi over the 229 states (228 chords + N), with a transition cost that is
low only at "gates": percussive onsets, harmonic novelty in the core band, or a bass
note change. Switching anywhere else is expensive, so a 150 ms passing chord is
allowed exactly when something was actually played there, and noise between attacks
does not flicker the label. Stay-or-switch transitions make each step O(states)
instead of O(states^2): a 3-minute song decodes in well under a second.

Melody over chords (pitch persistence mask): when 3+ pitch classes are sustained, a
core-band pitch class that appears for less than PERSIST_SECONDS is a melody note or
grace note, not harmony, and is turned down before the templates see it. The upper
band (1200+ Hz) never enters chord scoring at all.

The bass note's pitch class is halved inside the core chroma before template scoring:
its overtones reach the core band (B1 -> 247, 494 Hz) and would otherwise turn C/B
into Cmaj7/B. A real maj7 still wins when the upper voicing plays the B.

Slash chords: after decoding, a chord span splits where the bass changes, when the
new bass moves by step (a walk: C -> C/B -> Am -> Am/G) and holds >= BASS_STEP_MIN,
or holds >= BASS_HOLD_MIN whatever the interval. A root-fifth alternating bass under
one chord therefore stays one chord, as chord charts write it.

Key feedback (with key_tracker): diatonic chords of the current key segment get a
small bonus; the decoded progression then goes back to key_tracker.apply_chord_prior,
which decides relative major vs minor from phrase-start/end chords, tonic share,
tonic bass and cadences (G -> Am vs G -> C), so pure natural-minor songs, which never
play the leading tone, still come out as minor.
"""

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from scipy.ndimage import label, maximum_filter1d, uniform_filter1d

SHARP = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
FLAT = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"]

# name: (intervals, symbol suffix, Harte quality, complexity penalty)
QUALITIES: dict[str, tuple[tuple[int, ...], str, str, float]] = {
    "maj": ((0, 4, 7), "", "maj", 0.0),
    "min": ((0, 3, 7), "m", "min", 0.0),
    "7": ((0, 4, 7, 10), "7", "7", 0.04),
    "maj7": ((0, 4, 7, 11), "maj7", "maj7", 0.07),
    "min7": ((0, 3, 7, 10), "m7", "min7", 0.04),
    "6": ((0, 4, 7, 9), "6", "maj6", 0.07),
    "min6": ((0, 3, 7, 9), "m6", "min6", 0.08),
    "dim": ((0, 3, 6), "dim", "dim", 0.07),
    "dim7": ((0, 3, 6, 9), "dim7", "dim7", 0.085),
    "m7b5": ((0, 3, 6, 10), "m7b5", "hdim7", 0.08),
    "aug": ((0, 4, 8), "aug", "aug", 0.085),
    "sus2": ((0, 2, 7), "sus2", "sus2", 0.062),
    "sus4": ((0, 5, 7), "sus4", "sus4", 0.055),
    "7sus4": ((0, 5, 7, 10), "7sus4", "sus4(b7)", 0.08),
    "add9": ((0, 2, 4, 7), "add9", "maj(9)", 0.075),
    "9": ((0, 2, 4, 7, 10), "9", "9", 0.09),
    "11": ((0, 2, 5, 7, 10), "11", "11", 0.11),  # as voiced in practice: the 3rd left out
    "13": ((0, 4, 7, 9, 10), "13", "13", 0.11),  # 1 3 5 b7 13 (the 9th/11th usually omitted)
    "5": ((0, 7), "5", "(1,5)", 0.06),
}
QUALITY_NAMES = list(QUALITIES)
N_STATES = 12 * len(QUALITY_NAMES) + 1
NO_CHORD = N_STATES - 1
DEGREES = {0: "1", 1: "b2", 2: "2", 3: "b3", 4: "3", 5: "4", 6: "b5", 7: "5", 8: "b6", 9: "6", 10: "b7", 11: "7"}

TEMPERATURE = 0.05  # cosine units per nat of log-likelihood
NO_CHORD_SCORE = 0.55  # a voiced frame whose best chord scores under this reads as "N"
ROOT_BASS_BONUS = 0.08
BASS_IN_CORE_WEIGHT = 0.5
CHORD_BASS_BONUS = 0.02  # bass is another chord tone (an inversion)
KEY_BONUS = 0.03
PRIOR_BONUS = 0.08  # another engine's (BTC's) chord, see emission_scores
PRIOR_ROOT_BONUS = 0.03
SWITCH_COST = 14.0  # nats to change chord where nothing was played
GATED_SWITCH_COST = 2.0  # ... and at a full-strength gate
GATE_SPREAD_FRAMES = 2  # a gate also opens the frames either side (onsets are not frame-exact)
NOVELTY_FRAMES = 4  # core-chroma novelty compares the 46 ms before and after a frame
PERSIST_SECONDS = 0.12
PERSIST_LEVEL = 0.35
PERSIST_ATTENUATION = 0.25
MIN_SUSTAINED = 3
BASS_STEP_MIN = 0.08
BASS_HOLD_MIN = 0.5
MIN_SPAN_SECONDS = 0.1
SNAP_SECONDS = 0.04


def spell(pc: int, flats: bool = False) -> str:
    return (FLAT if flats else SHARP)[pc % 12]


def state(root: int, quality: str) -> int:
    return QUALITY_NAMES.index(quality) * 12 + root


def state_parts(s: int) -> tuple[int, str]:
    return s % 12, QUALITY_NAMES[s // 12]


# Each chord tone also brings its own overtones into the chroma: the 3rd and 6th partials
# land a fifth up, the 5th partial a major third up. Templates that expect them stop a
# plain Em (E G B, whose G sounds a D) from reading as Em7. Subtracting overtones from the
# audio instead was tried and removed: real voicings put genuine notes exactly there.
OVERTONE_WEIGHTS = ((7, 0.3), (4, 0.1))


def _templates() -> np.ndarray:
    """(228, 12) unit-length chord templates (with overtones); row = quality_index * 12 + root."""
    rows = []
    for q in QUALITY_NAMES:
        base = np.zeros(12)
        for i, iv in enumerate(QUALITIES[q][0]):
            w = 1.0 if i < 3 else 0.8  # extensions are often voiced softer
            base[iv] += w
            for up, share in OVERTONE_WEIGHTS:
                base[(iv + up) % 12] += w * share
        for r in range(12):
            rows.append(np.roll(base, r))
    t = np.array(rows)
    return t / np.linalg.norm(t, axis=1, keepdims=True)


TEMPLATES = _templates()
PENALTIES = np.repeat([QUALITIES[q][3] for q in QUALITY_NAMES], 12)


@dataclass
class ChordSegment:
    start: float
    end: float
    root: Optional[int]
    quality: Optional[str]
    bass: Optional[int]
    confidence: float
    is_passing: bool = False
    passing_function: Optional[str] = None  # bass_walk | chromatic_approach | secondary_dominant | suspension

    def symbol(self, flats: bool = False) -> str:
        if self.root is None:
            return "N"
        s = spell(self.root, flats) + QUALITIES[self.quality][1]
        return s if self.bass is None or self.bass == self.root else f"{s}/{spell(self.bass, flats)}"

    def harte(self, flats: bool = False) -> str:
        if self.root is None:
            return "N"
        h = f"{spell(self.root, flats)}:{QUALITIES[self.quality][2]}"
        return h if self.bass is None or self.bass == self.root else f"{h}/{DEGREES[(self.bass - self.root) % 12]}"

    def to_dict(self, flats: bool = False) -> dict:
        kind = "no_chord" if self.root is None else ("passing" if self.is_passing else "chord")
        sym = self.symbol(flats)
        return {
            "start": round(self.start, 3), "end": round(self.end, 3),
            "chord": self.harte(flats), "simple": sym, "symbol": sym, "type": kind,
            "root": None if self.root is None else spell(self.root, flats),
            "quality": self.quality,
            "bass": None if self.bass is None else spell(self.bass, flats),
            "is_passing": self.is_passing,
            "passing_function": self.passing_function,
            "confidence": round(float(self.confidence), 2),
        }


@dataclass
class ChordResult:
    segments: list[ChordSegment]
    flats: bool = False
    frame_states: Optional[np.ndarray] = None  # (T,) decoded state per frame
    warnings: list[str] = field(default_factory=list)

    def to_dicts(self) -> list[dict]:
        return [s.to_dict(self.flats) for s in self.segments]


# ── features for decoding ────────────────────────────────────────────────

def persistence_mask(chroma: np.ndarray, frame_rate: float) -> np.ndarray:
    """Turns down short-lived pitch classes while >= MIN_SUSTAINED others are held."""
    out = chroma.copy()
    min_frames = max(1, int(round(PERSIST_SECONDS * frame_rate)))
    active = chroma >= PERSIST_LEVEL
    short = np.zeros_like(active)
    for pc in range(12):
        runs, n = label(active[pc])
        if n == 0:
            continue
        lengths = np.bincount(runs)[1:]
        short_ids = np.where(lengths < min_frames)[0] + 1
        short[pc] = np.isin(runs, short_ids)
    sustained = (active & ~short).sum(axis=0)
    damp = short & (sustained >= MIN_SUSTAINED)[None, :]
    out[damp] *= PERSIST_ATTENUATION
    return out


def change_gates(features, core: np.ndarray) -> np.ndarray:
    """(T,) 0..1: where a chord may change cheaply (onset, harmonic novelty, or bass change)."""
    n = core.shape[1]
    onset = features.onset_envelope[:n].astype(float)
    loud = float(np.percentile(onset, 98)) if n else 0.0
    onset = np.clip(onset / loud, 0, 1) if loud > 0 else np.zeros(n)
    # Only peaks count as onsets (a decaying tail is not an attack).
    onset = np.where(onset >= maximum_filter1d(onset, 5), onset, 0.0)

    k = NOVELTY_FRAMES
    before = uniform_filter1d(core, size=k, axis=1, origin=(k - 1) // 2)
    after = uniform_filter1d(core, size=k, axis=1, origin=-(k // 2))
    num = (before * after).sum(axis=0)
    den = np.linalg.norm(before, axis=0) * np.linalg.norm(after, axis=0) + 1e-9
    novelty = np.clip((1 - num / den) / 0.3, 0, 1)
    novelty = np.where(novelty >= maximum_filter1d(novelty, 5), novelty, 0.0)

    bass = features.bass_midi[:n]
    bass_change = np.zeros(n)
    bass_change[1:] = ((bass[1:] != bass[:-1]) & (bass[1:] >= 0)).astype(float)

    gate = np.maximum.reduce([onset, novelty, bass_change])
    return maximum_filter1d(gate, size=2 * GATE_SPREAD_FRAMES + 1)


def _key_diatonic(key: Optional[str]) -> set[int]:
    """States diatonic to `key` ("C Major" / "A Minor"); empty when unknown."""
    if not key:
        return set()
    name, mode = key.rsplit(" ", 1)
    names = SHARP if name in SHARP else FLAT
    if name not in names:
        return set()
    tonic = names.index(name)
    if mode.lower() == "minor":
        tonic = (tonic + 3) % 12  # same chords as the relative major
    triads = {0: "maj", 2: "min", 4: "min", 5: "maj", 7: "maj", 9: "min", 11: "dim"}
    sevenths = {0: "maj7", 2: "min7", 4: "min7", 5: "maj7", 7: "7", 9: "min7", 11: "m7b5"}
    out = set()
    for deg, q in triads.items():
        out.add(state((tonic + deg) % 12, q))
        out.add(state((tonic + deg) % 12, sevenths[deg]))
    out.add(state((tonic + 4) % 12, "maj"))  # V of the relative minor (E in C / A minor)
    out.add(state((tonic + 4) % 12, "7"))
    return out


def prior_frames(prior_spans: Optional[list[dict]], times: np.ndarray) -> np.ndarray:
    """
    (T,) chord state per frame from another engine's Harte spans (BTC: [{start, end, chord}]),
    -1 where it has no chord or a quality this engine does not model. Only the root and
    quality are used: the bass comes from this engine's own fast bass head.
    """
    from .chords.harte import parse

    out = np.full(times.size, -1, dtype=int)
    harte_to_quality = {v[2]: k for k, v in QUALITIES.items()}
    for span in prior_spans or []:
        try:
            label = parse(str(span["chord"]))
        except ValueError:
            continue
        if label.no_chord:
            continue
        root_name, _, rest = label.harte.partition(":")
        quality = harte_to_quality.get(rest.split("/")[0])
        root = (SHARP.index(root_name[0]) + root_name.count("#") - root_name.count("b")) % 12
        sel = (times >= float(span["start"])) & (times < float(span["end"]))
        out[sel] = state(root, quality) if quality else -2 - root  # -2-root: root known, quality not
    return out


# Gate 3: extended chords outside the key (maj7, 9, aug, m7b5, ...) lose EXTENSION_PENALTY of their
# score unless their distinctive tone is really played: present in the core chroma at
# EXTENSION_TRUE_LEVEL, or at EXTENSION_OVERTONE_LEVEL when that pitch class is also where a chord
# tone's or the bass note's 3rd/5th partial lands (a fifth / major third above it).
EXTENDED_QUALITIES = ("maj7", "9", "11", "13", "aug", "m7b5", "add9")
EXTENSION_PENALTY = 0.15
EXTENSION_TRUE_LEVEL = 0.5
EXTENSION_OVERTONE_LEVEL = 0.65


def _extension_penalty(scores: np.ndarray, core: np.ndarray, bass: np.ndarray, keys: list[Optional[str]]) -> None:
    cache: dict = {}
    for t, key in enumerate(keys):
        if not key:
            continue
        if key not in cache:
            cache[key] = _key_diatonic(key)
        diatonic = cache[key]
        frame = core[:, t]
        if frame.max() <= 0:
            continue
        for q in EXTENDED_QUALITIES:
            intervals = QUALITIES[q][0]
            ext = intervals[3:] if q != "aug" else (8,)
            qi = QUALITY_NAMES.index(q)
            for root in range(12):
                st = qi * 12 + root
                if st in diatonic:
                    continue
                tones = [(root + iv) % 12 for iv in intervals]
                if bass[t] >= 0:
                    tones.append(int(bass[t]) % 12)
                partials = {(x + 7) % 12 for x in tones} | {(x + 4) % 12 for x in tones}
                real = all(frame[(root + e) % 12] >= (EXTENSION_OVERTONE_LEVEL if (root + e) % 12 in partials
                                                      else EXTENSION_TRUE_LEVEL) for e in ext)
                if not real:
                    scores[st, t] *= 1.0 - EXTENSION_PENALTY


def emission_scores(features, key_at_frame: Optional[list[Optional[str]]] = None,
                    prior_spans: Optional[list[dict]] = None) -> np.ndarray:
    """
    (N_STATES, T) cosine-based chord scores (higher = better). `prior_spans`: another
    engine's chords (BTC) as a prior: its chord gains PRIOR_BONUS, chords on its root
    PRIOR_ROOT_BONUS. Timing still comes from this engine's gates and bass, so BTC's
    quality judgement is combined with the fast bass and the passing-chord decoder.
    """
    core = persistence_mask(features.chroma_core, features.frame_rate)
    n = core.shape[1]
    bass = features.bass_midi[:n]
    has_bass = bass >= 0
    # The bass note's own overtones (B1: 247, 494 Hz ...) land in the core band and would turn
    # C/B into Cmaj7/B. The bass head reports that note; in the quality head it only counts
    # where the upper voicing plays it clearly.
    if np.any(has_bass):
        cols = np.where(has_bass)[0]
        core = core.copy()
        core[bass[cols] % 12, cols] *= BASS_IN_CORE_WEIGHT
    norms = np.linalg.norm(core, axis=0)
    unit = np.where(norms > 1e-9, core / np.maximum(norms, 1e-9), 0.0)
    scores = np.empty((N_STATES, n), dtype=np.float32)
    scores[:-1] = TEMPLATES @ unit - PENALTIES[:, None]

    if np.any(has_bass):
        pc = np.where(has_bass, bass % 12, 0)
        roots = np.arange(N_STATES - 1) % 12
        root_hit = (roots[:, None] == pc[None, :]) & has_bass[None, :]
        scores[:-1] += ROOT_BASS_BONUS * root_hit
        member = np.zeros((N_STATES - 1, n), bool)
        for qi, q in enumerate(QUALITY_NAMES):
            for iv in QUALITIES[q][0][1:]:
                member[qi * 12:(qi + 1) * 12] |= ((np.arange(12)[:, None] + iv) % 12 == pc[None, :])
        scores[:-1] += CHORD_BASS_BONUS * (member & has_bass[None, :])

    if key_at_frame is not None:
        cache: dict = {}
        for t, key in enumerate(key_at_frame[:n]):
            if key not in cache:
                cache[key] = np.array(sorted(_key_diatonic(key)), dtype=int)
            idx = cache[key]
            if idx.size:
                scores[idx, t] += KEY_BONUS

    if key_at_frame is not None:
        _extension_penalty(scores, core, bass, key_at_frame[:n])

    if prior_spans:
        prior = prior_frames(prior_spans, features.times[:n])
        roots = np.arange(N_STATES - 1) % 12
        for t in np.flatnonzero(prior != -1):
            p = prior[t]
            root = p % 12 if p >= 0 else -2 - p
            scores[:-1, t] += PRIOR_ROOT_BONUS * (roots == root)
            if p >= 0:
                scores[p, t] += PRIOR_BONUS - PRIOR_ROOT_BONUS

    voiced = features.voiced[:n] & (norms > 1e-9)
    scores[-1] = np.where(voiced, NO_CHORD_SCORE, 1.0)
    scores[:-1, ~voiced] = 0.0
    return scores


# ── decoding ─────────────────────────────────────────────────────────────

def viterbi(scores: np.ndarray, gates: np.ndarray) -> np.ndarray:
    """Stay-or-switch Viterbi: (N_STATES, T) scores, (T,) gates -> (T,) states."""
    s, n = scores.shape
    if n == 0:
        return np.zeros(0, dtype=int)
    loglik = scores / TEMPERATURE
    switch = SWITCH_COST - (SWITCH_COST - GATED_SWITCH_COST) * np.clip(gates, 0, 1)
    delta = loglik[:, 0].astype(np.float64)
    back = np.zeros((n, s), dtype=np.int32)
    idx = np.arange(s)
    for t in range(1, n):
        best = int(np.argmax(delta))
        moved = delta[best] - switch[t]
        stay_better = delta >= moved
        back[t] = np.where(stay_better, idx, best)
        delta = np.where(stay_better, delta, moved) + loglik[:, t]
    path = np.empty(n, dtype=int)
    path[-1] = int(np.argmax(delta))
    for t in range(n - 1, 0, -1):
        path[t - 1] = back[t, path[t]]
    return path


def _runs(values: np.ndarray) -> list[tuple[int, int, int]]:
    """(value, start_frame, end_frame_exclusive) runs."""
    out = []
    if values.size == 0:
        return out
    cut = np.flatnonzero(np.diff(values)) + 1
    starts = np.r_[0, cut]
    ends = np.r_[cut, values.size]
    return [(int(values[a]), int(a), int(b)) for a, b in zip(starts, ends)]


def _split_by_bass(root: Optional[int], a: int, b: int, bass_pc: np.ndarray, frame_rate: float) -> list[tuple[int, int, Optional[int]]]:
    """
    Splits one chord span where the bass walks or holds a new note; returns (a, b, bass_pc
    or None). "No bass" (-1) is a value of its own, never filled in from a neighbour: a
    stray detection must not become the bass of a whole chord.
    """
    step_min = BASS_STEP_MIN * frame_rate
    hold_min = BASS_HOLD_MIN * frame_rate
    merged: list[list[int]] = []
    for v, s, e in _runs(bass_pc[a:b]):
        s, e = s + a, e + a
        if merged and (e - s) < step_min:
            merged[-1][2] = e  # too short to count: part of what came before
        elif merged and merged[-1][0] == v:
            merged[-1][2] = e
        else:
            merged.append([v, s, e])
    if not merged:
        return [(a, b, None)]
    if len(merged) > 1 and (merged[0][2] - merged[0][1]) < step_min:  # a too-short first run joins the next
        merged[1][1] = merged[0][1]
        merged.pop(0)
    out = [merged[0]]
    for v, s, e in merged[1:]:
        prev = out[-1][0]
        step = prev >= 0 and v >= 0 and min((v - prev) % 12, (prev - v) % 12) in (1, 2)
        if v >= 0 and ((step and e - s >= step_min) or e - s >= hold_min or v == root):
            out.append([v, s, e])
        else:
            out[-1][2] = e
    return [(s, e, v if v >= 0 else None) for v, s, e in out]


def decode(features, *, key_at_frame: Optional[list[Optional[str]]] = None,
           beats: Optional[list[float]] = None, flats: bool = False,
           prior_spans: Optional[list[dict]] = None, strictness: float = 1.0) -> ChordResult:
    """
    Chord timeline for a DSPFeatures. `key_at_frame`: key per frame (from key_tracker) or
    None. `prior_spans`: another engine's Harte spans (BTC), blended in as a prior.
    `strictness` (>= 1, audio_intelligence.diagnose): scales the evidence a short chord needs.
    """
    n = features.times.size
    if n == 0:
        return ChordResult(segments=[], flats=flats, warnings=["No audio frames to decode."])
    fr = features.frame_rate
    scores = emission_scores(features, key_at_frame, prior_spans)
    gates = change_gates(features, features.chroma_core)
    path = viterbi(scores, gates)

    bass_pc = np.where(features.bass_midi[:n] >= 0, features.bass_midi[:n] % 12, -1)
    hop_t = 1.0 / fr
    times = features.times
    segs: list[ChordSegment] = []
    for st, a, b in _runs(path):
        if st == NO_CHORD:
            segs.append(ChordSegment(float(times[a]), float(times[b - 1]) + hop_t, None, None, None,
                                     _confidence(scores, st, a, b)))
            continue
        root, quality = state_parts(st)
        for sa, sb, bass in _split_by_bass(root, a, b, bass_pc, fr):
            segs.append(ChordSegment(float(times[sa]), float(times[sb - 1]) + hop_t, root, quality,
                                     bass if bass is not None and bass >= 0 else None,
                                     _confidence(scores, st, sa, sb)))
    segs = _drop_slivers(segs)
    segs = _snap(segs, beats)
    key_of = (lambda t: key_at_frame[min(int(np.searchsorted(times, t)), len(key_at_frame) - 1)]) if key_at_frame else (lambda t: None)
    segs = filter_passing(segs, features, gates, beats=beats, key_of=key_of, strictness=strictness)
    return ChordResult(segments=segs, flats=flats, frame_states=path)


def _confidence(scores: np.ndarray, st: int, a: int, b: int) -> float:
    """Chosen chord's mean score, discounted by how close the best *other root* came."""
    chosen = float(scores[st, a:b].mean())
    if st == NO_CHORD:
        return round(float(np.clip(1.0 - scores[:-1, a:b].max(axis=0).mean(), 0, 1)), 2)
    root = st % 12
    others = np.delete(scores[:-1, a:b], np.arange(root, N_STATES - 1, 12), axis=0).max(axis=0).mean()
    fit = np.clip((chosen - 0.55) / 0.4, 0, 1)
    margin = np.clip((chosen - float(others)) / 0.1, 0, 1)
    return round(float(0.6 * fit + 0.4 * margin), 2)


def _same_chord(a: ChordSegment, b: ChordSegment) -> bool:
    """Same root and quality, and the same bass (a bass equal to the root is no bass: "G" == "G")."""
    def bass(x):
        return None if x.bass is None or x.bass == x.root else x.bass
    return (a.root, a.quality, bass(a)) == (b.root, b.quality, bass(b))


def _drop_slivers(segs: list[ChordSegment]) -> list[ChordSegment]:
    """Spans under MIN_SPAN_SECONDS join the neighbour they resemble (same root first)."""
    out: list[ChordSegment] = []
    for s in segs:
        if out and (s.end - s.start) < MIN_SPAN_SECONDS:
            out[-1].end = s.end
            continue
        if out and (out[-1].end - out[-1].start) < MIN_SPAN_SECONDS:
            s.start = out[-1].start
            out.pop()
        if out and _same_chord(out[-1], s):
            out[-1].end = s.end
            out[-1].confidence = max(out[-1].confidence, s.confidence)
            continue
        out.append(s)
    return out


def _grid(beats: list[float]) -> np.ndarray:
    """16th-note grid between beats (4 subdivisions per beat)."""
    b = np.asarray(sorted(beats), dtype=float)
    if b.size < 2:
        return b
    pts = [b[:-1] + (b[1:] - b[:-1]) * k / 4.0 for k in range(4)]
    return np.sort(np.concatenate(pts + [b[-1:]]))


def _snap(segs: list[ChordSegment], beats: Optional[list[float]]) -> list[ChordSegment]:
    """Moves each boundary onto the 16th grid when one is within SNAP_SECONDS."""
    if not beats or len(beats) < 2 or len(segs) < 2:
        return segs
    grid = _grid(beats)
    for left, right in zip(segs, segs[1:]):
        t = right.start
        g = grid[np.argmin(np.abs(grid - t))]
        if abs(g - t) <= SNAP_SECONDS and left.start < g < right.end:
            left.end = right.start = float(g)
    return segs


# ── 3-gate passing-chord filter ──────────────────────────────────────────
#
# Runs on the decoded spans with lookahead (C_prev -> C_pass -> C_next), which a first-order
# Viterbi cannot see. A "short" span is under one beat (and between PASSING_MIN_SECONDS and
# PASSING_MAX_SECONDS; 0.45 s without a beat grid).
#   Gate 1, multi-voice shift: a short span must change the bass (by 1, 2 or 5 semitones) or
#     change at least 2 core pitch classes at an attack, measured in absolute levels (see
#     absolute_core_chroma). One moving note over a held chord is a melody note, an ornament or
#     noise, not a chord.
#   Gate 2, function: a short span is a passing chord only as one of
#     bass_walk           C -> C/B -> Am: the bass steps (1-2 semitones) the same way twice;
#     chromatic_approach  C -> C#dim7 -> Dm: its root is a semitone from the next chord's;
#     secondary_dominant  C -> E7 -> Am: it is the major/dominant-7th chord a fifth above the next;
#     suspension          D -> Dsus4 -> D: sus2/sus4 on the same root as a neighbour, the 4th (or
#                         2nd) rising against that neighbour with SUS_RATIO times the 3rd's energy
#                         (bass partials left out, see _third_absent), re-attacked in at least
#                         SUS_MIN_VOICES voices (a strum, not one added melody note).
#   Pruning: a short span failing gate 1, or a short (< PRUNE_MAX_SECONDS) non-diatonic span with
#     no function and no hard attack, is an artifact (string squeak, vocal formant, overtone
#     bleed) and merges into the chord before it. Other short spans stay, as plain chords.
#   Gate 3 (key prior / overtones) is in the emission scores, see _extension_penalty.

PASSING_MIN_SECONDS = 0.12
PASSING_MAX_SECONDS = 0.45
PRUNE_MAX_SECONDS = 0.35
SHIFT_DELTA = 1.0  # change in log salience (~2.7x in level) that counts as a pitch class moving
SHIFT_PRESENT = 0.4  # ... for pitch classes at least this share of the loudest one
PRESENCE_ON = 0.6  # share of the loudest pitch class above which a pitch class is sounding
PRESENCE_OFF = 0.45  # ... and below which it is not (between the two: unchanged, hysteresis)
CORE_LOW_MIDI, CORE_HIGH_MIDI = 59, 86  # the core band, ~247-1175 Hz
HARD_ATTACK = 0.5  # gate strength at a span's start that counts as a real attack
SUS_RATIO = 1.6  # the 4th (2nd) must have this many times the 3rd's energy (bass partials left out)
SUS_MIN_VOICES = 3
RESTRIKE_DELTA = 0.3
BASS_SHIFT_STEPS = {1, 2, 5}


def absolute_core_chroma(features) -> np.ndarray:
    """
    (12, T) core-band (250-1200 Hz) chroma in absolute log salience, NOT normalised per frame.
    Gate 1 compares levels across chords: with per-frame normalisation a loud ornament makes the
    held chord's notes look like they dropped out, so one new note would read as two changes.
    """
    from .dsp_pipeline import FMIN_MIDI

    S = features.pitch_salience
    out = np.zeros((12, S.shape[1]), dtype=np.float32)
    for r in range(S.shape[0]):
        midi = FMIN_MIDI + r
        if CORE_LOW_MIDI <= midi <= CORE_HIGH_MIDI:
            out[midi % 12] = np.maximum(out[midi % 12], S[r])
    return out


def _span_frames(times: np.ndarray, s: ChordSegment) -> np.ndarray:
    return np.flatnonzero((times >= s.start) & (times < s.end))


def _bass_of(s: ChordSegment) -> int:
    return s.bass if s.bass is not None else s.root


def _signed_step(a: int, b: int) -> int:
    d = (b - a) % 12
    return d - 12 if d > 6 else d


def _level(absolute: np.ndarray, frames: np.ndarray) -> np.ndarray:
    return absolute[:, frames].mean(axis=1) if frames.size else np.zeros(12)


PARTIAL_STEPS = (19, 28, 31)  # partials 3, 5 and 6 of a note, in semitones above it


def _peak_midi(frames: np.ndarray) -> np.ndarray:
    """Per pitch class, the core-band MIDI note with the most (linear) salience over `frames`."""
    from .dsp_pipeline import FMIN_MIDI

    features = features_ref[0]
    out = np.full(12, -100)
    if features is None or frames.size == 0:
        return out
    lin = np.expm1(features.pitch_salience[:, frames]).mean(axis=1)
    best = np.zeros(12)
    for r in range(lin.size):
        midi = FMIN_MIDI + r
        if CORE_LOW_MIDI <= midi <= CORE_HIGH_MIDI and lin[r] > best[midi % 12]:
            best[midi % 12], out[midi % 12] = lin[r], midi
    return out


def _gate1(prev: ChordSegment, s: ChordSegment, absolute: np.ndarray, times: np.ndarray, gates: np.ndarray,
           hard_attack: float = HARD_ATTACK) -> bool:
    if (s.bass is not None and abs(_signed_step(_bass_of(prev), _bass_of(s))) in BASS_SHIFT_STEPS
            and _bass_held(s, times) and _bass_replaced(prev, s, times)):
        return True
    fp, fs = _span_frames(times, prev), _span_frames(times, s)
    if fp.size == 0 or fs.size == 0:
        return False
    before = _level(absolute, fp[-min(fp.size, 10):])  # the end of the previous chord
    during = _level(absolute, fs)
    # A voice "moves" when it starts or stops sounding, not when it just gets louder (a re-strum
    # of the same chord raises every voice but changes none).
    lb, ld = max(float(before.max()), 1e-6), max(float(during.max()), 1e-6)
    # Both against the previous chord's own scale: a loud ornament must not make the ringing
    # chord tones look as if they stopped.
    starts = (before < PRESENCE_OFF * lb) & (during >= PRESENCE_ON * ld)
    stops = (before >= PRESENCE_ON * lb) & (during < PRESENCE_OFF * lb)
    # Only chord tones count as voices: a pitch class in neither chord is leakage or melody.
    tones = np.zeros(12, bool)
    for c in (prev, s):
        tones[[(c.root + i) % 12 for i in QUALITIES[c.quality][0]]] = True
    moved = (starts | stops) & tones
    delta = during - before
    # One new note brings its own partials (the 3rd and 6th a twelfth / 19 and 31 semitones up, the
    # 5th 28 semitones up): those are not a second voice. A moved pitch class whose strongest pitch
    # sits exactly there above another moved one, and is no louder, is dropped. Octave-exact, so
    # F3 + A3 (a real third) stays two voices.
    level = np.maximum(during, before)
    peak = _peak_midi(fs)
    for pc in np.flatnonzero(moved):
        for low in np.flatnonzero(moved):
            if (low != pc and peak[pc] - peak[low] in PARTIAL_STEPS
                    and np.sign(delta[low]) == np.sign(delta[pc]) and level[pc] <= level[low]):
                moved[pc] = False
                break
    attack = float(gates[max(0, fs[0] - 2):fs[0] + 3].max()) >= hard_attack
    return int(moved.sum()) >= 2 and attack


BASS_HOLD_SHARE = 0.7  # share of a span's frames the new bass note must be tracked in


def _bass_held(s: ChordSegment, times: np.ndarray) -> bool:
    """Is s's bass note tracked through most of the span (not a flicker of the bass tracker)?"""
    features = features_ref[0]
    if features is None or s.bass is None:
        return True
    f = _span_frames(times, s)
    f = f[f < features.bass_midi.size]
    if f.size == 0:
        return False
    tracked = features.bass_midi[f]
    return float(np.mean((tracked >= 0) & (tracked % 12 == s.bass % 12))) >= BASS_HOLD_SHARE


def _bass_replaced(prev: ChordSegment, s: ChordSegment, times: np.ndarray) -> bool:
    """
    Did the bass really move? Over the span the new bass note must be at least as salient as the
    old one: a tracker flicker leaves the old note ringing louder underneath.
    """
    from .dsp_pipeline import FMIN_MIDI

    features = features_ref[0]
    if features is None:
        return True
    fp, fs = _span_frames(times, prev), _span_frames(times, s)
    n = features.bass_midi.size
    fp, fs = fp[fp < n], fs[fs < n]
    old, new = features.bass_midi[fp[-10:]], features.bass_midi[fs]
    old, new = old[old >= 0], new[new >= 0]
    if old.size == 0 or new.size == 0:
        return True
    rows = [int(np.bincount(v).argmax()) - FMIN_MIDI for v in (old, new)]
    if not all(0 <= r < features.pitch_salience.shape[0] for r in rows):
        return True
    lin = np.expm1(features.pitch_salience[:, fs])
    return float(lin[rows[1]].mean()) >= float(lin[rows[0]].mean())


BASS_PARTIALS = (12, 19, 24, 28, 31, 34, 36)  # partials 2-8 of the bass note, in semitones above it
features_ref: list = [None]  # the DSPFeatures filter_passing is working on (for _third_absent)


def _third_absent(s: ChordSegment, features, frames: np.ndarray, ext_pc: int) -> bool:
    """
    Is the 3rd really gone? Its level in the core band, leaving out the pitches where the bass
    note's own partials land (D2's 5th partial is F#4: it would fake a 3rd under Dsus4), must be
    at most 1/SUS_RATIO of the 4th's (or 2nd's) level, in linear terms.
    """
    from .dsp_pipeline import FMIN_MIDI

    if features is None or frames.size == 0:
        return False
    S = features.pitch_salience
    third, ext = 0.0, 0.0
    for f in frames:
        b = int(features.bass_midi[f]) if f < features.bass_midi.size else -1
        skip = {b + k for k in BASS_PARTIALS} if b >= 0 else set()
        for r in range(S.shape[0]):
            midi = FMIN_MIDI + r
            if not CORE_LOW_MIDI <= midi <= CORE_HIGH_MIDI or midi in skip:
                continue
            v = float(np.expm1(S[r, f]))
            if midi % 12 in ((s.root + 3) % 12, (s.root + 4) % 12):
                third = max(third, v)
            elif midi % 12 == ext_pc:
                ext = max(ext, v)
    return ext >= SUS_RATIO * max(third, 1e-9)


def _restruck(prev: ChordSegment, s: ChordSegment, absolute: np.ndarray, times: np.ndarray) -> set[int]:
    """Pitch classes that sound again at s's start (a strum re-attacks every voice; an ornament adds one)."""
    fp, fs = _span_frames(times, prev), _span_frames(times, s)
    if fp.size < 2 or fs.size < 2:
        return set()
    before = absolute[:, fp[-3:]].mean(axis=1)
    after = absolute[:, fs[:4]].max(axis=1)
    present = after >= SHIFT_PRESENT * max(float(after.max()), 1e-6)
    return set(int(pc) for pc in np.flatnonzero(present & (after - before >= RESTRIKE_DELTA)))


def _function(prev: ChordSegment, s: ChordSegment, nxt: ChordSegment, absolute: np.ndarray,
              times: np.ndarray) -> Optional[str]:
    # A new root a semitone from the next chord's is a chromatic approach (C -> C#dim7 -> Dm), even
    # when the bass also steps; an inversion of the previous chord over a stepping bass is a walk.
    if s.root != prev.root and s.root != nxt.root and (nxt.root - s.root) % 12 in (1, 11):
        return "chromatic_approach"
    d1, d2 = _signed_step(_bass_of(prev), _bass_of(s)), _signed_step(_bass_of(s), _bass_of(nxt))
    if d1 and d2 and abs(d1) <= 2 and abs(d2) <= 2 and (d1 > 0) == (d2 > 0):
        return "bass_walk"
    if s.quality in ("sus2", "sus4", "7sus4") and s.root in (prev.root, nxt.root):
        neighbour = prev if prev.root == s.root else nxt
        f, fn = _span_frames(times, s), _span_frames(times, neighbour)
        if f.size and fn.size:
            ext_pc = (s.root + (2 if s.quality == "sus2" else 5)) % 12
            rises = _level(absolute, f)[ext_pc] - _level(absolute, fn)[ext_pc] >= SHIFT_DELTA
            # A sus chord is played (strummed again: several voices re-attack); a melody note over a
            # ringing chord only adds itself. The 3rd itself is often masked by the bass's 5th
            # partial (D2 -> F#4), so its drop cannot be the test.
            # The strum must re-attack the sus chord itself: root, fifth and the 4th (2nd).
            struck = _restruck(prev, s, absolute, times)
            core = {s.root, (s.root + 7) % 12, ext_pc}
            if (rises and len(struck & core) >= SUS_MIN_VOICES
                    and _third_absent(s, features_ref[0], f, ext_pc)):
                return "suspension"
    if (s.root - nxt.root) % 12 == 7 and s.quality in ("maj", "7"):
        return "secondary_dominant"
    return None


def filter_passing(segs: list[ChordSegment], features, gates: np.ndarray, *, beats: Optional[list[float]] = None,
                   key_of=lambda t: None, strictness: float = 1.0) -> list[ChordSegment]:
    """
    Gates 1 and 2 plus pruning on decoded spans; sets is_passing / passing_function.
    `strictness` > 1 (a noisy or clipped recording) raises the attack, minimum-length and
    pruning thresholds together.
    """
    k = max(1.0, float(strictness))
    hard_attack = min(0.95, HARD_ATTACK * k)
    min_seconds, prune_seconds = PASSING_MIN_SECONDS * k, PRUNE_MAX_SECONDS * k
    absolute = absolute_core_chroma(features)
    features_ref[0] = features
    times = features.times
    limit = PASSING_MAX_SECONDS
    if beats and len(beats) >= 2:
        limit = min(limit, float(np.median(np.diff(beats))))
    changed = True
    while changed:
        changed = False
        # Shortest spans first: the likeliest artifacts. Left to right, the chord that resumes
        # between two ornaments would be judged (and merged away) before the ornaments themselves.
        for i in sorted(range(1, len(segs) - 1), key=lambda k: segs[k].end - segs[k].start):
            prev, s, nxt = segs[i - 1], segs[i], segs[i + 1]
            d = s.end - s.start
            if s.root is None or prev.root is None or d > limit:
                continue
            s.is_passing, s.passing_function = False, None
            func = _function(prev, s, nxt, absolute, times) if nxt.root is not None else None
            gate1 = _gate1(prev, s, absolute, times, gates, hard_attack)
            if func and (gate1 or func == "suspension") and d >= min_seconds:
                s.is_passing, s.passing_function = True, func
                continue
            diatonic = state(s.root, s.quality) in _key_diatonic(key_of(s.start))
            f = _span_frames(times, s)
            hard = f.size > 0 and float(gates[max(0, f[0] - 2):f[0] + 3].max()) >= hard_attack
            if not gate1 or (d < prune_seconds and not diatonic and not hard) or d < min_seconds:
                prev.end = s.end  # an artifact: the chord before it simply continues
                del segs[i]
                if i < len(segs) and _same_chord(segs[i], prev):
                    prev.end = segs[i].end
                    del segs[i]
                changed = True
                break
    return segs


# ── timeline helpers ─────────────────────────────────────────────────────

def beat_position(time: float, beats: list[float], downbeats: list[float]) -> Optional[str]:
    """"bar.beat" (1-based) for `time`, e.g. "3.2"; None without a beat grid."""
    if not beats or not downbeats:
        return None
    b = np.asarray(beats)
    d = np.asarray(downbeats)
    bar = int(np.searchsorted(d, time + 1e-6, side="right"))
    if bar == 0:
        return None
    bar_start = d[bar - 1]
    beat = int(np.searchsorted(b, time + 1e-6, side="right")) - int(np.searchsorted(b, bar_start - 1e-6))
    return f"{bar}.{max(1, beat)}"


def key_per_frame(times: np.ndarray, key_segments: list[dict]) -> list[Optional[str]]:
    out: list[Optional[str]] = []
    j = 0
    for t in times:
        while j + 1 < len(key_segments) and t >= key_segments[j + 1]["start"]:
            j += 1
        out.append(key_segments[j]["key"] if key_segments and t >= key_segments[0]["start"] else None)
    return out


def uses_flats(key: Optional[str]) -> bool:
    if not key:
        return False
    name = key.split()[0]
    return "b" in name or key in ("F Major", "D Minor", "G Minor", "C Minor", "F Minor")


@dataclass
class HarmonyResult:
    key: dict  # key_tracker.KeyTrackResult.to_dict(), refined by the chord prior
    chords: list[dict]
    warnings: list[str] = field(default_factory=list)


def analyze_harmony(features, *, beats: Optional[list[float]] = None,
                    downbeats: Optional[list[float]] = None) -> HarmonyResult:
    """
    Key and chords together: key profiles -> chords (with a diatonic bonus) -> chord prior
    back into the key (relative major/minor) -> chords re-spelled for the final key.
    """
    from .key_tracker import apply_chord_prior, track_keys

    keys = track_keys(features)
    first = decode(features, key_at_frame=key_per_frame(features.times, keys.key_segments), beats=beats)
    keys = apply_chord_prior(keys, first.to_dicts(), downbeats=downbeats)
    first.flats = uses_flats(keys.key)
    return HarmonyResult(key=keys.to_dict(), chords=first.to_dicts(), warnings=first.warnings)
