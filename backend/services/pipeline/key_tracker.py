"""
Key detection that works on a live stream and on a whole song, with modulations.

Input: chroma frames from dsp_pipeline (core harmony + bass), one frame every ~11.6 ms.
The same KeyTracker runs live (frames arrive in small blocks) and offline (the whole
song is fed through it), so a file and a microphone give the same kind of answer.

  * Scoring: each of the 24 major/minor keys is the correlation of the chroma with a
    blend of the Krumhansl-Kessler and Temperley key profiles (the v2 engine's blend),
    plus a small bonus when the key's tonic is in the bass.
  * Instant lock: once ~0.6 s of pitched sound has arrived and one key clearly leads,
    or at the latest after 1.2 s, the tracker emits a key. It may revise that first
    guess during the first anchor window (6 s) if the evidence turns: that is a
    correction, not a modulation, and is reported as one ("key_revised").
  * Modulation, in two steps. (1) A fast 1.5 s window notices that another key explains
    clearly more of what was just played than the current key (less energy outside its
    scale). (2) The new key is chosen by the 6 s anchor window when it already disagrees with the
    current key, else from everything heard since that moment, and
    logged once it leads with confidence > 0.80, has held for >= 350 ms, and the
    evidence spans a scale (see MIN_PITCH_CLASSES). If the old key fits again first, the
    departure is dropped. Why not decide on the 1.5 s window alone, as the spec says: with
    chords lasting ~2 s it often holds one chord, and one chord fits several keys (a D
    chord after C -> G reads as D major).
    The out-of-scale test is ours, not the spec's: without it a song that sits on its
    V chord for two bars "modulates" to the dominant, because a lone G triad fits G
    major better than C major. A true modulation brings notes outside the old scale
    (C -> G brings F#). Cost: a change to the relative key (C -> Am) is only seen when
    the new key's leading tone (G#) appears, which is how such passages usually sound.
  * A single chord (an E major in A minor) cannot establish a new key: the evidence
    must hold MIN_PITCH_CLASSES distinct pitch classes.
  * Every segment, not only the first, may be revised during its first anchor window:
    a fast window that has just heard a D chord after modulating from C to G may call
    the new key D major; the next seconds (D G Em D) settle it as G major.
  * Modes: major/minor are what the profiles can tell apart reliably. A mode name
    (Dorian, Mixolydian, Lydian, Phrygian) is added only as `mode_hint` when the
    mode's characteristic degree clearly outweighs the major/minor one.

Offline, segments shorter than MIN_SEGMENT_SECONDS are merged into a neighbour: a
whole-song answer has no reason to show a two-second key.
"""

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

# Same profiles and blend as services/analysis_engine.py (v2), so both engines agree.
KK_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
KK_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
TEMPERLEY_MAJOR = np.array([5.0, 2.0, 3.5, 2.0, 4.5, 4.0, 2.0, 4.5, 2.0, 3.5, 1.5, 4.0])
TEMPERLEY_MINOR = np.array([5.0, 2.0, 3.5, 4.5, 2.0, 4.0, 2.0, 4.5, 3.5, 2.0, 1.5, 4.0])
PROFILES = {
    "major": 0.65 * KK_MAJOR + 0.35 * TEMPERLEY_MAJOR,
    "minor": 0.65 * KK_MINOR + 0.35 * TEMPERLEY_MINOR,
}
SCALES = {
    "major": (0, 2, 4, 5, 7, 9, 11),
    "minor": (0, 2, 3, 5, 7, 8, 10, 11),  # natural minor + the harmonic minor's leading tone
}
BASS_BONUS = 0.15

SHARP_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
FLAT_NAMES = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"]
FLAT_MAJOR = {1, 3, 5, 8, 10}  # Db Eb F Ab Bb (Gb/F# spelled F#)
FLAT_MINOR = {0, 2, 5, 7, 10, 3}  # Cm Dm Fm Gm Bbm Ebm

# Timing (seconds).
LOCK_MIN_VOICED = 0.6
LOCK_MAX_VOICED = 1.2
LOCK_CONFIDENCE = 0.55
FAST_WINDOW = 1.5
ANCHOR_WINDOW = 6.0
MODULATION_CONFIDENCE = 0.80
MODULATION_HOLD = 0.35
# The candidate key must leave this much less of the fast window's chroma unexplained than the
# current key does (out-of-scale share, current minus candidate). Overtones put some energy outside
# any scale, so a relative test is steadier than an absolute one.
MODULATION_OUT_OF_KEY = 0.10
# The same test when confirming over a longer window, where the new notes are diluted by the
# chords both keys share (C G D: the F# is ~8 % of the energy).
CONFIRM_OUT_OF_KEY = 0.05
REVISE_CONFIDENCE = 0.70
REVISE_MIN_AGE = 3.0  # seconds of a segment before its key may be revised
REVISE_MARGIN = 0.10  # score lead (correlation units) the anchor's key needs over the current one
# A key needs a scale's worth of evidence: one triad plus its overtones shows 3-4 pitch classes,
# two or more chords show 5+. Without this a minor song "modulates" on every V chord.
MIN_PITCH_CLASSES = 5
PITCH_CLASS_LEVEL = 0.3  # share of the window's strongest pitch class that counts as present
EVAL_INTERVAL = 0.1  # how often the tracker decides (frames are ~86/s; deciding on each is wasteful)
MIN_SEGMENT_SECONDS = 4.0  # offline only


# ── scoring ──────────────────────────────────────────────────────────────

def key_index(tonic: int, mode: str) -> int:
    return tonic + (0 if mode == "major" else 12)


def key_name(idx: int) -> str:
    tonic, mode = idx % 12, "major" if idx < 12 else "minor"
    flat = tonic in (FLAT_MAJOR if mode == "major" else FLAT_MINOR)
    return f"{(FLAT_NAMES if flat else SHARP_NAMES)[tonic]} {'Major' if mode == 'major' else 'Minor'}"


def score_keys(chroma: np.ndarray, bass: Optional[np.ndarray] = None) -> np.ndarray:
    """(12,) chroma (and optional (12,) bass chroma) -> (24,) scores; index = tonic (+12 for minor)."""
    c = np.asarray(chroma, dtype=float)
    scores = np.full(24, -1.0)
    if c.sum() <= 1e-9 or np.allclose(c, c[0]):
        return scores
    b = None
    if bass is not None and float(np.sum(bass)) > 1e-9:
        b = np.asarray(bass, dtype=float) / float(np.sum(bass))
    for mode, prof in PROFILES.items():
        for tonic in range(12):
            r = float(np.corrcoef(c, np.roll(prof, tonic))[0, 1])
            scores[key_index(tonic, mode)] = r + (BASS_BONUS * b[tonic] if b is not None else 0.0)
    return scores


def confidence(scores: np.ndarray) -> float:
    """0..1 from how strong the best key fits (absolute) and how far it leads the runner-up."""
    order = np.sort(scores)[::-1]
    if order[0] <= -1.0:
        return 0.0
    margin = float(np.clip((order[0] - order[1]) / 0.12, 0.0, 1.0))
    fit = float(np.clip((order[0] - 0.3) / 0.5, 0.0, 1.0))
    return round(0.6 * margin + 0.4 * fit, 3)


def out_of_key_fraction(chroma: np.ndarray, idx: int) -> float:
    """Share of chroma energy on pitch classes outside key `idx`'s scale."""
    c = np.asarray(chroma, dtype=float)
    total = c.sum()
    if total <= 1e-9:
        return 0.0
    tonic, mode = idx % 12, "major" if idx < 12 else "minor"
    inside = {(tonic + d) % 12 for d in SCALES[mode]}
    return float(sum(c[p] for p in range(12) if p not in inside) / total)


def mode_hint(chroma: np.ndarray, idx: int) -> Optional[str]:
    """A church-mode name when its characteristic degree clearly outweighs the major/minor one."""
    c = np.asarray(chroma, dtype=float)
    if c.sum() <= 1e-9:
        return None
    tonic = idx % 12
    name = key_name(idx).split()[0]

    def deg(d):
        return c[(tonic + d) % 12]
    if idx < 12:  # major
        if deg(10) > 1.5 * deg(11) and deg(10) > 0.3 * c.max():
            return f"{name} Mixolydian"
        if deg(6) > 1.5 * deg(5) and deg(6) > 0.3 * c.max():
            return f"{name} Lydian"
    else:
        if deg(9) > 1.5 * deg(8) and deg(9) > 0.3 * c.max():
            return f"{name} Dorian"
        if deg(1) > 1.5 * deg(2) and deg(1) > 0.3 * c.max():
            return f"{name} Phrygian"
    return None


# ── tracker ──────────────────────────────────────────────────────────────

@dataclass
class KeySegment:
    start: float
    end: float
    key: str
    confidence: float
    is_modulation: bool = False
    mode_hint: Optional[str] = None
    _idx: int = -1
    _conf_sum: float = 0.0
    _conf_n: int = 0
    _chroma: np.ndarray = field(default_factory=lambda: np.zeros(12))

    def to_dict(self) -> dict:
        out = {"start": round(self.start, 3), "end": round(self.end, 3), "key": self.key,
               "confidence": round(self.confidence, 2)}
        if self.is_modulation:
            out["is_modulation"] = True
        if self.mode_hint:
            out["mode_hint"] = self.mode_hint
        return out


class KeyTracker:
    """
    Feed chroma frames with `update`; read `current_key`, `segments`, and the events each
    update returns ({"type": "key_lock" | "key_revised" | "key_change", "time", "key", ...}).
    """

    def __init__(self, frame_rate: float):
        self.frame_rate = float(frame_rate)
        # The newest ANCHOR_WINDOW of frames in numpy rings (window means are array slices).
        self._cap = int(ANCHOR_WINDOW * frame_rate) + 1
        self._t = np.full(self._cap, -np.inf)
        self._c = np.zeros((self._cap, 12))
        self._b = np.zeros((self._cap, 12))
        self._v = np.zeros(self._cap, dtype=bool)
        self._n = 0  # frames ever added
        self._voiced_seconds = 0.0
        self._last_eval = -1e9
        self._hold_start: Optional[float] = None  # when the fast window first left the current key
        self._last_departure = 0.0
        self._lock_time: Optional[float] = None
        self.segments: list[KeySegment] = []
        self.time = 0.0

    @property
    def current(self) -> Optional[KeySegment]:
        return self.segments[-1] if self.segments else None

    @property
    def current_key(self) -> Optional[str]:
        return self.current.key if self.current else None

    def _window(self, seconds: float) -> tuple[np.ndarray, np.ndarray]:
        """Mean chroma and bass chroma of the voiced frames in the newest `seconds`."""
        sel = (self._t >= self.time - seconds) & self._v
        if not np.any(sel):
            return np.zeros(12), np.zeros(12)
        return self._c[sel].mean(axis=0), self._b[sel].mean(axis=0)

    def _start_time(self) -> float:
        return float(self._t[np.isfinite(self._t)].min()) if self._n else self.time

    def update(self, chroma: np.ndarray, times: np.ndarray, *, bass: Optional[np.ndarray] = None,
               voiced: Optional[np.ndarray] = None) -> list[dict]:
        """chroma/bass: (12, n); times: (n,) seconds on the stream clock; voiced: (n,) bool."""
        n = len(times)
        if n == 0:
            return []
        bass = np.zeros((12, n)) if bass is None else bass
        voiced = (chroma.sum(axis=0) > 0) if voiced is None else voiced
        events = []
        for i in range(n):
            t = float(times[i])
            j = self._n % self._cap
            self._t[j], self._c[j], self._b[j], self._v[j] = t, chroma[:, i], bass[:, i], bool(voiced[i])
            self._n += 1
            self.time = t
            if voiced[i]:
                self._voiced_seconds += 1.0 / self.frame_rate
            if self.current:
                self.current.end = t
            if t - self._last_eval >= EVAL_INTERVAL:
                self._last_eval = t
                events.extend(self._evaluate())
        return events

    def _evaluate(self) -> list[dict]:
        if not self.segments:
            return self._try_lock()
        events = []
        seg = self.current
        anchor_c, anchor_b = self._window(ANCHOR_WINDOW)
        a_scores = score_keys(anchor_c, anchor_b)
        a_conf = confidence(a_scores)
        if np.any(anchor_c > 0):
            seg._conf_sum += a_conf if int(np.argmax(a_scores)) == seg._idx else max(0.0, a_conf - 0.5)
            seg._conf_n += 1
            seg.confidence = seg._conf_sum / seg._conf_n
            seg._chroma = seg._chroma + anchor_c

        # Correcting a fresh guess: the segment is younger than an anchor window, has run long
        # enough to judge (REVISE_MIN_AGE), and the anchor clearly prefers another key.
        a_best = int(np.argmax(a_scores))
        born = self._lock_time if len(self.segments) == 1 else seg.start
        a_present = int(np.sum(anchor_c >= PITCH_CLASS_LEVEL * anchor_c.max())) if anchor_c.max() > 0 else 0
        if (REVISE_MIN_AGE <= self.time - born < ANCHOR_WINDOW and a_best != seg._idx
                and (len(self.segments) == 1 or a_best != self.segments[-2]._idx)
                and a_present >= MIN_PITCH_CLASSES and a_scores[a_best] - a_scores[seg._idx] > REVISE_MARGIN
                and a_conf >= REVISE_CONFIDENCE
                # The other key must explain notes the current one cannot (C and G chords fit both
                # C and G major: that is no reason to revise). Relative keys share every note and
                # are settled later by apply_chord_prior.
                and out_of_key_fraction(anchor_c, seg._idx) - out_of_key_fraction(anchor_c, a_best) > CONFIRM_OUT_OF_KEY):
            old = seg.key
            seg._idx, seg.key = a_best, key_name(a_best)
            seg._conf_sum, seg._conf_n, seg.confidence = a_conf, 1, a_conf
            events.append({"type": "key_revised", "time": round(self.time, 3), "key": seg.key,
                           "previous": old, "confidence": round(a_conf, 2)})
            return events

        # Step 1: the fast window notices the current key no longer fits (another key explains
        # clearly more of it). Step 2: the new key is chosen from everything heard since then.
        fast_c, fast_b = self._window(FAST_WINDOW)
        f_scores = score_keys(fast_c, fast_b)
        f_best = int(np.argmax(f_scores))
        departing = (f_best != seg._idx and np.any(fast_c > 0) and
                     out_of_key_fraction(fast_c, seg._idx) - out_of_key_fraction(fast_c, f_best) > MODULATION_OUT_OF_KEY)
        if self._hold_start is None:
            if departing:
                self._hold_start, self._last_departure = self.time, self.time
            return events
        if departing:
            self._last_departure = self.time
        elif self.time - self._last_departure > FAST_WINDOW:
            self._hold_start = None  # the old key came back: it was a borrowed chord or a fill
            return events

        # The 6 s anchor keeps context from just before the departure (C G D says G major; the
        # D-heavy stretch since the departure alone says D major). It decides when it already
        # disagrees with the current key; otherwise only the audio since the departure can.
        if a_best != seg._idx:
            since_c, since_b, p_scores = anchor_c, anchor_b, a_scores
        else:
            since_c, since_b = self._window(self.time - (self._hold_start - FAST_WINDOW / 2))
            p_scores = score_keys(since_c, since_b)
        p_best, p_conf = int(np.argmax(p_scores)), confidence(p_scores)
        present = int(np.sum(since_c >= PITCH_CLASS_LEVEL * since_c.max())) if since_c.max() > 0 else 0
        if p_best == seg._idx and self.time - self._hold_start >= MODULATION_HOLD:
            self._hold_start = None  # with more context the old key still wins
            return events
        if not (p_best != seg._idx and p_conf > MODULATION_CONFIDENCE and present >= MIN_PITCH_CLASSES
                and self.time - self._hold_start >= MODULATION_HOLD
                and out_of_key_fraction(since_c, seg._idx) - out_of_key_fraction(since_c, p_best) > CONFIRM_OUT_OF_KEY):
            return events

        # The new material started about where the fast window first leaned away from the old key.
        change = max(seg.start + 1e-3, self._hold_start - FAST_WINDOW / 2)
        seg.end = change
        self.segments.append(KeySegment(start=change, end=self.time, key=key_name(p_best), confidence=p_conf,
                                        is_modulation=True, _idx=p_best, _conf_sum=p_conf, _conf_n=1))
        events.append({"type": "key_change", "time": round(change, 3), "key": key_name(p_best),
                       "previous": seg.key, "confidence": round(p_conf, 2)})
        self._hold_start = None
        # The anchor keeps its frames: trimming it to the post-change audio leaves one chord
        # (a lone D right after C -> G), which then "revises" the key to D major.
        return events

    def _try_lock(self) -> list[dict]:
        if self._voiced_seconds < LOCK_MIN_VOICED:
            return []
        c, b = self._window(ANCHOR_WINDOW)
        scores = score_keys(c, b)
        conf = confidence(scores)
        if conf < LOCK_CONFIDENCE and self._voiced_seconds < LOCK_MAX_VOICED:
            return []
        if scores.max() <= -1:
            return []
        idx = int(np.argmax(scores))
        start = self._start_time()
        self._lock_time = self.time
        self.segments.append(KeySegment(start=start, end=self.time, key=key_name(idx), confidence=conf,
                                        _idx=idx, _conf_sum=conf, _conf_n=1))
        return [{"type": "key_lock", "time": round(self.time, 3), "key": key_name(idx),
                 "confidence": round(conf, 2)}]

    def finish(self) -> list[dict]:
        """Segments as dicts, with each segment's mode hint from its accumulated chroma."""
        out = []
        for s in self.segments:
            s.mode_hint = mode_hint(s._chroma, s._idx)
            out.append(s.to_dict())
        return out


# ── whole song ───────────────────────────────────────────────────────────

@dataclass
class KeyTrackResult:
    initial_key: Optional[str]
    key: Optional[str]  # the key that covers most of the song
    confidence: Optional[float]
    key_segments: list[dict]
    events: list[dict]
    lock_time: Optional[float]  # seconds of audio needed for the first key

    def to_dict(self) -> dict:
        return {"initial_key": self.initial_key, "key": self.key, "confidence": self.confidence,
                "key_segments": self.key_segments, "events": self.events, "lock_time": self.lock_time}


def _merge_short(segments: list[dict], min_seconds: float) -> list[dict]:
    """Short segments join their longer neighbour; equal neighbours merge."""
    segs = [dict(s) for s in segments]
    changed = True
    while changed and len(segs) > 1:
        changed = False
        for i, s in enumerate(segs):
            if s["end"] - s["start"] >= min_seconds:
                continue
            if i == 0:
                j = 1
            elif i == len(segs) - 1:
                j = i - 1
            else:
                j = i - 1 if (segs[i - 1]["end"] - segs[i - 1]["start"]) >= (segs[i + 1]["end"] - segs[i + 1]["start"]) else i + 1
            a, b = sorted((i, j))
            keep = segs[j]
            merged = {**keep, "start": segs[a]["start"], "end": segs[b]["end"]}
            segs[a:b + 1] = [merged]
            changed = True
            break
    out = []
    for s in segs:
        if out and out[-1]["key"] == s["key"]:
            out[-1]["end"] = s["end"]
            out[-1]["confidence"] = round(max(out[-1]["confidence"], s["confidence"]), 2)
        else:
            out.append(s)
    if out:
        out[0].pop("is_modulation", None)
        for s in out[1:]:
            s["is_modulation"] = True
    return out


def track_keys(features, *, min_segment_seconds: float = MIN_SEGMENT_SECONDS) -> KeyTrackResult:
    """Runs KeyTracker over a dsp_pipeline.DSPFeatures; segments cover the whole song."""
    tracker = KeyTracker(features.frame_rate)
    events = tracker.update(features.chroma, features.times, bass=features.chroma_bass, voiced=features.voiced)
    raw = tracker.finish()
    if not raw:
        return KeyTrackResult(None, None, None, [], events, None)
    duration = float(features.times[-1]) if features.times.size else 0.0
    raw[0]["start"], raw[-1]["end"] = 0.0, round(duration, 3)
    segments = _merge_short(raw, min_segment_seconds)
    longest = {}
    for s in segments:
        longest[s["key"]] = longest.get(s["key"], 0.0) + s["end"] - s["start"]
    main = max(longest, key=longest.get)
    conf = max(s["confidence"] for s in segments if s["key"] == main)
    lock = next((e["time"] for e in events if e["type"] == "key_lock"), None)
    return KeyTrackResult(initial_key=segments[0]["key"], key=main, confidence=round(conf, 2),
                          key_segments=segments, events=events, lock_time=lock)


# ── live stream ──────────────────────────────────────────────────────────

LIVE_CONTEXT_SECONDS = 1.2  # audio re-analysed per step; edges of a window are unreliable
LIVE_EDGE_SECONDS = 0.15  # newest frames held back until the next step (HPSS/CQT edge effects)


class LiveKeySession:
    """
    Key tracking on a LiveAudioBuffer (microphone or browser tab). Call `step()` every
    ~200 ms (one step costs ~50-80 ms of CPU): it re-runs the DSP front end on the newest LIVE_CONTEXT_SECONDS and
    feeds the tracker only frames it has not seen, so each frame is analysed with
    context on both sides. The tuning is estimated once (after a few seconds of sound)
    and then kept, so the chroma does not wobble between steps.
    """

    def __init__(self, buffer):
        from .dsp_pipeline import ANALYSIS_SR, HOP

        self.buffer = buffer
        self.tracker = KeyTracker(ANALYSIS_SR / HOP)
        self._fed_until = -1.0
        self._tuning: Optional[float] = None
        self._tuning_audio = 0.0

    def step(self) -> list[dict]:
        from .dsp_pipeline import ANALYSIS_SR, LIVE_HPSS_KERNEL, analyze_signal

        window, start = self.buffer.latest(LIVE_CONTEXT_SECONDS, sr=ANALYSIS_SR)
        if window.size < ANALYSIS_SR * 0.3:
            return []
        feats = analyze_signal(window, ANALYSIS_SR, tuning=self._tuning, source=self.buffer.source_type,
                               hpss_kernel=LIVE_HPSS_KERNEL)
        if self._tuning is None and feats.voiced.mean() > 0.5:
            self._tuning_audio += window.size / ANALYSIS_SR
            if self._tuning_audio >= 3.0:
                self._tuning = feats.tuning_semitones
        times = feats.times + start
        newest = start + window.size / ANALYSIS_SR - LIVE_EDGE_SECONDS
        sel = (times > self._fed_until) & (times <= newest)
        if not np.any(sel):
            return []
        self._fed_until = float(times[sel][-1])
        return self.tracker.update(feats.chroma[:, sel], times[sel], bass=feats.chroma_bass[:, sel],
                                   voiced=feats.voiced[sel])

    def state(self) -> dict:
        seg = self.tracker.current
        return {"time": round(self.buffer.time, 3), "current_key": seg.key if seg else None,
                "confidence": round(seg.confidence, 2) if seg else None,
                "tuning_hz": round(440.0 * 2 ** ((self._tuning or 0.0) / 12), 2)}


# ── chord prior: relative major vs minor ─────────────────────────────────

# Profiles alone cannot tell C major from A minor in natural minor (Aeolian), which never
# plays the leading tone G#: both keys use the same seven notes. The chord progression can:
# which chord the phrases start and end on, which chord and bass note dominate, and which
# chords lead into the tonic (G -> Am is bVII-i in A minor; G -> C is V-I in C major).
MAJOR_FAMILY = {"maj", "7", "maj7", "6", "add9", "9", "13", "sus2", "sus4", "7sus4", "5"}
MINOR_FAMILY = {"min", "min7", "min6"}
CADENCE_DEGREES = {"major": {7, 5, 11}, "minor": {7, 10, 5, 8}}  # degrees (from the tonic) that lead home
RELATIVE_MARGIN = 0.05
PHRASE_GAP_SECONDS = 0.5
BARS_PER_PHRASE = 4


def _pc(name: Optional[str]) -> Optional[int]:
    if not name:
        return None
    return SHARP_NAMES.index(name) if name in SHARP_NAMES else FLAT_NAMES.index(name) if name in FLAT_NAMES else None


def _chords_in(chords: list[dict], start: float, end: float) -> list[dict]:
    out = []
    for c in chords:
        if c.get("type") == "no_chord" or c.get("root") is None:
            continue
        a, b = max(c["start"], start), min(c["end"], end)
        if b > a:
            out.append({**c, "start": a, "end": b})
    return out


def _phrases(chords: list[dict], downbeats: Optional[list[float]]) -> list[list[dict]]:
    """Groups of chords: every BARS_PER_PHRASE bars when downbeats are known, else split at rests."""
    if not chords:
        return []
    if downbeats and len(downbeats) >= 2 * BARS_PER_PHRASE:
        marks = list(downbeats[::BARS_PER_PHRASE]) + [float("inf")]
        groups = [[c for c in chords if a <= c["start"] < b] for a, b in zip(marks, marks[1:])]
        groups = [g for g in groups if g]
        before = [c for c in chords if c["start"] < marks[0]]
        return ([before] if before else []) + groups
    groups, current = [], [chords[0]]
    for prev, c in zip(chords, chords[1:]):
        if c["start"] - prev["end"] >= PHRASE_GAP_SECONDS:
            groups.append(current)
            current = []
        current.append(c)
    groups.append(current)
    return groups


def chord_key_evidence(chords: list[dict], tonic: int, mode: str, downbeats: Optional[list[float]] = None) -> float:
    """0..1: how much the progression behaves like `tonic` `mode` (tonic chord, tonic bass, phrases, cadences)."""
    if not chords:
        return 0.0
    family = MAJOR_FAMILY if mode == "major" else MINOR_FAMILY

    def is_tonic(c):
        return _pc(c["root"]) == tonic and c.get("quality") in family

    total = sum(c["end"] - c["start"] for c in chords)
    tonic_share = sum(c["end"] - c["start"] for c in chords if is_tonic(c)) / total
    bass_share = sum(c["end"] - c["start"] for c in chords if _pc(c.get("bass") or c["root"]) == tonic) / total

    phrase_hits, phrase_weight = 0.0, 0.0
    for group in _phrases(chords, downbeats):
        phrase_hits += 1.0 * is_tonic(group[0]) + 1.5 * is_tonic(group[-1])
        phrase_weight += 2.5
    phrase = phrase_hits / phrase_weight if phrase_weight else 0.0

    changes = arrivals = 0
    for prev, c in zip(chords, chords[1:]):
        if prev["root"] == c["root"] and prev.get("quality") == c.get("quality"):
            continue
        changes += 1
        p = _pc(prev["root"])
        if is_tonic(c) and p is not None and (p - tonic) % 12 in CADENCE_DEGREES[mode]:
            arrivals += 1
    cadence = arrivals / changes if changes else 0.0
    return 0.4 * tonic_share + 0.25 * bass_share + 0.25 * phrase + 0.1 * cadence


def _relative(idx: int) -> int:
    tonic = idx % 12
    return key_index((tonic + 9) % 12, "minor") if idx < 12 else key_index((tonic + 3) % 12, "major")


def _idx_of(name: str) -> Optional[int]:
    tonic_name, mode = name.split()
    t = _pc(tonic_name)
    return None if t is None else key_index(t, mode.lower())


def apply_chord_prior(result: KeyTrackResult, chords: list[dict], *,
                      downbeats: Optional[list[float]] = None) -> KeyTrackResult:
    """
    Re-decides each key segment between its key and the relative key (C Major <-> A Minor)
    from the chords inside it. Only that pair: the profiles are trusted for everything else.
    A switched segment gets "key_source": "chords".
    """
    if not result.key_segments or not chords:
        return result
    segments = []
    for seg in result.key_segments:
        idx = _idx_of(seg["key"])
        inside = _chords_in(chords, seg["start"], seg["end"])
        new = dict(seg)
        if idx is not None and inside:
            rel = _relative(idx)
            mine = chord_key_evidence(inside, idx % 12, "major" if idx < 12 else "minor", downbeats)
            other = chord_key_evidence(inside, rel % 12, "major" if rel < 12 else "minor", downbeats)
            if other - mine > RELATIVE_MARGIN:
                new["key"] = key_name(rel)
                new["key_source"] = "chords"
                new.pop("mode_hint", None)
        segments.append(new)
    merged = []
    for s in segments:
        if merged and merged[-1]["key"] == s["key"]:
            merged[-1]["end"] = s["end"]
            merged[-1]["confidence"] = max(merged[-1]["confidence"], s["confidence"])
        else:
            merged.append(s)
    if merged:
        merged[0].pop("is_modulation", None)
    longest: dict[str, float] = {}
    for s in merged:
        longest[s["key"]] = longest.get(s["key"], 0.0) + s["end"] - s["start"]
    main = max(longest, key=longest.get)
    return KeyTrackResult(initial_key=merged[0]["key"], key=main,
                          confidence=max(s["confidence"] for s in merged if s["key"] == main),
                          key_segments=merged, events=result.events, lock_time=result.lock_time)
