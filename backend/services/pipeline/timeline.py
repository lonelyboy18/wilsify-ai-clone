"""
TimelineOrchestrator: one call from audio to the parallel timeline JSON.

    audio -> dsp_pipeline -> key_tracker -> chord_engine (+ optional BTC prior)
          -> strum_detector -> instrument_mapper -> timeline_slices

Slices: every chord start, strum and note onset is an event. Chord changes and note
starts within ATTACK_SNAP (60 ms) of a detected attack are first moved onto it (each
detector times an attack differently by 20-30 ms); then events less than SYNC_WINDOW
(20 ms) after the first event of a slice join that slice. So a chord change, its strum
and every string's fret (chord tones and the melody note together) share one timestamp,
which the frontend draws as one column.

Progressive analysis (files and links). The first FIRST_CHUNK_SECONDS (15 s) are
analysed on their own and sent at once; the rest follows in CHUNK_SECONDS pieces. Each
chunk is analysed with CONTEXT_SECONDS of audio on both sides (discarded afterwards),
so chords, notes and beats at a chunk edge see the same neighbourhood as in a one-pass
run. Carried across chunks: the key tracker (fed frame by frame, so modulations span
chunks), the tuning (fixed after the first chunk), and the beat grid's downbeat phase.
When every chunk is done, the chord prior settles relative major/minor over the whole
song and a "complete" event carries the final key segments.

What a chunk cannot see: the fretboard solver starts fresh in each chunk (a hand
position does not carry over), and a chord that changes exactly at a chunk edge is
decided by the context window rather than the whole song. The Demucs stems are not
used here (they take minutes on a CPU); dsp_pipeline's own HPSS and kick removal run
on the mix.

Wavo: with ANALYSIS_ENGINE=wavo (and its model file here) the whole song first goes through
`song_analyzer`, the same call Song analysis makes, and the chunks use its chords, key, tempo
and beats instead of the template engine's, so both pages name the same chords. Strums, notes
and the capo still come from this module. If it fails, the template engine takes over.

BTC: `btc_provider(mono_22k, sr) -> [{start, end, chord}]` (Harte labels) is blended
into the chord engine as a prior; default_btc_provider() returns one only when the
pinned BTC weights are already in the local Hugging Face cache, so no request ever
waits on a download. The first chunk skips BTC by default (BTC on a CPU takes longer
than the 1.5 s the first chunk is meant to take).
"""

import logging
import os
import tempfile
import time
from dataclasses import dataclass, field
from typing import Callable, Iterator, Literal, Optional

import numpy as np
from pydantic import BaseModel, Field

from services import license_guard

from .audio_ingest import resample, to_mono
from .beat_capo_tracker import RhythmGrid, quantize_chords, solve_capo, track_rhythm
from .chord_engine import decode, key_per_frame, uses_flats
from .dsp_pipeline import ANALYSIS_SR, analyze_signal
from .instrument_mapper import extract_notes, map_instruments, note_name
from .key_tracker import KeyTracker, apply_chord_prior
from .strum_detector import detect_strums

logger = logging.getLogger(__name__)

SYNC_WINDOW = 0.02
ATTACK_SNAP = 0.06  # chord changes and note starts this close to a detected attack move onto it
FIRST_CHUNK_SECONDS = 15.0
CHUNK_SECONDS = 30.0
CONTEXT_SECONDS = 3.0
INSTRUMENTS = ("guitar", "bass", "ukulele", "piano")
PULSE_TOLERANCE = 0.25  # a later chunk's beat period within this share of the song's pulse matches it

SourceType = Literal["microphone", "youtube_url", "browser_tab", "local_file"]


# ── schema ───────────────────────────────────────────────────────────────

class ChordInfo(BaseModel):
    symbol: str
    root: Optional[str] = None
    quality: Optional[str] = None
    bass: Optional[str] = None
    is_passing: bool = False
    passing_function: Optional[str] = None  # bass_walk | chromatic_approach | secondary_dominant | suspension
    capo_chord_symbol: Optional[str] = None  # the shape to finger with the recommended capo on
    confidence: float = 0.0
    changed: bool = False  # this slice is where the chord starts


class StrumInfo(BaseModel):
    is_hit: bool = True
    strength: float
    articulation: str
    direction: Optional[str] = None
    direction_source: Optional[str] = None


class InstrumentNote(BaseModel):
    note: str
    midi: int
    role: str
    duration: float
    string: Optional[int] = None
    string_name: Optional[str] = None
    fret: Optional[int] = None
    hand: Optional[str] = None


class LyricWord(BaseModel):
    word: str
    start: float
    end: float
    probability: Optional[float] = None


class TimelineSlice(BaseModel):
    time: float
    duration: float
    beat_position: Optional[str] = None
    active_key: Optional[str] = None
    chord: Optional[ChordInfo] = None
    strum: Optional[StrumInfo] = None
    instruments: dict[str, list[InstrumentNote]] = Field(default_factory=dict)
    lyrics: list[LyricWord] = Field(default_factory=list)


class KeySegmentOut(BaseModel):
    start: float
    end: float
    key: str
    confidence: float
    is_modulation: bool = False
    mode_hint: Optional[str] = None
    key_source: Optional[str] = None


class CapoOut(BaseModel):
    concert_key: Optional[str] = None
    recommended_capo: int = 0
    shapes_key: Optional[str] = None
    capo_chords: dict[str, str] = Field(default_factory=dict)
    open_share: float = 0.0
    alternatives: list[dict] = Field(default_factory=list)


class TimelineMetadata(BaseModel):
    tuning_hz: float
    initial_key: Optional[str] = None
    current_key: Optional[str] = None
    bpm: Optional[float] = None
    time_signature: Optional[str] = None
    beats_per_bar: Optional[int] = None
    bar1_time: Optional[float] = None
    pickup_beats: int = 0
    capo: Optional[CapoOut] = None
    diagnostics: Optional[dict] = None  # audio_intelligence.AudioDiagnostics.to_dict()
    duration: float
    engines: dict[str, str] = Field(default_factory=dict)


class TimelineChunk(BaseModel):
    type: Literal["chunk"] = "chunk"
    index: int
    start: float
    end: float
    is_last: bool
    elapsed_seconds: float
    metadata: TimelineMetadata
    key_segments: list[KeySegmentOut]
    timeline_slices: list[TimelineSlice]


class TimelineResult(BaseModel):
    source_type: SourceType
    metadata: TimelineMetadata
    key_segments: list[KeySegmentOut]
    beats: list[float] = Field(default_factory=list)
    downbeats: list[float] = Field(default_factory=list)
    timeline_slices: list[TimelineSlice]
    warnings: list[str] = Field(default_factory=list)


# ── pieces ───────────────────────────────────────────────────────────────

def match_pulse(beats: list[float], unit: Optional[float]) -> list[float]:
    """
    A later chunk's beats on the song's pulse: the beat tracker may lock to half or double the
    tempo on a new section (6/8 especially); halve or double the list so bars keep counting.
    """
    if not unit or len(beats) < 3:
        return beats
    period = float(np.median(np.diff(beats)))
    ratio = period / unit
    if abs(ratio - 2.0) <= 2.0 * PULSE_TOLERANCE:
        mids = [round((a + b) / 2, 3) for a, b in zip(beats, beats[1:])]
        return sorted(beats + mids)
    if abs(ratio - 0.5) <= 0.5 * PULSE_TOLERANCE:
        return beats[::2]
    return beats


def snap_to_attacks(times: list[float], attacks: list[float], tolerance: float = ATTACK_SNAP) -> list[float]:
    """
    Each time moves onto the nearest attack within `tolerance`. The strum detector times an
    attack to a few ms; chord boundaries (frame-based) and note starts (salience rise) land
    20-30 ms around it, which would split one musical moment into two columns.
    """
    if not attacks:
        return list(times)
    a = np.asarray(sorted(attacks))
    out = []
    for t in times:
        i = int(np.argmin(np.abs(a - t)))
        out.append(round(float(a[i]), 3) if abs(a[i] - t) <= tolerance else t)
    return out


def attach_lyrics(slices: list[TimelineSlice], words: list[dict],
                  key_segments: Optional[list[dict]] = None) -> list[TimelineSlice]:
    """
    Words onto the timeline: a word starting within SYNC_WINDOW of a slice joins it; any other
    word gets a slice of its own at its start, carrying the chord that is sounding (not
    `changed`). Durations are recomputed so slices still tile the song.
    """
    if not words:
        return slices
    out = sorted(slices, key=lambda s: s.time)
    times = [s.time for s in out]
    for w in sorted(words, key=lambda w: w["start"]):
        t = float(w["start"])
        word = LyricWord(**{k: w[k] for k in ("word", "start", "end")}, probability=w.get("probability"))
        i = int(np.searchsorted(times, t))
        near = [j for j in (i - 1, i) if 0 <= j < len(out) and abs(out[j].time - t) <= SYNC_WINDOW]
        if near:
            out[min(near, key=lambda j: abs(out[j].time - t))].lyrics.append(word)
            continue
        before = out[i - 1] if i > 0 else None
        chord = before.chord.model_copy(update={"changed": False}) if before and before.chord else None
        new = TimelineSlice(time=round(t, 3), duration=0.0, beat_position=None,
                            active_key=_key_at(key_segments, t) if key_segments else (before.active_key if before else None),
                            chord=chord, lyrics=[word])
        out.insert(i, new)
        times.insert(i, new.time)
    for a, b in zip(out, out[1:]):
        a.duration = round(max(0.0, b.time - a.time), 3)
    if out and out[-1].duration == 0.0 and out[-1].lyrics:
        out[-1].duration = round(max(0.0, out[-1].lyrics[-1].end - out[-1].time), 3)
    return out


def same_key(a: str, b: str) -> bool:
    """'Gb Major' and 'F# Major' are one key."""
    from services.analysis_engine import _NAME_TO_PC

    (ra, ma), (rb, mb) = a.split(), b.split()
    return _NAME_TO_PC.get(ra) == _NAME_TO_PC.get(rb) and ma.lower() == mb.lower()


def _key_at(segments: list[dict], t: float) -> Optional[str]:
    for s in segments:
        if s["start"] - 1e-6 <= t < s["end"] + 1e-6:
            return s["key"]
    return segments[-1]["key"] if segments else None


def build_slices(*, start: float, end: float, chords: list[dict], strums: list[dict],
                 placed: dict[str, list[dict]], key_segments: list[dict],
                 position: Callable[[float], Optional[str]] = lambda t: None,
                 capo_chords: Optional[dict[str, str]] = None) -> list[TimelineSlice]:
    """Merges events in [start, end) into slices; events within SYNC_WINDOW share a slice."""
    events: list[tuple[float, str, object]] = []
    for c in chords:
        if start <= c["start"] < end:
            events.append((c["start"], "chord", c))
    for s in strums:
        if start <= s["time"] < end:
            events.append((s["time"], "strum", s))
    for inst, notes in placed.items():
        for n in notes:
            if start <= n["start"] < end:
                events.append((n["start"], inst, n))
    if not events:
        return []
    events.sort(key=lambda e: (e[0], e[1] != "chord"))

    groups: list[list[tuple[float, str, object]]] = []
    for ev in events:
        if groups and ev[0] - groups[-1][0][0] <= SYNC_WINDOW:
            groups[-1].append(ev)
        else:
            groups.append([ev])

    def chord_at(t: float) -> Optional[dict]:
        for c in chords:
            if c["start"] - SYNC_WINDOW <= t < c["end"]:
                return c
        return None

    slices = []
    for i, group in enumerate(groups):
        t = round(group[0][0], 3)
        nxt = groups[i + 1][0][0] if i + 1 < len(groups) else end
        chord = chord_at(t + 1e-4)
        changed = any(kind == "chord" for _, kind, _ in group)
        chord_info = None
        if chord is not None:
            chord_info = ChordInfo(symbol=chord["symbol"], root=chord.get("root"), quality=chord.get("quality"),
                                   bass=chord.get("bass"), is_passing=bool(chord.get("is_passing")),
                                   passing_function=chord.get("passing_function"),
                                   capo_chord_symbol=(capo_chords or {}).get(chord["symbol"]),
                                   confidence=float(chord.get("confidence") or 0.0), changed=changed)
        strum = next((ev for _, kind, ev in group if kind == "strum"), None)
        instruments: dict[str, list[InstrumentNote]] = {}
        for _, kind, ev in group:
            if kind in ("chord", "strum"):
                continue
            instruments.setdefault(kind, []).append(InstrumentNote(
                note=ev.get("note") or note_name(ev["midi"]), midi=ev["midi"], role=ev.get("role") or "chord_tone",
                duration=round(max(0.0, ev["end"] - ev["start"]), 3), string=ev.get("string"),
                string_name=ev.get("string_name"), fret=ev.get("fret"), hand=ev.get("hand")))
        slices.append(TimelineSlice(
            time=t, duration=round(max(0.0, nxt - group[0][0]), 3),
            beat_position=position(t),
            active_key=_key_at(key_segments, t),
            chord=chord_info,
            strum=StrumInfo(**{k: strum[k] for k in ("strength", "articulation", "direction", "direction_source")})
            if strum else None,
            instruments=instruments,
        ))
    return slices


# ── BTC ──────────────────────────────────────────────────────────────────

BtcProvider = Callable[[np.ndarray, int], list[dict]]


def default_btc_provider() -> Optional[BtcProvider]:
    """BTC as a prior, only when its pinned weights are already cached locally (never downloads here)."""
    if license_guard.is_blocked("btc-chord") or os.environ.get("TIMELINE_USE_BTC", "1").strip().lower() in ("0", "false", "no"):
        return None
    try:
        from huggingface_hub import try_to_load_from_cache

        from .chords import btc_adapter

        cached = try_to_load_from_cache(btc_adapter.REPO, "config.json", revision=btc_adapter.REVISION)
    except Exception:
        return None
    if not isinstance(cached, str):
        return None

    def provider(mono: np.ndarray, sr: int) -> list[dict]:
        import soundfile as sf

        model = btc_adapter._load_model("cpu")
        fd, path = tempfile.mkstemp(suffix=".wav")
        os.close(fd)
        try:
            sf.write(path, mono, sr)
            return list(model.predict(path))
        finally:
            os.remove(path)
    return provider


# ── Wavo ─────────────────────────────────────────────────────────────────

SongAnalyzer = Callable[[np.ndarray, int], dict]
WAVO_QUALITY = {"": "maj", "m": "min", "m7": "min7"}  # the other suffixes are already quality names


def wavo_engine():
    """services.wavo.engine when it is the selected engine and its model is on this machine, else None."""
    if os.environ.get("ANALYSIS_ENGINE", "v2").strip().lower() != "wavo":
        return None
    from services.wavo import engine

    return engine if engine.available() else None


def default_song_analyzer() -> Optional[SongAnalyzer]:
    engine = wavo_engine()
    return engine.analyze_from_array if engine else None


def song_chords(result: dict, duration: float) -> list[dict]:
    """Song analysis' chordTimeline as timeline spans, with "N" where no chord sounds."""
    out: list[dict] = []

    def silence(a: float, b: float) -> None:
        if b - a >= 0.05:
            out.append({"start": round(a, 3), "end": round(b, 3), "chord": "N", "simple": "N", "symbol": "N",
                        "type": "no_chord", "root": None, "quality": None, "bass": None, "is_passing": False,
                        "passing_function": None, "confidence": 0.0})

    t = 0.0
    for c in result["chordTimeline"]:
        silence(t, c["start"])
        symbol = c["chord"]
        name, _, bass = symbol.partition("/")
        root = name[:2] if name[1:2] in ("#", "b") else name[:1]
        suffix = name[len(root):]
        passing = bool(c.get("passing"))
        out.append({"start": c["start"], "end": c["end"], "chord": symbol, "simple": symbol, "symbol": symbol,
                    "type": "passing" if passing else "chord", "root": root,
                    "quality": WAVO_QUALITY.get(suffix, suffix), "bass": bass or root, "is_passing": passing,
                    "passing_function": None, "confidence": c["confidence"]})
        t = c["end"]
    silence(t, duration)
    return out


def song_grid(result: dict) -> tuple[list[float], int]:
    """(beats, beats per bar). Wavo counts 6/8 in dotted quarters; the timeline counts its eighths."""
    beats = [float(b) for b in result["beats"]]
    if result["timeSignature"] != "6/8" or len(beats) < 2:
        return beats, result["beatsPerBar"]
    n = len(beats)
    eighths = np.interp(np.arange(3 * (n - 1) + 1) / 3, np.arange(n), beats)
    return [round(float(t), 3) for t in eighths], 6


# ── orchestration ────────────────────────────────────────────────────────

@dataclass
class _State:
    tracker: Optional[KeyTracker] = None
    tuning: Optional[float] = None
    chords: list[dict] = field(default_factory=list)
    beats: list[float] = field(default_factory=list)
    bpm_values: list[float] = field(default_factory=list)
    meter: Optional[str] = None  # fixed by the first chunk with a beat
    beats_per_bar: int = 4
    bar1_time: Optional[float] = None
    pickup_beats: int = 0
    pulse: Optional[float] = None  # seconds per beat of `beats`
    downbeats: list[float] = field(default_factory=list)
    capo: Optional[dict] = None
    lowest_guitar_midi: Optional[int] = None
    diagnostics: Optional[dict] = None
    strictness: float = 1.0
    engines: dict[str, str] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    song: Optional[dict] = None  # Wavo's result for the whole song
    song_chords: list[dict] = field(default_factory=list)
    song_beats: list[float] = field(default_factory=list)


class TimelineOrchestrator:
    def __init__(self, *, instruments: tuple[str, ...] = INSTRUMENTS, btc_provider: Optional[BtcProvider] = None,
                 btc_first_chunk: bool = False, first_chunk_seconds: float = FIRST_CHUNK_SECONDS,
                 chunk_seconds: float = CHUNK_SECONDS, context_seconds: float = CONTEXT_SECONDS,
                 diagnose: bool = True, song_analyzer: Optional[SongAnalyzer] = None):
        self.instruments = instruments
        self.btc_provider = btc_provider
        self.btc_first_chunk = btc_first_chunk
        self.first_chunk_seconds = first_chunk_seconds
        self.chunk_seconds = chunk_seconds
        self.context_seconds = context_seconds
        self.diagnose = diagnose
        self.song_analyzer = song_analyzer

    def chunk_bounds(self, duration: float) -> list[tuple[float, float]]:
        bounds, t = [], 0.0
        size = self.first_chunk_seconds
        while t < duration - 1e-6:
            end = min(duration, t + size)
            if duration - end < 2.0:  # no sliver of a last chunk
                end = duration
            bounds.append((t, end))
            t, size = end, self.chunk_seconds
        return bounds

    def stream(self, audio: np.ndarray, sr: int) -> Iterator[TimelineChunk]:
        """Yields one TimelineChunk per chunk, in order; the first covers the first 15 s."""
        mono = resample(to_mono(audio), sr, ANALYSIS_SR)
        duration = mono.size / ANALYSIS_SR
        st = _State()
        self._state = st  # finish() may run before this generator is exhausted (a one-chunk song)
        if self.diagnose:
            from .audio_intelligence import diagnose

            try:
                diag = diagnose(mono, ANALYSIS_SR, stereo=np.asarray(audio, dtype=np.float32)
                                if np.asarray(audio).ndim == 2 else None)
                st.diagnostics, st.strictness = diag.to_dict(), diag.strictness
                st.warnings.extend(diag.warnings)
            except Exception:
                logger.exception("Audio diagnostics failed; default thresholds")
        if self.song_analyzer:
            try:
                self._use_song(st, self.song_analyzer(mono, ANALYSIS_SR), duration)
            except Exception as e:  # silence, a very short clip, a broken model file
                logger.warning("Wavo could not analyse this song (%s); the timeline uses the template engine.", e)
        bounds = self.chunk_bounds(duration)
        for index, (start, end) in enumerate(bounds):
            t0 = time.perf_counter()
            yield self._chunk(mono, duration, index, start, end, index == len(bounds) - 1, st, t0)

    @staticmethod
    def _use_song(st: _State, result: dict, duration: float) -> None:
        chords = song_chords(result, duration)
        beats, per_bar = song_grid(result)
        st.song, st.song_chords, st.song_beats = result, chords, beats
        if len(beats) > 2:
            st.meter, st.beats_per_bar = result["timeSignature"], per_bar
            st.bar1_time = result["downbeats"][0] if result["downbeats"] else beats[0]
            st.pickup_beats = int(np.argmin(np.abs(np.asarray(beats) - st.bar1_time)))
            st.pulse = float(np.median(np.diff(beats)))
            st.bpm_values = [result["bpm"]]

    def _chunk(self, mono, duration, index, start, end, is_last, st: _State, t0) -> TimelineChunk:
        a = max(0.0, start - self.context_seconds)
        b = min(duration, end + self.context_seconds)
        window = mono[int(a * ANALYSIS_SR):int(b * ANALYSIS_SR)]
        feats = analyze_signal(window, ANALYSIS_SR, tuning=st.tuning)
        if st.tuning is None:
            st.tuning = feats.tuning_semitones
            st.warnings.extend(feats.warnings)
        times = feats.times + a
        core = (times >= start) & (times < end)

        # Key: the tracker is fed only this chunk's own frames, in order, across chunks.
        if st.tracker is None:
            st.tracker = KeyTracker(feats.frame_rate)
        st.tracker.update(feats.chroma[:, core], times[core], bass=feats.chroma_bass[:, core],
                          voiced=feats.voiced[core])
        key_segments = self._song_key(st, self._key_segments(st.tracker, duration), end)

        # Beats (context included, so beats at the edges are found), kept for this chunk only.
        # Meter and bar 1 are fixed once (the first chunk with a beat, re-run with its chord
        # changes) and counted on from there.
        if st.song:
            grid, beats = None, [t for t in st.song_beats if a <= t < b]
        else:
            grid = track_rhythm(feats, offset=a)
            beats = match_pulse(grid.beats, st.pulse) if st.meter else grid.beats

        prior = None
        if self.btc_provider and not st.song and (index > 0 or self.btc_first_chunk):
            try:
                prior = list(self.btc_provider(window, ANALYSIS_SR))  # times relative to the window
                st.engines["chord_prior"] = "btc"
            except Exception:
                logger.exception("BTC prior failed; chords from the template engine alone")
                st.warnings.append("The BTC chord model failed on part of the song; that part uses the template engine.")

        local_beats = [t - a for t in beats]
        if st.song:
            chords = self._clip_shift(st.song_chords, 0.0, start, end)
        else:
            key_frames = key_per_frame(times, key_segments)
            chords_local = decode(feats, key_at_frame=key_frames, beats=local_beats, prior_spans=prior,
                                  flats=uses_flats(st.tracker.current_key), strictness=st.strictness).to_dicts()
            chords = self._clip_shift(chords_local, a, start, end)
        self._stitch(st.chords, chords)

        if grid and st.meter is None and grid.meter:
            starts = [c["start"] for c in st.chords if c["type"] != "no_chord"]
            grid = track_rhythm(feats, chord_starts=starts, offset=a)
            beats = grid.beats
            if grid.meter:
                st.meter, st.beats_per_bar, st.pickup_beats = grid.meter, grid.beats_per_bar, grid.pickup_beats
                st.bar1_time, st.pulse = grid.bar1_time, grid.beat_unit_seconds
                st.warnings.extend(w for w in grid.warnings if w not in st.warnings)
        if not st.song and len(beats) > 2:
            st.bpm_values.append(round(60.0 / float(np.median(np.diff(beats))), 1))
        st.beats.extend(t for t in beats if start <= t < end and (not st.beats or t > st.beats[-1] + 0.1))
        so_far = self._grid(st)
        st.downbeats = so_far.downbeats

        strum_res = detect_strums(window, ANALYSIS_SR, beats=local_beats or None)
        strums = [{**e, "time": round(e["time"] + a, 3)} for e in strum_res.to_dicts()
                  if start <= e["time"] + a < end]

        notes = [{**n, "start": round(n["start"] + a, 3), "end": round(n["end"] + a, 3)}
                 for n in extract_notes(feats, strum_times=[e.time for e in strum_res.events])]
        # One moment, one column: chord changes and note starts move onto the strum they belong to.
        attacks = [e["time"] for e in strums]
        for n, t in zip(notes, snap_to_attacks([n["start"] for n in notes], attacks)):
            n["start"] = t
        notes = [n for n in notes if start <= n["start"] < end and n["end"] > n["start"]]
        fresh = [c for c in st.chords if c["start"] >= start - 1e-6]
        for c, t in zip(fresh, snap_to_attacks([c["start"] for c in fresh], attacks)):
            prev = st.chords.index(c) - 1
            if prev >= 0 and st.chords[prev]["start"] < t < c["end"]:
                st.chords[prev]["end"] = t
                c["start"] = t
            elif prev < 0 and t < c["end"]:
                c["start"] = t
        # Chord starts onto the grid: main chords to the beat, passing chords to the 16th (35 ms).
        # Wavo's own change times are kept, so the timeline and Song analysis change chord together.
        if fresh and not st.song and len(so_far.beats) >= 2:
            k = max(0, st.chords.index(fresh[0]) - 1)
            st.chords[k:] = quantize_chords(st.chords[k:], so_far)
        mapped = map_instruments(notes, chords=st.chords, instruments=self.instruments)
        guitar = [n["midi"] for n in mapped.get("guitar", [])]
        if guitar:
            low = min(guitar)
            st.lowest_guitar_midi = low if st.lowest_guitar_midi is None else min(st.lowest_guitar_midi, low)
        st.capo = solve_capo(st.chords, st.song["key"] if st.song else st.tracker.current_key,
                             lowest_guitar_midi=st.lowest_guitar_midi).to_dict()
        st.warnings.extend(w for w in mapped.pop("warnings", []) if w not in st.warnings)

        slices = build_slices(start=start, end=end, chords=st.chords, strums=strums, placed=mapped,
                              key_segments=key_segments, position=so_far.position,
                              capo_chords=st.capo["capo_chords"] if st.capo else None)
        if index == 0 or "chords" not in st.engines:
            st.engines.update({"dsp": "hpss+cqt+vqt", "chords": "templates+viterbi", "key": "profiles+tracker",
                               "beats": "beat_capo_tracker (meter + bar 1)", "strums": "flux+hfc",
                               "notes": "cqt-salience"})
            if st.song:
                st.engines.update({"chords": "wavo", "key": "wavo", "beats": "wavo"})
        return TimelineChunk(index=index, start=round(start, 3), end=round(end, 3), is_last=is_last,
                             elapsed_seconds=round(time.perf_counter() - t0, 3),
                             metadata=self._metadata(st, duration, key_segments),
                             key_segments=[KeySegmentOut(**s) for s in key_segments], timeline_slices=slices)

    @staticmethod
    def _grid(st: _State) -> RhythmGrid:
        """The song-so-far grid: every beat, bars counted from bar 1 (beats before it: bar 0)."""
        per_bar = st.beats_per_bar
        bar1 = st.bar1_time
        if bar1 is None and st.beats:
            bar1 = st.beats[0]
        downbeats: list[float] = []
        if bar1 is not None and st.beats:
            b = np.asarray(st.beats)
            i = int(np.argmin(np.abs(b - bar1)))
            downbeats = st.beats[i::per_bar]
            bar1 = st.beats[i]
        bpm = round(float(np.median(st.bpm_values)), 1) if st.bpm_values else None
        return RhythmGrid(bpm=bpm, meter=st.meter, beats_per_bar=per_bar, beats=list(st.beats),
                          downbeats=downbeats, bar1_time=bar1, pickup_beats=st.pickup_beats,
                          beat_unit_seconds=st.pulse)

    @staticmethod
    def _clip_shift(spans: list[dict], offset: float, start: float, end: float) -> list[dict]:
        out = []
        for s in spans:
            a, b = s["start"] + offset, s["end"] + offset
            a, b = max(a, start), min(b, end)
            if b - a > 1e-3:
                out.append({**s, "start": round(a, 3), "end": round(b, 3)})
        return out

    @staticmethod
    def _stitch(acc: list[dict], new: list[dict]) -> None:
        """Appends `new` spans; a span continuing the previous chunk's last chord extends it."""
        for s in new:
            if acc and acc[-1]["symbol"] == s["symbol"] and abs(acc[-1]["end"] - s["start"]) < 0.02:
                acc[-1]["end"] = s["end"]
            else:
                acc.append(s)

    @staticmethod
    def _key_segments(tracker: KeyTracker, duration: float) -> list[dict]:
        segs = [s.to_dict() for s in tracker.segments]
        if segs:
            segs[0]["start"] = 0.0
            segs[-1]["end"] = round(max(segs[-1]["end"], tracker.time), 3)
        return segs

    @staticmethod
    def _song_key(st: _State, tracked: list[dict], end: float) -> list[dict]:
        """
        Wavo names one key per song. The tracker's segments (which can follow a key change) are kept
        only when their main key is that same key; otherwise the whole timeline shows Wavo's.
        """
        if not st.song:
            return tracked
        key = st.song["key"]
        held: dict[str, float] = {}
        for s in tracked:
            held[s["key"]] = held.get(s["key"], 0.0) + s["end"] - s["start"]
        if held and same_key(max(held, key=held.get), key):
            return [{**s, "key": key} if same_key(s["key"], key) else s for s in tracked]
        return [{"start": 0.0, "end": round(end, 3), "key": key, "confidence": st.song["keyConfidence"],
                 "is_modulation": False, "key_source": "wavo"}]

    @staticmethod
    def _metadata(st: _State, duration: float, key_segments: list[dict]) -> TimelineMetadata:
        return TimelineMetadata(
            tuning_hz=round(440.0 * 2 ** ((st.tuning or 0.0) / 12), 2),
            initial_key=key_segments[0]["key"] if key_segments else None,
            current_key=key_segments[-1]["key"] if key_segments else None,
            bpm=round(float(np.median(st.bpm_values)), 1) if st.bpm_values else None,
            time_signature=st.meter, beats_per_bar=st.beats_per_bar if st.meter else None,
            bar1_time=st.bar1_time, pickup_beats=st.pickup_beats,
            capo=CapoOut(**st.capo) if st.capo else None, diagnostics=st.diagnostics,
            duration=round(duration, 3), engines=dict(st.engines))

    def finish(self) -> dict:
        """After stream(): the chord prior over the whole song -> final key segments and summary."""
        st: _State = self._state
        if st.song:
            segs = self._song_key(st, self._key_segments(st.tracker, 0.0) if st.tracker else [], st.tracker.time)
            return self._summary(st, st.song["key"], segs)
        from .key_tracker import KeyTrackResult

        segs = self._key_segments(st.tracker, 0.0) if st.tracker else []
        result = KeyTrackResult(segs[0]["key"] if segs else None, segs[0]["key"] if segs else None,
                                segs[0]["confidence"] if segs else None, segs, [], None)
        if segs:
            longest: dict[str, float] = {}
            for s in segs:
                longest[s["key"]] = longest.get(s["key"], 0.0) + s["end"] - s["start"]
            result.key = max(longest, key=longest.get)
        refined = apply_chord_prior(result, st.chords, downbeats=st.downbeats) if segs else result
        return self._summary(st, refined.key, refined.key_segments)

    @staticmethod
    def _summary(st: _State, key: Optional[str], key_segments: list[dict]) -> dict:
        # The capo for the whole song, in the final key.
        st.capo = solve_capo(st.chords, key, lowest_guitar_midi=st.lowest_guitar_midi).to_dict()
        return {"type": "complete", "key": key, "key_segments": key_segments,
                "bpm": round(float(np.median(st.bpm_values)), 1) if st.bpm_values else None,
                "meter": st.meter, "beats_per_bar": st.beats_per_bar, "bar1_time": st.bar1_time,
                "pickup_beats": st.pickup_beats, "capo": st.capo, "diagnostics": st.diagnostics,
                "beats": st.beats, "downbeats": st.downbeats, "chords": st.chords,
                "engines": st.engines, "warnings": st.warnings}

    def analyze(self, audio: np.ndarray, sr: int, *, source_type: str = "local_file",
                lyrics: Optional[list[dict]] = None) -> TimelineResult:
        """
        Whole song at once: the chunks joined, with the final (chord-prior) key segments.
        `lyrics`: words ([{word, start, end}], audio_intelligence.transcribe_vocals) to place.
        """
        slices: list[TimelineSlice] = []
        last = None
        for chunk in self.stream(audio, sr):
            slices.extend(chunk.timeline_slices)
            last = chunk
        final = self.finish()
        meta = last.metadata if last else TimelineMetadata(tuning_hz=440.0, duration=0.0)
        segs = [KeySegmentOut(**s) for s in final["key_segments"]]
        if segs:
            meta.initial_key, meta.current_key = segs[0].key, segs[-1].key
            for sl in slices:
                sl.active_key = _key_at(final["key_segments"], sl.time)
        if final["capo"]:
            meta.capo = CapoOut(**final["capo"])
            for sl in slices:
                if sl.chord:
                    sl.chord.capo_chord_symbol = final["capo"]["capo_chords"].get(sl.chord.symbol)
        if lyrics:
            slices = attach_lyrics(slices, lyrics, final["key_segments"])
        return TimelineResult(source_type=source_type, metadata=meta, key_segments=segs, beats=final["beats"],
                              downbeats=final["downbeats"], timeline_slices=slices, warnings=final["warnings"])


