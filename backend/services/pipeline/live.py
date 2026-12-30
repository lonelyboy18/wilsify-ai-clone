"""
Live timeline for a microphone or a captured browser tab.

The browser streams PCM blocks; LiveTimelineSession.push() takes each block and returns
the frames to send back. Two rates, both counted in *stream time* (seconds of audio
received), so the output is the same however fast the audio arrives:

  * every UPDATE_SECONDS (40 ms, 25 frames/s) a frame with the current key, chord,
    BPM, input level, and any strums and notes found since the last frame;
  * every HEAVY_SECONDS (200 ms) the analysis itself, on the newest audio with
    LIVE_CONTEXT_SECONDS of context: DSP front end (live HPSS kernel, tuning fixed
    once known), key tracker (fed only frames it has not seen), chord (template
    scores averaged over the last CHORD_SECONDS, with hysteresis so it does not
    flicker), strums (spectral tilt for direction until a tempo is known, then the
    beat grid), notes placed on the chosen instrument.
    One analysis costs ~60-90 ms of CPU, so it keeps up with real time.

With ANALYSIS_ENGINE=wavo (and its model file here) the chord comes from Wavo instead, run every
WAVO_EVERY_SECONDS on the last WAVO_WINDOW_SECONDS; the template scores only cover the start.

Latency: a strum or note is reported once LIVE_EDGE_SECONDS of audio after it has
arrived (an attack's character needs ~50 ms after it, and the newest frames of a window
are unreliable), plus up to one HEAVY_SECONDS step: ~0.2-0.4 s after it was played.
Frames carry the stream time of every item, so the timeline places them where they
happened, not where they were reported.
"""

import logging
import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .audio_ingest import LiveAudioBuffer, decode_pcm_block
from .chord_engine import ChordSegment, NO_CHORD, emission_scores, state_parts, uses_flats
from .dsp_pipeline import ANALYSIS_SR, HOP, LIVE_HPSS_KERNEL, analyze_signal
from .instrument_mapper import extract_notes, map_instruments
from .key_tracker import KeyTracker
from .strum_detector import detect_strums
from .timeline import WAVO_QUALITY, wavo_engine

logger = logging.getLogger(__name__)

UPDATE_SECONDS = 0.04
HEAVY_SECONDS = 0.2
LIVE_CONTEXT_SECONDS = 1.2
MAX_WINDOW_SECONDS = 4.0  # a burst of audio (a slow network) is analysed up to this much at once
LIVE_EDGE_SECONDS = 0.15
CHORD_SECONDS = 0.3
CHORD_SWITCH_MARGIN = 0.03  # a new chord must beat the current one by this much (cosine units)
TUNING_AFTER_SECONDS = 3.0
TEMPO_EVERY_SECONDS = 2.0
TEMPO_WINDOW_SECONDS = 8.0
WAVO_WINDOW_SECONDS = 6.0
WAVO_EVERY_SECONDS = 0.4
WAVO_AFTER_SECONDS = 2.0  # less audio than this says too little to the network
MAX_SESSION_SECONDS = 60 * 60
INSTRUMENT_CHOICES = ("guitar", "bass", "ukulele", "piano")


@dataclass
class _Pending:
    strums: list[dict] = field(default_factory=list)
    notes: list[dict] = field(default_factory=list)
    key_events: list[dict] = field(default_factory=list)


class LiveTimelineSession:
    def __init__(self, sample_rate: int, *, source_type: str = "microphone", instrument: str = "guitar",
                 sample_format: str = "f32", channels: int = 1):
        if instrument not in INSTRUMENT_CHOICES:
            instrument = "guitar"
        self.buffer = LiveAudioBuffer(sample_rate, source_type=source_type, capacity_seconds=TEMPO_WINDOW_SECONDS + 2)
        self.source_type = source_type
        self.instrument = instrument
        self.sample_format = sample_format
        self.channels = channels
        self.tracker = KeyTracker(ANALYSIS_SR / HOP)
        self.seq = 0
        self._next_update = UPDATE_SECONDS
        self._next_heavy = HEAVY_SECONDS
        self._next_tempo = TEMPO_EVERY_SECONDS
        self._fed_until = -1.0
        self._tuning: Optional[float] = None
        self._voiced_seconds = 0.0
        self._chord: Optional[dict] = None
        self._chord_state: Optional[int] = None
        self._last_strum = -1.0
        self._bpm: Optional[float] = None
        self._beat_phase: Optional[float] = None  # time of one beat, for the strum grid
        self._pending = _Pending()
        self._wavo = None  # the engine module, looked up on the first analysis (loading takes a moment)
        self._wavo_checked = False
        self._next_wavo = WAVO_AFTER_SECONDS

    # ── input ─────────────────────────────────────────────────────────
    def push(self, data: bytes) -> list[dict]:
        """One PCM block from the browser -> the frames to send back (possibly none)."""
        block = decode_pcm_block(data, sample_format=self.sample_format, channels=self.channels)
        frames: list[dict] = []
        # Long blocks are fed in pieces so frames and analyses happen on schedule inside them.
        step = max(1, int(UPDATE_SECONDS * self.buffer.sample_rate))
        for i in range(0, block.size, step):
            self.buffer.push(block[i:i + step])
            if self.buffer.time >= self._next_heavy:
                self._heavy()
                while self._next_heavy <= self.buffer.time:
                    self._next_heavy += HEAVY_SECONDS
            while self.buffer.time >= self._next_update:
                frames.append(self._frame(self._next_update))
                self._next_update += UPDATE_SECONDS
        return frames

    @property
    def expired(self) -> bool:
        return self.buffer.time > MAX_SESSION_SECONDS

    # ── analysis ──────────────────────────────────────────────────────
    def _heavy(self) -> None:
        since = self.buffer.time - max(self._fed_until, 0.0)
        seconds = float(np.clip(since + LIVE_EDGE_SECONDS + 0.5, LIVE_CONTEXT_SECONDS, MAX_WINDOW_SECONDS))
        window, w0 = self.buffer.latest(seconds, sr=ANALYSIS_SR)
        if window.size < ANALYSIS_SR * 0.3:
            return
        feats = analyze_signal(window, ANALYSIS_SR, tuning=self._tuning, source=self.source_type,
                               hpss_kernel=LIVE_HPSS_KERNEL)
        if feats.times.size == 0:
            return
        times = feats.times + w0
        newest = w0 + window.size / ANALYSIS_SR - LIVE_EDGE_SECONDS
        sel = (times > self._fed_until) & (times <= newest)
        if self._tuning is None and feats.voiced.mean() > 0.5:
            self._voiced_seconds += HEAVY_SECONDS
            if self._voiced_seconds >= TUNING_AFTER_SECONDS:
                self._tuning = feats.tuning_semitones
        if np.any(sel):
            self._pending.key_events += self.tracker.update(feats.chroma[:, sel], times[sel],
                                                            bass=feats.chroma_bass[:, sel], voiced=feats.voiced[sel])
            if not self._wavo_chord():
                self._update_chord(feats, times, newest)
        self._find_strums(window, w0, newest)
        self._find_notes(feats, times, newest)
        if self.buffer.time >= self._next_tempo:
            self._estimate_tempo()
            self._next_tempo = self.buffer.time + TEMPO_EVERY_SECONDS
        self._fed_until = max(self._fed_until, newest)

    def _wavo_chord(self) -> bool:
        """The chord sounding now, from Wavo. False: not in use (or too early), so the templates decide."""
        if not self._wavo_checked:
            self._wavo, self._wavo_checked = wavo_engine(), True
        if self._wavo is None or self.buffer.time < WAVO_AFTER_SECONDS:
            return False
        if self.buffer.time < self._next_wavo:
            return True  # keep the last answer
        began = time.perf_counter()
        from services.wavo import decode, features

        audio, a0 = self.buffer.latest(WAVO_WINDOW_SECONDS, sr=features.SR)
        try:
            net = self._wavo.run_network(features.log_vqt(audio)[1])
            emit = decode.chord_logp(net["root"], net["quality"])
            tonic, mode, _, _ = decode.pick_key(net["key"], emit, decode.DEFAULTS["key_head"])
            segs = decode.decode_chords(net["root"], net["quality"], net["bass"], net["change"][:, 0], tonic, mode, features.FPS)
        except Exception:
            logger.exception("Wavo failed in a live session; the template engine takes over")
            self._wavo = None
            return False
        # On a slow computer Wavo runs less often, so it never takes more than a quarter of the time.
        self._next_wavo = self.buffer.time + max(WAVO_EVERY_SECONDS, 4 * (time.perf_counter() - began))
        at = max(0, int((audio.size / features.SR - LIVE_EDGE_SECONDS) * features.FPS))
        seg = next((s for s in segs if s["start"] <= at < s["end"]), segs[-1])
        if seg["state"] == decode.NO_CHORD or float(np.max(np.abs(audio[-features.SR // 2:]))) < 1e-3:
            root = quality = bass = None
        else:
            root, q = divmod(seg["state"], 10)
            suffix = decode.QUALITY_SUFFIX[q]
            quality, bass = WAVO_QUALITY.get(suffix, suffix), seg["bass"]
        now = ChordSegment(a0 + seg["start"] / features.FPS, self.buffer.time, root, quality, bass, confidence=seg["confidence"])
        info = {k: v for k, v in now.to_dict(uses_flats(self.tracker.current_key)).items()
                if k in ("symbol", "root", "quality", "bass", "is_passing", "confidence")}
        if self._chord is None or self._chord["symbol"] != info["symbol"]:
            self._chord = {**info, "start": round(max(0.0, now.start), 3)}
        return True

    def _update_chord(self, feats, times: np.ndarray, newest: float) -> None:
        recent = (times > newest - CHORD_SECONDS) & (times <= newest)
        if not np.any(recent):
            return
        scores = emission_scores(feats)[:, recent].mean(axis=1)
        best = int(np.argmax(scores))
        current = self._chord_state
        if current is not None and current != best and scores[best] - scores[current] < CHORD_SWITCH_MARGIN:
            return  # hysteresis: not clearly better than what is sounding
        if best == current:
            return
        self._chord_state = best
        if best == NO_CHORD:
            self._chord = {"symbol": "N", "root": None, "quality": None, "bass": None, "is_passing": False,
                           "confidence": round(float(scores[best]), 2), "start": round(float(times[recent][0]), 3)}
            return
        root, quality = state_parts(best)
        bass_frames = feats.bass_midi[recent]
        bass_frames = bass_frames[bass_frames >= 0]
        bass = int(np.bincount(bass_frames % 12).argmax()) if bass_frames.size else None
        seg = ChordSegment(float(times[recent][0]), newest, root, quality, bass,
                           confidence=float(np.clip((scores[best] - 0.55) / 0.4, 0, 1)))
        self._chord = {**{k: v for k, v in seg.to_dict(uses_flats(self.tracker.current_key)).items()
                          if k in ("symbol", "root", "quality", "bass", "is_passing", "confidence")},
                       "start": round(seg.start, 3)}

    def _beats_near(self, start: float, end: float) -> Optional[list[float]]:
        if not self._bpm or self._beat_phase is None:
            return None
        period = 60.0 / self._bpm
        k0 = int(np.floor((start - self._beat_phase) / period)) - 1
        k1 = int(np.ceil((end - self._beat_phase) / period)) + 1
        return [self._beat_phase + k * period for k in range(k0, k1 + 1)]

    def _find_strums(self, window: np.ndarray, w0: float, newest: float) -> None:
        end = w0 + window.size / ANALYSIS_SR
        beats = self._beats_near(w0, end)
        local_beats = [b - w0 for b in beats] if beats else None
        instrument = None if self.instrument in ("bass",) else self.instrument
        res = detect_strums(window, ANALYSIS_SR, instrument=instrument, beats=local_beats)
        for e in res.to_dicts():
            t = e["time"] + w0
            if self._last_strum + 0.05 < t <= newest:
                self._pending.strums.append({**e, "time": round(t, 3)})
                self._last_strum = t

    def _find_notes(self, feats, times: np.ndarray, newest: float) -> None:
        w0 = float(times[0] - feats.times[0])
        notes = [{**n, "start": round(n["start"] + w0, 3), "end": round(n["end"] + w0, 3)}
                 for n in extract_notes(feats)]
        fresh = [n for n in notes if self._fed_until < n["start"] <= newest]
        if not fresh:
            return
        chords = None
        if self._chord and self._chord.get("root"):
            chords = [{**self._chord, "start": min(self._chord["start"], fresh[0]["start"]), "end": newest + 10,
                       "type": "chord"}]
        placed = map_instruments(fresh, chords=chords, instruments=(self.instrument,))
        self._pending.notes += placed.get(self.instrument, [])

    def _estimate_tempo(self) -> None:
        import librosa

        audio, a0 = self.buffer.latest(TEMPO_WINDOW_SECONDS, sr=ANALYSIS_SR)
        if audio.size < ANALYSIS_SR * 4 or float(np.max(np.abs(audio))) < 1e-3:
            return
        env = librosa.onset.onset_strength(y=audio, sr=ANALYSIS_SR, hop_length=HOP)
        tempo, frames = librosa.beat.beat_track(onset_envelope=env, sr=ANALYSIS_SR, hop_length=HOP)
        bpm = float(np.atleast_1d(tempo)[0])
        if np.isfinite(bpm) and 40 <= bpm <= 240 and len(frames) >= 4:
            self._bpm = round(bpm, 1)
            self._beat_phase = a0 + float(librosa.frames_to_time(frames[-1], sr=ANALYSIS_SR, hop_length=HOP))

    # ── output ────────────────────────────────────────────────────────
    def _frame(self, t: float) -> dict:
        seg = self.tracker.current
        level, _ = self.buffer.latest(UPDATE_SECONDS)
        rms = float(np.sqrt(np.mean(level ** 2))) if level.size else 0.0
        modulated = any(e["type"] == "key_change" for e in self._pending.key_events)
        frame = {
            "type": "frame",
            "seq": self.seq,
            "time": round(t, 3),
            "key": seg.key if seg else None,
            "key_confidence": round(seg.confidence, 2) if seg else None,
            "modulation": modulated,
            "key_events": self._pending.key_events,
            "chord": self._chord,
            "bpm": self._bpm,
            "level_db": round(float(20 * np.log10(rms + 1e-9)), 1),
            "strums": self._pending.strums,
            "notes": [{k: n.get(k) for k in ("start", "end", "midi", "note", "role", "string", "string_name",
                                             "fret", "hand")} for n in self._pending.notes],
            "tuning_hz": round(440.0 * 2 ** ((self._tuning or 0.0) / 12), 2),
        }
        self.seq += 1
        self._pending = _Pending()
        return frame
