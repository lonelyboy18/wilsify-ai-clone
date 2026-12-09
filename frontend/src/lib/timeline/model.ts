/**
 * The timeline as the page keeps it: slices sorted by time, key segments, BPM. Chunks from a
 * file/link job and frames from the live socket both land here; the canvas reads it every
 * animation frame, so lookups are binary searches, not scans.
 */
import type {
  CapoAdvice,
  ChordInfo,
  InstrumentId,
  InstrumentNote,
  InstrumentView,
  KeySegment,
  LiveFrame,
  LyricWord,
  TimelineChunk,
  TimelineComplete,
  TimelineLyrics,
  TimelineSlice,
} from "./types";

export const INSTRUMENT_IDS: InstrumentId[] = ["guitar", "bass", "ukulele", "piano"];

/** Strings from string 1 (thinnest, drawn on top) down, as in tab. */
export const STRING_LABELS: Record<Exclude<InstrumentId, "piano">, string[]> = {
  guitar: ["e", "B", "G", "D", "A", "E"],
  bass: ["G", "D", "A", "E"],
  ukulele: ["A", "E", "C", "G"],
};

export const INSTRUMENT_NAMES: Record<InstrumentView, string> = {
  guitar: "Guitar 6-String",
  bass: "Bass 4-String",
  ukulele: "Ukulele 4-String",
  piano: "Piano Roll",
  all: "All Parallel",
};

export interface TimelineState {
  slices: TimelineSlice[];
  keySegments: KeySegment[];
  bpm: number | null;
  tuningHz: number | null;
  meter: string | null;
  capo: CapoAdvice | null;
  /** Words from the vocal stem, sorted by start (empty until a lyrics event arrives). */
  lyrics: LyricWord[];
  duration: number;
  /** Chunks received so far (file/link) — the timeline is complete up to `analysedUntil`. */
  analysedUntil: number;
  complete: boolean;
  /** Live: the newest frame's state. */
  liveChord: (ChordInfo & { start: number }) | null;
  liveKey: string | null;
  modulationAt: number | null;
  levelDb: number | null;
}

export function emptyTimeline(): TimelineState {
  return {
    slices: [],
    keySegments: [],
    bpm: null,
    tuningHz: null,
    meter: null,
    capo: null,
    lyrics: [],
    duration: 0,
    analysedUntil: 0,
    complete: false,
    liveChord: null,
    liveKey: null,
    modulationAt: null,
    levelDb: null,
  };
}

/** Index of the first slice with time >= t. */
export function lowerBound(slices: TimelineSlice[], t: number): number {
  let lo = 0;
  let hi = slices.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (slices[mid].time < t) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

/** Slices in [from, to], plus the one before `from` (its chord block reaches into view). */
export function visibleSlices(slices: TimelineSlice[], from: number, to: number): TimelineSlice[] {
  const a = Math.max(0, lowerBound(slices, from) - 1);
  const b = lowerBound(slices, to);
  return slices.slice(a, b + 1).filter((s) => s.time <= to);
}

/** Inserts slices keeping time order (chunks arrive in order; this also tolerates overlap). */
export function mergeSlices(into: TimelineSlice[], add: TimelineSlice[]): TimelineSlice[] {
  if (add.length === 0) return into;
  if (into.length === 0 || add[0].time > into[into.length - 1].time) return into.concat(add);
  return into.concat(add).sort((a, b) => a.time - b.time);
}

export function applyChunk(state: TimelineState, chunk: TimelineChunk): TimelineState {
  return {
    ...state,
    slices: mergeSlices(state.slices, chunk.timeline_slices),
    keySegments: chunk.key_segments,
    bpm: chunk.metadata.bpm ?? state.bpm,
    tuningHz: chunk.metadata.tuning_hz,
    meter: chunk.metadata.time_signature ?? state.meter,
    capo: chunk.metadata.capo ?? state.capo,
    duration: chunk.metadata.duration,
    analysedUntil: chunk.end,
    complete: chunk.is_last ? state.complete : false,
  };
}

/** The final summary: chord-informed key segments replace the progressive ones. */
export function applyComplete(state: TimelineState, done: TimelineComplete): TimelineState {
  const keyAt = (t: number) => keyAtTime(done.key_segments, t);
  return {
    ...state,
    keySegments: done.key_segments,
    bpm: done.bpm ?? state.bpm,
    meter: done.meter ?? state.meter,
    capo: done.capo ?? state.capo,
    complete: true,
    analysedUntil: state.duration,
    slices: state.slices.map((s) => {
      const capoShape = s.chord && done.capo ? done.capo.capo_chords[s.chord.symbol] : undefined;
      return {
        ...s,
        active_key: keyAt(s.time) ?? s.active_key,
        chord: s.chord && capoShape ? { ...s.chord, capo_chord_symbol: capoShape } : s.chord,
      };
    }),
  };
}

const LIVE_MERGE_SECONDS = 0.02;
const LIVE_HISTORY_SECONDS = 120;

/**
 * Folds one live frame into the timeline. Strums and notes carry their own stream time, so
 * they become slices where they happened; items within 20 ms share a slice (one column).
 */
export function applyLiveFrame(state: TimelineState, frame: LiveFrame, instrument: InstrumentId): TimelineState {
  const add: TimelineSlice[] = [];
  const at = (t: number): TimelineSlice => {
    let s = add.find((x) => Math.abs(x.time - t) <= LIVE_MERGE_SECONDS);
    if (!s) {
      const i = lowerBound(state.slices, t - LIVE_MERGE_SECONDS);
      const existing = state.slices[i];
      if (existing && Math.abs(existing.time - t) <= LIVE_MERGE_SECONDS) {
        s = { ...existing, instruments: { ...existing.instruments } };
        state = { ...state, slices: state.slices.filter((x) => x !== existing) };
      } else {
        s = { time: t, duration: 0, chord: null, strum: null, instruments: {} };
      }
      add.push(s);
    }
    return s;
  };
  const chord = frame.chord;
  const chordAt = (t: number): ChordInfo | null =>
    chord && chord.start <= t + LIVE_MERGE_SECONDS ? { ...chord, changed: Math.abs(chord.start - t) <= LIVE_MERGE_SECONDS } : null;

  for (const st of frame.strums) {
    const s = at(st.time);
    s.strum = { is_hit: true, strength: st.strength, articulation: st.articulation, direction: st.direction, direction_source: st.direction_source };
    s.chord = chordAt(st.time) ?? s.chord;
  }
  for (const n of frame.notes) {
    const s = at(n.start);
    const note: InstrumentNote = { ...n, duration: Math.max(0, n.end - n.start) };
    s.instruments = { ...s.instruments, [instrument]: [...(s.instruments[instrument] ?? []), note] };
    s.chord = chordAt(n.start) ?? s.chord;
  }
  if (chord && state.liveChord?.start !== chord.start) {
    const s = at(chord.start);
    s.chord = { ...chord, changed: true };
  }
  const horizon = frame.time - LIVE_HISTORY_SECONDS;
  let slices = mergeSlices(state.slices, add.sort((a, b) => a.time - b.time));
  if (slices.length && slices[0].time < horizon) slices = slices.slice(lowerBound(slices, horizon));
  const changedKey = frame.key && frame.key !== state.liveKey && state.liveKey !== null;
  return {
    ...state,
    slices,
    liveChord: chord,
    liveKey: frame.key ?? state.liveKey,
    modulationAt: changedKey || frame.modulation ? frame.time : state.modulationAt,
    bpm: frame.bpm ?? state.bpm,
    tuningHz: frame.tuning_hz,
    levelDb: frame.level_db,
    duration: frame.time,
    analysedUntil: frame.time,
  };
}

export function keyAtTime(segments: KeySegment[], t: number): string | null {
  for (const s of segments) if (s.start - 1e-6 <= t && t < s.end + 1e-6) return s.key;
  return segments.length ? segments[segments.length - 1].key : null;
}

export function keySegmentAt(segments: KeySegment[], t: number): KeySegment | null {
  for (const s of segments) if (s.start - 1e-6 <= t && t < s.end + 1e-6) return s;
  return segments.length ? segments[segments.length - 1] : null;
}

export function applyLyrics(state: TimelineState, ev: TimelineLyrics): TimelineState {
  return { ...state, lyrics: [...ev.words].sort((a, b) => a.start - b.start) };
}

/** A pause longer than this between two words starts a new lyric line (as lyrics_transcribe). */
export const LYRIC_LINE_GAP = 0.65;
const LYRIC_LINE_MAX_WORDS = 10;

/**
 * The lyric line around t: the words of the line being sung (or the next one, if it starts
 * within a second), and the index of the word at t (-1 between words).
 */
export function lyricLineAt(words: LyricWord[], t: number): { words: LyricWord[]; current: number } {
  if (words.length === 0) return { words: [], current: -1 };
  let lo = 0;
  let hi = words.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (words[mid].start <= t) lo = mid + 1;
    else hi = mid;
  }
  let i = lo - 1; // last word started at or before t
  if (i < 0 || (t > words[i].end + LYRIC_LINE_GAP && (lo >= words.length || words[lo].start - t > 1))) {
    if (lo < words.length && words[lo].start - t <= 1) i = lo;
    else return { words: [], current: -1 };
  } else if (t > words[i].end + LYRIC_LINE_GAP && lo < words.length) {
    i = lo;
  }
  let a = i;
  while (a > 0 && words[a].start - words[a - 1].end <= LYRIC_LINE_GAP && i - a < LYRIC_LINE_MAX_WORDS - 1) a--;
  let b = i;
  while (b + 1 < words.length && words[b + 1].start - words[b].end <= LYRIC_LINE_GAP && b - a < LYRIC_LINE_MAX_WORDS - 1) b++;
  const line = words.slice(a, b + 1);
  const current = line.findIndex((w) => w.start <= t && t < w.end + 0.05);
  return { words: line, current };
}

/** The chord sounding at t: the last slice at or before t that carries a chord. */
export function chordAtTime(slices: TimelineSlice[], t: number): ChordInfo | null {
  for (let i = lowerBound(slices, t + 1e-6) - 1; i >= 0; i--) if (slices[i].chord) return slices[i].chord ?? null;
  return null;
}

/** The most recent strum at or before t, if it is within `window` seconds. */
export function strumNear(slices: TimelineSlice[], t: number, window = 0.25): TimelineSlice | null {
  for (let i = lowerBound(slices, t + 1e-6) - 1; i >= 0 && slices[i].time >= t - window; i--) if (slices[i].strum) return slices[i];
  return null;
}

// ── layout ───────────────────────────────────────────────────────────

export interface Lane {
  instrument: InstrumentId;
  top: number;
  height: number;
  /** y of each string line (string 1 first), or for piano the pitch range shown. */
  strings: number[];
  minMidi?: number;
  maxMidi?: number;
}

export interface Layout {
  width: number;
  height: number;
  playheadX: number;
  pxPerSecond: number;
  chordTop: number;
  chordHeight: number;
  strumY: number;
  lanes: Lane[];
}

export const CHORD_LANE = 34;
export const STRUM_LANE = 22;
export const LANE_GAP = 10;

export function lanesFor(view: InstrumentView): InstrumentId[] {
  return view === "all" ? INSTRUMENT_IDS : [view];
}

/**
 * Lanes stacked under the chord and strum rows. `playheadFraction`: where "now" sits
 * (0.3 for playback, so upcoming notes are visible; 0.85 live, where only the past exists).
 */
export function computeLayout(width: number, height: number, view: InstrumentView, pxPerSecond: number, playheadFraction: number): Layout {
  const ids = lanesFor(view);
  const top = CHORD_LANE + STRUM_LANE + 8;
  const avail = Math.max(60, height - top - LANE_GAP * (ids.length - 1) - 6);
  const weights = ids.map((id) => (id === "guitar" ? 6 : id === "piano" ? 6 : 4));
  const total = weights.reduce((a, b) => a + b, 0);
  let y = top;
  const lanes: Lane[] = ids.map((id, i) => {
    const h = (avail * weights[i]) / total;
    const lane: Lane = { instrument: id, top: y, height: h, strings: [] };
    if (id === "piano") {
      lane.minMidi = 36;
      lane.maxMidi = 84;
    } else {
      const n = STRING_LABELS[id].length;
      const pad = Math.min(14, h / (n + 1));
      lane.strings = Array.from({ length: n }, (_, k) => y + pad + ((h - 2 * pad) * k) / Math.max(1, n - 1));
    }
    y += h + LANE_GAP;
    return lane;
  });
  return { width, height, playheadX: Math.round(width * playheadFraction), pxPerSecond, chordTop: 4, chordHeight: CHORD_LANE - 8, strumY: CHORD_LANE + STRUM_LANE / 2, lanes };
}

/** x of a moment: every item of one slice uses this, so a column is exactly vertical. */
export function xAt(layout: Layout, t: number, now: number): number {
  return layout.playheadX + (t - now) * layout.pxPerSecond;
}

export function pianoY(lane: Lane, midi: number): number {
  const lo = lane.minMidi ?? 36;
  const hi = lane.maxMidi ?? 84;
  const clamped = Math.min(hi, Math.max(lo, midi));
  return lane.top + lane.height - ((clamped - lo + 0.5) / (hi - lo + 1)) * lane.height;
}

/** y of a note in its lane (string line, or pitch for piano); null if it has no place there. */
export function noteY(lane: Lane, note: InstrumentNote): number | null {
  if (lane.instrument === "piano") return pianoY(lane, note.midi);
  if (!note.string || note.string < 1 || note.string > lane.strings.length) return null;
  return lane.strings[note.string - 1];
}

export function isMelody(note: InstrumentNote): boolean {
  return note.role === "melody";
}
