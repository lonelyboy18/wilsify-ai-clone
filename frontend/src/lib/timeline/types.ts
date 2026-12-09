/** The timeline JSON from the backend (services/pipeline/timeline.py and live.py). Times are seconds. */

export type InstrumentId = "guitar" | "bass" | "ukulele" | "piano";
export type InstrumentView = InstrumentId | "all";
export type SourceType = "microphone" | "browser_tab" | "youtube_url" | "local_file";
export type NoteRole = "chord_bass" | "chord_tone" | "melody" | "root" | "bass";
export type Articulation = "down_heavy" | "up_light" | "arpeggio_pluck" | "key_strike";

export interface ChordInfo {
  symbol: string;
  root: string | null;
  quality: string | null;
  bass: string | null;
  is_passing: boolean;
  /** Why a passing chord is there: bass_walk | chromatic_approach | secondary_dominant | suspension. */
  passing_function?: string | null;
  /** The shape to finger with the recommended capo on. */
  capo_chord_symbol?: string | null;
  confidence: number;
  changed?: boolean;
}

export interface StrumInfo {
  is_hit: boolean;
  strength: number;
  articulation: Articulation | string;
  direction: "down" | "up" | null;
  direction_source?: string | null;
}

export interface InstrumentNote {
  note: string;
  midi: number;
  role: NoteRole | string;
  duration: number;
  string?: number | null;
  string_name?: string | null;
  fret?: number | null;
  hand?: "left" | "right" | null;
}

export interface LyricWord {
  word: string;
  start: number;
  end: number;
  probability?: number | null;
}

export interface TimelineSlice {
  time: number;
  duration: number;
  beat_position?: string | null;
  active_key?: string | null;
  chord?: ChordInfo | null;
  strum?: StrumInfo | null;
  instruments: Partial<Record<InstrumentId, InstrumentNote[]>>;
  lyrics?: LyricWord[];
}

export interface KeySegment {
  start: number;
  end: number;
  key: string;
  confidence: number;
  is_modulation?: boolean;
  mode_hint?: string | null;
  key_source?: string | null;
}

export interface TimelineMetadata {
  tuning_hz: number;
  initial_key?: string | null;
  current_key?: string | null;
  bpm?: number | null;
  time_signature?: string | null;
  beats_per_bar?: number | null;
  /** Time of bar 1's downbeat; earlier beats (a pickup) are bar 0. */
  bar1_time?: number | null;
  pickup_beats?: number;
  capo?: CapoAdvice | null;
  diagnostics?: AudioDiagnostics | null;
  duration: number;
  engines?: Record<string, string>;
}

export interface CapoAdvice {
  concert_key: string | null;
  recommended_capo: number;
  shapes_key: string | null;
  capo_chords: Record<string, string>;
  open_share: number;
}

export interface AudioDiagnostics {
  clipping_ratio: number;
  estimated_snr_db: number | null;
  tuning_hz: number;
  is_acoustic_solo: boolean;
  mix_type: "acoustic_solo" | "full_mix";
  quality: string;
  strictness: number;
}

export interface TimelineChunk {
  type: "chunk";
  index: number;
  start: number;
  end: number;
  is_last: boolean;
  elapsed_seconds: number;
  metadata: TimelineMetadata;
  key_segments: KeySegment[];
  timeline_slices: TimelineSlice[];
}

export interface TimelineComplete {
  type: "complete";
  key: string | null;
  key_segments: KeySegment[];
  bpm: number | null;
  meter?: string | null;
  capo?: CapoAdvice | null;
  beats: number[];
  downbeats: number[];
  warnings: string[];
}

/** Optional: words from the vocal stem (sent before "complete" when lyrics were asked for). */
export interface TimelineLyrics {
  type: "lyrics";
  status: "ok" | "unavailable" | "no_vocals" | "failed";
  language?: string | null;
  words: LyricWord[];
  message?: string;
}

export interface TimelineMedia {
  type: "media";
  title: string;
  playback_url: string;
}

export interface TimelineError {
  type: "error";
  code: string;
  message: string;
}

export type TimelineEvent = TimelineChunk | TimelineComplete | TimelineLyrics | TimelineMedia | TimelineError;

/** One message of the live WebSocket (~25 per second of audio). */
export interface LiveFrame {
  type: "frame";
  seq: number;
  time: number;
  key: string | null;
  key_confidence: number | null;
  modulation: boolean;
  chord: (ChordInfo & { start: number }) | null;
  bpm: number | null;
  level_db: number;
  strums: (StrumInfo & { time: number; notes?: number; spread_ms?: number })[];
  notes: (Omit<InstrumentNote, "duration"> & { start: number; end: number })[];
  tuning_hz: number;
}
