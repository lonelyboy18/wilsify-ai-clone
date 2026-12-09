import { describe, expect, it } from "vitest";
import {
  applyChunk,
  applyComplete,
  applyLiveFrame,
  chordAtTime,
  computeLayout,
  emptyTimeline,
  keyAtTime,
  lowerBound,
  lyricLineAt,
  applyLyrics,
  noteY,
  strumNear,
  visibleSlices,
  xAt,
} from "./model";
import type { LiveFrame, TimelineChunk, TimelineSlice } from "./types";

const chord = (symbol: string, changed = true, is_passing = false) => ({
  symbol,
  root: symbol[0],
  quality: "maj",
  bass: null,
  is_passing,
  confidence: 0.9,
  changed,
});

function slice(time: number, extra: Partial<TimelineSlice> = {}): TimelineSlice {
  return { time, duration: 0.5, instruments: {}, ...extra };
}

function chunk(index: number, start: number, end: number, slices: TimelineSlice[], isLast = false): TimelineChunk {
  return {
    type: "chunk",
    index,
    start,
    end,
    is_last: isLast,
    elapsed_seconds: 1,
    metadata: { tuning_hz: 440, bpm: 120, time_signature: "4/4", duration: 30, initial_key: "C Major", current_key: "C Major" },
    key_segments: [{ start: 0, end, key: "C Major", confidence: 0.8 }],
    timeline_slices: slices,
  };
}

describe("timeline store", () => {
  it("joins progressive chunks in time order and tracks how far the analysis has got", () => {
    let s = applyChunk(emptyTimeline(), chunk(0, 0, 15, [slice(0, { chord: chord("C") }), slice(2, { chord: chord("G") })]));
    expect(s.analysedUntil).toBe(15);
    expect(s.complete).toBe(false);
    s = applyChunk(s, chunk(1, 15, 30, [slice(16, { chord: chord("Am") })], true));
    expect(s.slices.map((x) => x.time)).toEqual([0, 2, 16]);
    s = applyComplete(s, { type: "complete", key: "A Minor", key_segments: [{ start: 0, end: 30, key: "A Minor", confidence: 0.9, key_source: "chords" }], bpm: 121, beats: [], downbeats: [], warnings: [] });
    expect(s.complete).toBe(true);
    expect(s.slices.every((x) => x.active_key === "A Minor")).toBe(true);
    expect(s.bpm).toBe(121);
  });

  it("finds the chord sounding at a time and recent strums with binary search", () => {
    const slices = [slice(0, { chord: chord("C") }), slice(1, { strum: { is_hit: true, strength: 0.8, articulation: "down_heavy", direction: "down" } }), slice(2, { chord: chord("F", true, true) })];
    expect(lowerBound(slices, 1.5)).toBe(2);
    expect(chordAtTime(slices, 1.5)?.symbol).toBe("C");
    expect(chordAtTime(slices, 2.1)?.is_passing).toBe(true);
    expect(strumNear(slices, 1.1)?.time).toBe(1);
    expect(strumNear(slices, 1.6)).toBeNull();
    expect(visibleSlices(slices, 1.2, 1.8).map((s) => s.time)).toEqual([1]);
    expect(keyAtTime([{ start: 0, end: 10, key: "G Major", confidence: 1 }], 4)).toBe("G Major");
  });

  it("puts live strums and notes within 20 ms into one slice (one column)", () => {
    const frame: LiveFrame = {
      type: "frame",
      seq: 0,
      time: 1.2,
      key: "G Major",
      key_confidence: 0.9,
      modulation: false,
      chord: { ...chord("G"), start: 0.5 },
      bpm: 120,
      level_db: -20,
      strums: [{ time: 1.0, is_hit: true, strength: 0.7, articulation: "down_heavy", direction: "down" }],
      notes: [
        { start: 1.012, end: 1.4, midi: 43, note: "G2", role: "chord_bass", string: 6, string_name: "E", fret: 3 },
        { start: 1.015, end: 1.3, midi: 69, note: "A4", role: "melody", string: 1, string_name: "E", fret: 5 },
      ],
      tuning_hz: 440,
    };
    const s = applyLiveFrame(emptyTimeline(), frame, "guitar");
    const strumSlice = s.slices.find((x) => x.strum);
    expect(strumSlice?.time).toBe(1.0);
    expect(strumSlice?.instruments.guitar?.map((n) => n.fret)).toEqual([3, 5]);
    expect(s.liveKey).toBe("G Major");
    expect(s.slices.find((x) => x.time === 0.5)?.chord?.changed).toBe(true);
    // A later frame with a different key flags the modulation.
    const s2 = applyLiveFrame(s, { ...frame, seq: 1, time: 1.24, key: "D Major", strums: [], notes: [] }, "guitar");
    expect(s2.modulationAt).toBe(1.24);
  });
});

describe("timeline layout", () => {
  it("draws every item of a slice at one x (strict parallel columns)", () => {
    const L = computeLayout(1000, 600, "all", 160, 0.3);
    expect(L.lanes.map((l) => l.instrument)).toEqual(["guitar", "bass", "ukulele", "piano"]);
    expect(xAt(L, 5, 5)).toBe(L.playheadX); // now is at the playhead
    expect(xAt(L, 6, 5) - xAt(L, 5, 5)).toBe(160);
    // One x per slice: the layout has no per-instrument x offset at all.
    const guitar = L.lanes[0];
    const e = noteY(guitar, { note: "E4", midi: 64, role: "melody", duration: 1, string: 1, fret: 0 });
    const low = noteY(guitar, { note: "E2", midi: 40, role: "chord_bass", duration: 1, string: 6, fret: 0 });
    expect(e).toBe(guitar.strings[0]);
    expect(low).toBe(guitar.strings[5]);
    expect(e!).toBeLessThan(low!); // string 1 (high e) on top, as in tab
  });

  it("places piano notes by pitch and ignores notes without a string", () => {
    const L = computeLayout(800, 400, "piano", 160, 0.85);
    const lane = L.lanes[0];
    const c4 = noteY(lane, { note: "C4", midi: 60, role: "chord_tone", duration: 1, hand: "right" })!;
    const c3 = noteY(lane, { note: "C3", midi: 48, role: "chord_tone", duration: 1, hand: "left" })!;
    expect(c4).toBeLessThan(c3);
    const g = computeLayout(800, 400, "guitar", 160, 0.3).lanes[0];
    expect(noteY(g, { note: "C9", midi: 120, role: "melody", duration: 1 })).toBeNull();
    expect(L.playheadX).toBe(680);
  });
});

describe("meter, capo and lyrics", () => {
  const capo = { concert_key: "Bb Major", recommended_capo: 3, shapes_key: "G Major", capo_chords: { Bb: "G", F: "D" }, open_share: 1 };

  it("keeps the meter and capo from chunks and gives every chord its capo shape on completion", () => {
    const c = chunk(0, 0, 15, [slice(0, { chord: chord("Bb") }), slice(2, { chord: { ...chord("F"), root: "F" } })], true);
    c.metadata = { ...c.metadata, time_signature: "3/4", capo };
    let s = applyChunk(emptyTimeline(), c);
    expect(s.meter).toBe("3/4");
    expect(s.capo?.recommended_capo).toBe(3);
    s = applyComplete(s, { type: "complete", key: "Bb Major", key_segments: [], bpm: 90, meter: "3/4", capo, beats: [], downbeats: [], warnings: [] });
    expect(s.slices.map((x) => x.chord?.capo_chord_symbol)).toEqual(["G", "D"]);
  });

  it("finds the lyric line being sung and the current word", () => {
    const words = [
      { word: "Hel", start: 1.0, end: 1.3 },
      { word: "lo", start: 1.35, end: 1.7 },
      { word: "world", start: 1.8, end: 2.4 },
      { word: "again", start: 5.0, end: 5.6 },
    ];
    const s = applyLyrics(emptyTimeline(), { type: "lyrics", status: "ok", words: [words[3], ...words.slice(0, 3)] });
    expect(s.lyrics.map((w) => w.word)).toEqual(["Hel", "lo", "world", "again"]);
    expect(lyricLineAt(s.lyrics, 1.5)).toEqual({ words: words.slice(0, 3), current: 1 });
    expect(lyricLineAt(s.lyrics, 2.6).words.map((w) => w.word)).toEqual(["Hel", "lo", "world"]);
    expect(lyricLineAt(s.lyrics, 3.5).words).toEqual([]);
    expect(lyricLineAt(s.lyrics, 4.3)).toEqual({ words: [words[3]], current: -1 }); // the next line, a second ahead
    expect(lyricLineAt([], 1).words).toEqual([]);
  });
});
