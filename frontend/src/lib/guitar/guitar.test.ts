import { describe, expect, it } from "vitest";
import { addNote, shiftPitch, type SheetModel, type SheetNote } from "../sheetEdit";
import { moveFret, movePhrase, moveString, phraseAround, OPEN, playedNotes, removeNote, secondsAt } from "./fretting";
import { layoutTab } from "./layout";
import { withCurrentChords, type GuitarNotes } from "./notes";

const at = (string: number, fret: number, t: number, more: Partial<SheetNote> = {}): SheetNote => ({
  start: t * 2, end: t * 2 + 1, t0: t, t1: t + 0.5, midi: OPEN[string] + fret, string, fret, velocity: 0.8, rightFinger: string > 3 ? "p" : "i", ...more,
});
const model = (notes: SheetNote[]): SheetModel => ({
  instrument: "guitar", title: "x", bpm: 120, beatsPerBar: 4, key: "C Major", notes, chords: [],
  beatTimes: [[0, 0], [1, 0.5], [2, 1.1], [3, 1.6]], // the second beat was played late
});

describe("where the notes are played", () => {
  it("keeps the recording's own times, strings and frets, and guesses the thumb from the strings", () => {
    const [bass, melody] = playedNotes(model([at(6, 3, 0), at(2, 1, 0)]));
    expect(bass).toMatchObject({ string: 6, fret: 3, start: 0, thumb: true });
    expect(melody).toMatchObject({ string: 2, fret: 1, thumb: false });
  });

  it.each([[2], [-2], [-3], [12], [-12], [5]])("moved by %i, every note keeps its pitch class, fits the neck and has its own string", (shift) => {
    const notes = [at(6, 0, 0), at(3, 0, 0), at(2, 1, 0), at(1, 3, 0), at(5, 2, 1), at(1, 20, 1.5)];
    const out = playedNotes(model(notes), shift);
    expect(out).toHaveLength(notes.length);
    for (const n of out) {
      expect(OPEN[n.string] + n.fret).toBe(n.midi);
      expect(n.fret).toBeGreaterThanOrEqual(0);
      expect(n.fret).toBeLessThanOrEqual(22);
      expect(Math.abs((n.midi - notes[n.index].midi - shift) % 12)).toBe(0);
    }
    expect(new Set(out.filter((n) => n.start === 0).map((n) => n.string)).size).toBe(4);
  });

  it("a capo makes the frets smaller by its number", () => {
    expect(playedNotes(model([at(3, 5, 0), at(1, 2, 1)]), -2).map((n) => [n.string, n.fret])).toEqual([[3, 3], [1, 0]]);
  });

  it("gives a note added on the Sheet page its time from the song's beats", () => {
    const m = addNote(model([at(1, 0, 0)]), 2.5, 64, 0.5);
    expect(secondsAt(m, 2.5)).toBeCloseTo(1.35);
    expect(playedNotes(m)[1]).toMatchObject({ start: expect.closeTo(1.35), string: 1, fret: 0 });
  });
});

describe("corrections", () => {
  const m = model([at(6, 3, 0), at(2, 1, 0), at(1, 0, 1)]);
  it("fret and string changes touch only that note, and never leave the neck", () => {
    expect(moveFret(m, 1, 1).notes[1]).toMatchObject({ midi: 61, string: 2, fret: 2, edited: true });
    expect(moveFret(m, 1, 1).notes[0]).toBe(m.notes[0]);
    expect(moveFret(m, 2, -1).notes[2]).toMatchObject({ midi: 63, string: 2, fret: 4 });
    expect(moveString(m, 1, 1).notes[1]).toMatchObject({ midi: 60, string: 3, fret: 5 });
    expect(moveString(m, 0, 1)).toBe(m);
    expect(removeNote(m, 0).notes).toHaveLength(2);
  });
  it("the Sheet page's pitch edit gives the TAB a matching string and fret", () => {
    expect(shiftPitch(m, 1, 2).notes.find((n) => n.edited)).toMatchObject({ midi: 62, string: 2, fret: 3 });
  });
});

it("the sheet follows chords corrected after the notes were made, and only then", () => {
  const chords = (name: string) => JSON.stringify({ chordTimeline: [{ chord: name, start: 0, end: 1.1 }, { chord: "G7/D", start: 1.1, end: 1.6 }] });
  const notes: GuitarNotes = { model: { ...model([]), chords: [{ start: 0, end: 2, name: "typed" }] }, sheet: {}, fullBand: null, singing: null, chordsFrom: JSON.stringify(JSON.parse(chords("C")).chordTimeline) };
  expect(withCurrentChords(notes, chords("C"))).toBe(notes);
  expect(withCurrentChords(notes, chords("Am")).model.chords).toEqual([{ start: 0, end: 2, name: "Am" }, { start: 2, end: 3, name: "G7/D" }]);
});

describe("moving a phrase on the neck", () => {
  const bars = [0, 2, 4, 6, 8, 10];
  const run = [0, 0.25, 0.5, 0.75].map((t, i) => at(1, [5, 7, 8, 5][i], t));
  const m = model([...run, at(1, 3, 3)]);
  const same = (a: SheetModel, b: SheetModel) => expect(a.notes.map((n) => n.midi)).toEqual(b.notes.map((n) => n.midi));

  it("a phrase ends at a pause and is never longer than the bars next to it", () => {
    const played = playedNotes(m);
    expect(phraseAround(played, 1, bars, 120)).toEqual([0, 1, 2, 3]);
    expect(phraseAround(played, 4, bars, 120)).toEqual([4]);
    const long = playedNotes(model(Array.from({ length: 48 }, (_, i) => at(1, 5, i * 0.25))));
    expect(phraseAround(long, 24, bars, 120).map((i) => long[i].start)).toEqual(Array.from({ length: 24 }, (_, i) => 4 + i * 0.25));
  });

  it.each([[0], [-2], [3]])("goes lower and higher with the same notes, inside one hand position (shift %i)", (shift) => {
    const played = playedNotes(m, shift);
    const phrase = [0, 1, 2, 3];
    const height = (x: SheetModel) => playedNotes(x, shift).slice(0, 4).reduce((a, n) => a + n.fret, 0);
    for (const by of [1, -1] as const) {
      const moved = movePhrase(m, played, phrase, by);
      if (!moved) continue;
      same(moved, m);
      expect(Math.sign(height(moved) - height(m))).toBe(by);
      expect(moved.notes[4]).toBe(m.notes[4]);
      const frets = playedNotes(moved, shift).slice(0, 4).map((n) => n.fret).filter((f) => f > 0);
      expect(Math.max(...frets) - Math.min(...frets)).toBeLessThanOrEqual(5);
    }
    expect(movePhrase(m, played, phrase, 1)).not.toBeNull();
  });

  it("says no when there is nowhere to go, and never puts two notes on one string", () => {
    const low = model([at(6, 0, 0), at(6, 1, 0.3)]);
    expect(movePhrase(low, playedNotes(low), [0, 1], -1)).toBeNull();
    expect(movePhrase(low, playedNotes(low), [0, 1], 1)).toBeNull();
    const chord = model([at(4, 2, 0), at(3, 0, 0), at(2, 1, 0)]);
    const up = movePhrase(chord, playedNotes(chord), [0, 1, 2], 1)!;
    same(up, chord);
    expect(new Set(up.notes.map((n) => n.string)).size).toBe(3);
  });
});

describe("the TAB's layout", () => {
  const fast = playedNotes(model(Array.from({ length: 40 }, (_, i) => at(1 + (i % 2), 10 + (i % 3), 1 + i * 0.06))));
  const chords = [{ start: 1, text: "F#m7b5" }, { start: 1.1, text: "Bbmaj7" }, { start: 2, text: "C" }];
  const l = layoutTab(fast, (n) => String(n.fret), chords, [1, 2, 3, 4], 5, 60);

  it("numbers never overlap, however fast the notes and however far zoomed out", () => {
    const xs = fast.map((n) => l.column.get(n.index)!);
    for (let i = 1; i < xs.length; i++) expect(xs[i] - xs[i - 1]).toBeGreaterThanOrEqual(24);
  });
  it("chord names never overlap, and time never runs backwards", () => {
    expect(l.x(1.1) - l.x(1)).toBeGreaterThanOrEqual("F#m7b5".length * 8);
    for (let t = 0; t < 6; t += 0.01) expect(l.x(t + 0.01)).toBeGreaterThanOrEqual(l.x(t));
  });
  it("a bar line stands just before the note on its first beat, clear of every number", () => {
    expect(l.bars).toHaveLength(4);
    const xs = fast.map((n) => l.column.get(n.index)!);
    for (const b of l.bars) for (const x of xs) expect(Math.abs(b - x)).toBeGreaterThanOrEqual(13);
  });
  it("notes plucked together share one column, and slow notes keep the song's own spacing", () => {
    const two = playedNotes(model([at(6, 3, 1), at(2, 10, 1.02), at(1, 0, 3)]));
    const wide = layoutTab(two, (n) => String(n.fret), [], [], 4, 100);
    expect(wide.column.get(0)).toBe(wide.column.get(1));
    expect(wide.column.get(2)! - wide.column.get(0)!).toBeCloseTo(200);
  });
});
