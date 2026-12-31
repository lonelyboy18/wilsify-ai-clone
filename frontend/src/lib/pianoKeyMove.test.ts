/** Piano chords on the Analysis page move by as much as the key does, and all the chords of a song stay together. */
import { expect, it } from "vitest";
import { chordMidiNotes, parseChordSymbol } from "./chordTheory";
import { PIANO_RANGE, pianoNotes } from "./playChord";
import { transposeChord } from "./transpose";

const ROOTS = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];
const TYPES = ["", "m", "7", "maj7", "m7"];
const today = (name: string) => chordMidiNotes(parseChordSymbol(name), 60);
const notes = (song: string[], i: number, shift: number) => {
  const moved = song.map((c) => parseChordSymbol(transposeChord(c, shift)));
  return pianoNotes(moved[i], shift, moved);
};
const moves = (song: string[], shift: number) => [...new Set(song.flatMap((c, i) => notes(song, i, shift).map((n, j) => n - today(c)[j])))];

it("sounds exactly as before when the key hasn't changed", () => {
  for (const root of ROOTS) for (const type of [...TYPES, "9", "maj13", "dim", "sus4"]) {
    const chord = parseChordSymbol(root + type);
    expect(pianoNotes(chord, 0, [chord])).toEqual(today(root + type));
  }
});

it("Bb to C goes up 2, not down 10", () => {
  expect(moves(["Bb"], 2)).toEqual([2]);
});

it("moves every chord by the key change: none of the 720 is off by more than half an octave", () => {
  let off = 0;
  for (const type of TYPES) for (const root of ROOTS) for (let s = 1; s <= 6; s++) for (const shift of [s, -s]) {
    if (moves([root + type], shift).some((m) => m !== shift)) off++;
  }
  expect(off).toBe(0);
});

it("moves a whole song's chords by the same amount for every shift, and keeps them in the piano range", () => {
  const songs = [["Bb", "C", "F", "Gm"], ["B", "E", "F#7", "G#m7"], ROOTS.map((r) => `${r}maj7`), ["Am7", "B9", "Cadd9"]];
  for (const song of songs) for (let shift = -23; shift <= 23; shift++) {
    if (!shift) continue;
    const by = moves(song, shift);
    expect(by, `${song} ${shift}`).toHaveLength(1);
    expect(Math.abs(by[0] - shift) % 12).toBe(0);
    const all = song.flatMap((_, i) => notes(song, i, shift));
    expect(Math.min(...all)).toBeGreaterThanOrEqual(PIANO_RANGE.low);
    expect(Math.max(...all)).toBeLessThanOrEqual(PIANO_RANGE.high);
  }
});

it("moves the whole song an octave when one of its chords would leave the range", () => {
  expect(moves(["C", "B9"], 5)).toEqual([-7]);
  expect(moves(["C"], 5)).toEqual([5]);
});
