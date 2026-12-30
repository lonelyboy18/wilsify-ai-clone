import { describe, expect, it } from "vitest";
import chordNames from "./__fixtures__/chordNames.json?raw";
import { barreChords, chordFeel, chordLevel, levelShares, readChord } from "./chordLevels";

describe("chordLevel", () => {
  it.each([
    ["D", "easy"], ["Am", "easy"], ["G7", "easy"], ["Cmaj7", "easy"], ["Dsus4", "easy"], ["E5", "easy"], ["F#5", "easy"],
    ["F#m", "medium"], ["G#m", "medium"], ["Bbm", "medium"], ["Bm", "medium"], ["F", "medium"], ["Bb", "medium"], ["Bsus4", "medium"],
    ["Bb7", "medium"], ["F#m7", "medium"], ["Cadd9", "medium"], ["Bdim", "medium"], ["D/C", "medium"],
    ["Bm7b5", "hard"], ["C13", "hard"], ["C7b9", "hard"], ["N.C.", null], ["Cweird", null],
  ])("%s is %s", (symbol, level) => expect(chordLevel(symbol)).toBe(level));

  it("only chords with an open shape are easy among the plain ones", () => {
    const roots = ["C", "C#", "Db", "D", "D#", "Eb", "E", "F", "F#", "Gb", "G", "G#", "Ab", "A", "A#", "Bb", "B"];
    expect(roots.flatMap((r) => [r, `${r}m`]).filter((c) => chordLevel(c) === "easy")).toEqual(["C", "D", "Dm", "E", "Em", "G", "A", "Am"]);
  });

  it("names the plain chords that need a barre, the longest-lasting first", () => {
    const seg = (chord: string, start: number, end: number) => ({ chord, start, end });
    expect(barreChords([seg("G", 0, 4), seg("Bm", 4, 5), seg("F#m", 5, 8), seg("F#m7", 8, 12), seg("Bm", 12, 13), seg("D/F#", 13, 14)])).toEqual(["F#m", "Bm"]);
    expect(barreChords([seg("G", 0, 4), seg("Em", 4, 5)])).toEqual([]);
  });

  it("shares add up to 100", () => {
    const s = levelShares([{ chord: "G", start: 0, end: 1 }, { chord: "F#m7", start: 1, end: 2 }, { chord: "C13", start: 2, end: 3 }]);
    expect(s.easy + s.medium + s.hard).toBe(100);
  });
});

describe("chordFeel", () => {
  it.each([
    ["D/C", "G", "feels like D7: C in the bass"],
    ["Am/G", "F", "feels like Am7: G in the bass"],
    ["G/F#", "Em", "feels like Gmaj7: F# in the bass"],
    ["F#dim", "G", "stands in for D7 before G"],
    ["Ab7", "G", "stands in for D7, sliding down to G"],
    ["D7", "G", "pulls into G"],
    ["Dsus4", "D", "holds back, then settles on D"],
    ["D", "G", null], ["D/F#", "G", null], ["F#dim", "C", null],
  ])("%s before %s", (symbol, next, feel) => expect(chordFeel(symbol, next)).toBe(feel));
});

describe("readChord", () => {
  const { notes, types, notChords } = JSON.parse(chordNames) as { notes: Record<string, number>; types: string[]; notChords: string[] };

  it("reads every chord the engines can write exactly as the backend does", () => {
    const wrong: string[] = [];
    let checked = 0;
    for (const [root, rootPitch] of Object.entries(notes))
      for (const quality of types)
        for (const bass of ["", ...Object.keys(notes)]) {
          const name = root + quality + (bass && `/${bass}`);
          const got = readChord(name);
          if (got?.root !== rootPitch || got.quality !== quality || got.bass !== (bass ? notes[bass] : rootPitch)) wrong.push(name);
          checked += 1;
        }
    expect(wrong).toEqual([]);
    expect(checked).toBe(21 * 12 * 22);
  });

  it("knows a level for every chord type the engines can write", () => {
    expect(types.filter((t) => chordLevel("F#" + t) === null)).toEqual([]);
  });

  it.each(notChords)("%j is not a chord", (name) => expect(readChord(name)).toBeNull());
});
