/** Keyboard, organ and synthesizer follow a key change on the Analysis page like the piano; every other instrument plays its own shape. */
import { describe, expect, it } from "vitest";
import { parseChordSymbol } from "../chordTheory";
import { chordInstruments, findDefinition } from "../instruments/definitions";
import { pianoNotes } from "../playChord";
import { transposeChord } from "../transpose";
import { buildChordModel, modelMidi, type ChordModel } from "./model";
import { keyChangeMidi } from "./play";

const ROOTS = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];
const model = (id: string, name: string) => buildChordModel(parseChordSymbol(name), findDefinition(id)!, { inversion: 0 }) as ChordModel;
/** How far each note of each chord moved, compared with what is played without a key change. */
function moves(id: string, song: string[], shift: number): number[] {
  const moved = song.map((c) => transposeChord(c, shift));
  const parsed = moved.map(parseChordSymbol);
  return [...new Set(song.flatMap((c, i) => {
    const now = keyChangeMidi(model(id, moved[i]), shift, parsed);
    return now.map((m, j) => m - modelMidi(model(id, c))[j]);
  }))];
}

describe.each(["keyboard", "organ", "synthesizer"])("%s", (id) => {
  it("sounds exactly as before when the key hasn't changed", () => {
    for (const root of ROOTS) for (const type of ["", "m", "7", "maj9", `/${root}`, "/E", "/D"]) {
      const m = model(id, root + type);
      expect(keyChangeMidi(m, 0, [m.chord])).toEqual(modelMidi(m));
    }
  });

  it("none of the 720 moves is off, and Bb to C goes up 2", () => {
    expect(moves(id, ["Bb"], 2)).toEqual([2]);
    let off = 0;
    for (const type of ["", "m", "7", "maj7", "m7"]) for (const root of ROOTS) for (let s = -6; s <= 6; s++) {
      if (s && moves(id, [root + type], s).some((m) => m !== s)) off++;
    }
    expect(off).toBe(0);
  });

  it("chords over another bass note move as one: the bass too, whether it is in the chord or not", () => {
    for (const chord of ["Bb/D", "Bb/F", "C/D", "F/G", "Am7/D", "B/F#"]) for (let s = -6; s <= 6; s++) if (s) {
      expect(moves(id, [chord], s), `${chord} ${s}`).toEqual([s]);
    }
  });

  it("the whole song stays together, in the same octave as the piano, and on the keys", () => {
    for (const song of [["Bb", "C/E", "F/G", "Gm"], ["B/F#", "E", "F#7", "G#m7"], ["C", "B9", "Am7/D"]]) for (let s = -23; s <= 23; s++) if (s) {
      const by = moves(id, song, s);
      expect(by, `${song} ${s}`).toHaveLength(1);
      const names = song.map((c) => parseChordSymbol(transposeChord(c, s)));
      expect(by[0]).toBe(pianoNotes(names[0], s, names)[0] - pianoNotes(parseChordSymbol(song[0]))[0]);
      const all = names.flatMap((_, i) => keyChangeMidi(model(id, transposeChord(song[i], s)), s, names));
      expect(Math.min(...all)).toBeGreaterThanOrEqual(36); // C2, the lowest key of the smallest of them
      expect(Math.max(...all)).toBeLessThanOrEqual(97);
    }
  });
});

it("every other instrument plays exactly the shape on the screen, whatever the key change", () => {
  for (const def of chordInstruments()) {
    if (["keyboard", "organ", "synthesizer"].includes(def.id)) continue;
    const m = buildChordModel(parseChordSymbol("C"), def, { inversion: 0 });
    if (!m) continue;
    expect(keyChangeMidi(m, 2, [m.chord]), def.id).toEqual(modelMidi(m));
  }
});
