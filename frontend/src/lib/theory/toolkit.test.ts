import { describe, expect, it } from "vitest";
import { CIRCLE, PROGRESSIONS, chordMidis, indexAtTop, keyAt, rotationFor, keyName, parallelName, progressionChords, relativeName, signature, spell } from "./toolkit";

describe("Theory Toolkit", () => {
  it("walks the circle in both rings", () => {
    expect(CIRCLE[0]).toEqual({ major: "C", minor: "Am" });
    expect(CIRCLE[11]).toEqual({ major: "F", minor: "Dm" });
    const f = keyAt(11, "major");
    expect(keyName(f)).toBe("F major");
    expect(signature(f)).toBe("1 flat: B♭");
    expect(relativeName(f)).toBe("D minor");
    expect(parallelName(f)).toBe("F minor");
    const dm = keyAt(11, "minor");
    expect(keyName(dm)).toBe("D minor");
    expect(relativeName(dm)).toBe("F major");
    expect(signature(keyAt(0, "major"))).toBe("No sharps or flats");
  });

  it("turns the wheel the short way and reads the key at the top", () => {
    expect(indexAtTop(0)).toBe(0);
    expect(indexAtTop(30)).toBe(11); // turned right one step: F on top
    expect(indexAtTop(-44)).toBe(1); // G, rounded to the nearest slot
    expect(indexAtTop(-720 - 60)).toBe(2);
    expect(rotationFor(11, 0)).toBe(30); // F is one step away, not 330°
    expect(rotationFor(1, 700)).toBe(690); // already spun twice: stay near
    expect(indexAtTop(rotationFor(6, 123))).toBe(6);
  });

  it("spells a scale on the right staff lines", () => {
    const f = spell(keyAt(11, "major").scaleNotes, 4, true);
    expect(f.map((n) => n.midi)).toEqual([65, 67, 69, 70, 72, 74, 76, 77]);
    const bb = f[3];
    expect(bb).toMatchObject({ name: "B♭", accidental: "♭", step: 4 * 7 + 6 }); // B line, not A♯
    expect(f[4].step).toBe(5 * 7); // C5 starts the next octave
  });

  it("keeps chords in the middle of the keyboard", () => {
    expect(chordMidis(["C", "E", "G"])).toEqual([60, 64, 67]);
    expect(chordMidis(["A", "C", "E"])).toEqual([57, 60, 64]);
    expect(chordMidis(["F♯", "A", "C♯"])).toEqual([54, 57, 61]);
  });

  it("builds progressions from the key's own chords", () => {
    const c = keyAt(0, "major");
    expect(progressionChords(c, PROGRESSIONS.major[0]).map((ch) => ch.chordSymbol)).toEqual(["C", "G", "Am", "F"]);
    expect(progressionChords(c, PROGRESSIONS.major[2]).map((ch) => ch.chordSymbol)).toEqual(["Dm7", "G7", "Cmaj7"]);
    const am = keyAt(0, "minor");
    expect(progressionChords(am, PROGRESSIONS.minor[0]).map((ch) => ch.chordSymbol)).toEqual(["Am", "F", "C", "G"]);
  });
});
