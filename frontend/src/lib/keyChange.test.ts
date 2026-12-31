/** Changing the key keeps the recording in the same octave area unless the user picks the other direction. */
import { describe, expect, it } from "vitest";
import { audioStep, keyMoves, moveText } from "./keyChange";

describe("keyMoves", () => {
  it.each([
    ["Eb Major", "F Major", 2, "low", -10],
    ["Eb Major", "Db Major", -2, "high", 10],
    ["C Major", "B Major", -1, "high", 11],
    ["B Minor", "C Minor", 1, "low", -11],
    ["C Major", "G Major", -5, "high", 7],
    ["C Major", "F Major", 5, "low", -7],
  ])("%s to %s: same octave is %i, %s is %i", (from, to, same, other, by) => {
    expect(keyMoves(from, to)).toEqual([{ octave: "same", semitones: same }, { octave: other, semitones: by }]);
  });

  it("Eb to A is exactly 6: up and down, and neither is the default", () => {
    expect(keyMoves("Eb Major", "A Major")).toEqual([{ octave: "up", semitones: 6 }, { octave: "down", semitones: -6 }]);
  });

  it("the same key moves nothing, however it is spelled", () => {
    expect(keyMoves("Eb Major", "D# Major")).toEqual([{ octave: "same", semitones: 0 }]);
  });

  it("never moves more than 12, and the same octave never more than 5", () => {
    const names = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"];
    for (const a of names) for (const b of names) for (const m of keyMoves(`${a} Major`, `${b} Major`)) {
      expect(Math.abs(m.semitones)).toBeLessThanOrEqual(m.octave === "same" ? 5 : 12);
    }
  });

  it("an unreadable key offers nothing", () => expect(keyMoves("??", "F Major")).toEqual([]));
});

it("says the move in words", () => {
  expect(moveText("Eb", "F", 2)).toBe("Eb to F, up 2");
  expect(moveText("Eb", "F", -10)).toBe("Eb to F, down 10");
  expect(moveText("Eb", "Eb", 0)).toBe("Eb, the original key");
});

describe("the up and down buttons", () => {
  it("go one step inside -6 to 6", () => {
    expect(audioStep(2, 1)).toBe(3);
    expect(audioStep(-5, -1)).toBe(-6);
    expect(audioStep(6, 1)).toBe(6);
    expect(audioStep(-6, -1)).toBe(-6);
  });
  it("from Low or High they still move the key by one step, but come back to the same octave", () => {
    expect(audioStep(-10, 1)).toBe(3); // F (+2) up one is Gb (+3), not -9
    expect(audioStep(-10, -1)).toBe(1);
    expect(audioStep(10, 1)).toBe(-1);
    expect(audioStep(-7, 1)).toBe(-6);
  });
});
