import { describe, expect, it } from "vitest";
import { MIN_FRAMES, fitKey, heldNote, tonicPitchClass, voiceType } from "./findMyKey";

describe("Find My Key", () => {
  it("reads a held note as the median, and refuses a short or sliding one", () => {
    expect(heldNote(Array(MIN_FRAMES - 1).fill(45))).toBeNull();
    expect(heldNote([...Array(10).fill(60), ...Array(MIN_FRAMES).fill(45.3)])).toBe(45);
    const slide = Array.from({ length: MIN_FRAMES }, (_, i) => 45 + i * 0.5); // a glide over 15 semitones
    expect(heldNote(slide)).toBeNull();
  });

  it("names the closest voice type", () => {
    expect(voiceType(45, 64)).toBe("Bass"); // A2–E4, centre 54.5
    expect(voiceType(48, 72)).toBe("Tenor");
    expect(voiceType(60, 84)).toBe("Soprano");
  });

  it("reads the tonic of any key spelling", () => {
    expect(tonicPitchClass("G# Minor")).toBe(8);
    expect(tonicPitchClass("Bb Major")).toBe(10);
    expect(tonicPitchClass("C")).toBe(0);
    expect(tonicPitchClass("?")).toBeNull();
  });

  it("moves the song so its tonic octave sits in the middle of the range", () => {
    // Tenor C3–C5: ideal tonic = 60 − 6 = 54 (F#). A song in G moves down 1 to F#.
    expect(fitKey("G Major", 48, 72)).toMatchObject({ shift: -1, lowNote: "C3", highNote: "C5", voice: "Tenor", narrow: false });
    // A2–E4 (ideal tonic 48.5, between C and C#): C (+5) and Db (−6) fit equally, so take the smaller move.
    expect(fitKey("G Major", 45, 64)?.shift).toBe(5);
    // Already centred: no change.
    expect(fitKey("F# Minor", 48, 72)?.shift).toBe(0);
    // The shift always takes the shorter way round (−6…+5).
    for (const key of ["C", "C#", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"]) {
      const s = fitKey(`${key} Major`, 50, 70)!.shift;
      expect(s).toBeGreaterThanOrEqual(-6);
      expect(s).toBeLessThanOrEqual(5);
    }
  });

  it("flags a range under an octave and rejects nonsense", () => {
    expect(fitKey("C Major", 55, 62)?.narrow).toBe(true);
    expect(fitKey("C Major", 60, 60)).toBeNull();
    expect(fitKey("??", 48, 72)).toBeNull();
  });
});
