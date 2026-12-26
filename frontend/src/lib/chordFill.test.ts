import { describe, expect, it } from "vitest";
import { chordFamily, chordFill } from "./chordSync";

describe("chordFamily", () => {
  it.each([
    ["G", "major"], ["Bb", "major"], ["G/B", "major"], ["Cmaj", "major"],
    ["Em", "minor"], ["F#m", "minor"], ["Am/C", "minor"],
    ["D7", "extra"], ["Am7", "extra"], ["Cadd9", "extra"], ["Dsus4", "extra"], ["Bdim", "extra"], ["Cmaj7", "extra"],
  ])("%s is %s", (symbol, family) => expect(chordFamily(symbol)).toBe(family));

  it("shows quick chords in amber whatever they are made of", () => {
    expect(chordFill("Em", true).bg).toBe("var(--chord-quick)");
    expect(chordFill("Em").bg).toBe("var(--chord-minor)");
  });
});
