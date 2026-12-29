/** Chord names moved here go into the analysis page's PDF and MIDI downloads, so the bass has to move too. */
import { describe, expect, it } from "vitest";
import { makeAnalysis } from "../test/fixtures";
import type { AnalysisResult } from "./api";
import { chordsInText, transposeAnalysis, transposeChord } from "./transpose";

describe("transposeChord", () => {
  it.each([["G/B", 2, "A/C#"], ["D/F#", -2, "C/E"], ["C/Bb", 2, "D/C"], ["Eb/Bb", 1, "E/B"], ["F#m7b5/A", 2, "G#m7b5/B"], ["N.C.", 3, "N.C."]])(
    "%s by %i is %s",
    (name, semitones, moved) => expect(transposeChord(name, semitones)).toBe(moved),
  );

  it.each(["G/B", "Eb/Bb", "C/Bb", "N.C."])("%s by 0 stays the same", (name) => expect(transposeChord(name, 0)).toBe(name));
});

it("the chords sent to the PDF and MIDI downloads have the moved bass", () => {
  const a = transposeAnalysis(makeAnalysis({ chordProgression: ["G/B"], chordTimeline: [{ chord: "G/B", start: 0, end: 2 }] }), 2);
  expect([a.chordProgression[0], a.chordTimeline[0].chord]).toEqual(["A/C#", "A/C#"]);
});

describe("chord names inside hint texts", () => {
  it.each([
    ["pulls into C#", 1, "pulls into D"],
    ["stands in for D7, sliding down to G", 2, "stands in for E7, sliding down to A"],
    ["feels like Am7: G in the bass", 2, "feels like Bm7: A in the bass"],
    ["lets F#m breathe, then comes back", -1, "lets Fm breathe, then comes back"],
    ["slides down into Bbmaj7 instead of F7sus4/C", 2, "slides down into Cmaj7 instead of G7sus4/D"],
    ["holds back, then comes back", 5, "holds back, then comes back"],
  ])("%s by %i", (text, by, moved) => expect(chordsInText(text, (c) => transposeChord(c, by))).toBe(moved));

  it("an idea chord's reason moves with the song", () => {
    const song = { key: "C Major", chordProgression: ["C#dim"], chordTimeline: [{ chord: "C#dim", start: 0, end: 1, added: "climbs up to D7" }] } as unknown as AnalysisResult;
    expect(transposeAnalysis(song, 2).chordTimeline[0]).toMatchObject({ chord: "D#dim", added: "climbs up to E7" });
  });
});
