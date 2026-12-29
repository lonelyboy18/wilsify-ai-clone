import { findMainLoop } from "./chordSync";
import { describe, expect, it } from "vitest";
import type { AnalysisResult, ChordSegment } from "./api";
import { viewTimeline } from "./chordViews";

/** [chord, beats, confidence] at 60 BPM, so one beat is one second. */
function song(chords: [string, number, number?][], key = "G Major"): AnalysisResult {
  let t = 0;
  const chordTimeline: ChordSegment[] = chords.map(([chord, beats, confidence = 0.8]) => ({ chord, start: t, end: (t += beats), confidence }));
  return { key, bpm: 60, beats: Array.from({ length: t + 1 }, (_, i) => i), chordTimeline, chordProgression: chords.map((c) => c[0]) } as unknown as AnalysisResult;
}
const names = (a: AnalysisResult, view: Parameters<typeof viewTimeline>[1]) => viewTimeline(a, view).map((s) => s.chord);

describe("chord views", () => {
  const jumpy = song([["F#m7", 4], ["F#m", 2], ["F#m7", 1], ["B7/F#", 0.4, 0.3], ["B7", 4], ["Esus4/B", 0.6, 0.1], ["E", 4]]);

  it("intermediate gives one name to a chord that only changed its colour", () => {
    expect(names(jumpy, "intermediate")).toEqual(["F#m7", "B7", "E"]);
  });

  it("beginner shows plain chords only", () => {
    expect(names(jumpy, "beginner")).toEqual(["F#m", "B", "E"]);
  });

  it("advanced shows everything the analysis found", () => {
    expect(viewTimeline(jumpy, "advanced")).toBe(jumpy.chordTimeline);
  });

  it("covers the same time without gaps or overlaps", () => {
    for (const view of ["beginner", "intermediate", "feel"] as const) {
      const t = viewTimeline(jumpy, view);
      expect(t[0].start).toBe(0);
      expect(t[t.length - 1].end).toBeCloseTo(16);
      t.slice(1).forEach((s, i) => expect(s.start).toBeCloseTo(t[i].end));
    }
  });

  it("keeps a real D7 that leads to G, and does not suggest it twice", () => {
    const a = song([["D", 3], ["D7", 1], ["G", 4]]);
    expect(names(a, "intermediate")).toEqual(["D", "D7", "G"]);
    expect(names(a, "feel")).toEqual(["D", "D7", "G"]);
    expect(viewTimeline(a, "feel").some((s) => s.added)).toBe(false);
  });

  it("feel slips a D7 in before G, on the last beat, marked as an idea", () => {
    const t = viewTimeline(song([["D", 4], ["G", 4]]), "feel");
    expect(t.map((s) => [s.chord, s.start, s.end, Boolean(s.added)])).toEqual([["D", 0, 3, false], ["D7", 3, 4, true], ["G", 4, 8, false]]);
  });

  it.each([
    [["G", "Em"], "G/F#"], [["C", "Am"], "C/B"], [["F", "G"], "F#dim"], [["Am", "D"], "Am7"],
  ])("feel connects %s with %s", ([from, to], idea) => {
    expect(names(song([[from, 4], [to, 2]]), "feel")).toEqual([from, idea, to]);
  });

  it("feel opens a long chord with a sus4 and comes back", () => {
    expect(names(song([["D", 8]]), "feel")).toEqual(["D", "Dsus4", "D"]);
  });

  it("feel offers the tritone substitute when the 7th is already there", () => {
    expect(names(song([["D7", 4], ["G", 2]]), "feel")).toEqual(["D7", "Ab7", "G"]);
  });

  it("never drops a chord the user corrected", () => {
    const a = song([["D", 4], ["Dsus2", 0.5, 0.1], ["G", 4]]);
    (a.chordTimeline[1] as ChordSegment & { edited?: boolean }).edited = true;
    expect(names(a, "intermediate")).toEqual(["D", "Dsus2", "G"]);
  });
});

describe("main progression with ideas for feel", () => {
  it("leaves the ideas out and still marks the whole pass", () => {
    const seg = (chord: string, start: number, added?: string) => ({ chord, start, end: start + 1, added });
    const loop = findMainLoop([seg("Em", 0), seg("Esus2", 1, "x"), seg("Em", 2), seg("G", 3), seg("Em", 4), seg("G", 5)]);
    expect(loop).toEqual({ chords: ["Em", "G"], occurrences: [0, 4], ends: [3, 5] });
  });
});
