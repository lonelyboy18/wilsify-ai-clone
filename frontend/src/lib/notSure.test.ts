import { expect, it } from "vitest";
import type { AnalysisResult } from "./api";
import { DEFAULT_LOW_CONFIDENCE, isUncertain, lowConfidenceOf, notSure, otherChords } from "./chordSync";
import { buildSheet } from "./song/sheetData";
import { transposeAnalysis } from "./transpose";

const seg = (second: number, third: number) => ({
  chord: "D", start: 0, end: 1, confidence: 0.4, alternative: "D7", options: [{ chord: "D", percent: 40 }, { chord: "D7", percent: second }, { chord: "G", percent: third }],
});

it("names the runner-up, and a third chord only when it is close", () => {
  expect(notSure(seg(30, 20), (c) => c)).toBe("Not sure, could be D7 or G");
  expect(notSure(seg(30, 12), (c) => c)).toBe("Not sure, could be D7");
  expect(notSure(seg(12, 9), (c) => c)).toBe("Not sure, could be D7");
});

it("still works for songs saved before the three chords were kept", () => {
  expect(notSure({ chord: "D", start: 0, end: 1, alternative: "D7" }, (c) => c)).toBe("Not sure, could be D7");
  expect(otherChords({ chord: "D", start: 0, end: 1 })).toEqual([]);
});

it("the other chords move with transpose", () => {
  const moved = transposeAnalysis({ key: "D major", chordProgression: ["D"], chordTimeline: [seg(30, 20)] } as unknown as AnalysisResult, 2);
  expect(moved.chordTimeline[0].options!.map((o) => o.chord)).toEqual(["E", "E7", "A"]);
});

it("a chord below 50% gets the ?, also in songs saved with the old limit of 45%", () => {
  expect(DEFAULT_LOW_CONFIDENCE).toBe(0.5);
  for (const stored of [undefined, 0.45, 0.5]) {
    const limit = lowConfidenceOf({ lowConfidenceThreshold: stored });
    const mark = (confidence: number) => isUncertain({ chord: "D", start: 0, end: 1, confidence }, limit);
    expect([0.44, 0.47, 0.49, 0.5, 0.6].map(mark)).toEqual([true, true, true, false, false]);
  }
});

it("the chord sheet marks and counts the same chords", () => {
  const chordTimeline = [0.47, 0.5, 0.9].map((confidence, i) => ({ chord: "D", start: i, end: i + 1, confidence }));
  const song = { key: "D major", chordProgression: ["D"], chordTimeline, durationSeconds: 3, lowConfidenceThreshold: 0.45 } as unknown as AnalysisResult;
  expect(buildSheet(song, [], null)).toMatchObject({ uncertainCount: 1, lowConfidence: 0.5 });
  expect(buildSheet(song, [], null, "advanced", false).uncertainCount).toBe(0);
});
