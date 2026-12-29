// @vitest-environment jsdom
/** The PDF lead sheet: its bars match the timeline, and it can be read whatever theme the page has. */
import { afterEach, describe, expect, it } from "vitest";
import { makeAnalysis } from "../test/fixtures";
import { buildLeadSheet } from "./leadSheet";
import { NO_TRANSPOSE } from "./transpose";

const beats = Array.from({ length: 24 }, (_, i) => i * 0.5);
const song = (start: number) =>
  makeAnalysis({
    bpm: 120, beatsPerBar: 4, beats, downbeats: beats.filter((_, i) => i % 4 === 0), durationSeconds: 12,
    chordTimeline: [{ chord: "F#m", start, end: 8, confidence: 0.9 }, { chord: "G", start: 8, end: 12, confidence: 0.9 }], chordProgression: ["F#m", "G"],
  });
const sheet = (analysis = song(0), theme: "dark" | "light" = "dark") => buildLeadSheet({ analysis, shown: analysis, transpose: NO_TRANSPOSE, title: "T", theme });
const bars = (start: number) => sheet(song(start)).bars.map((b) => b.chords.map((c) => (c.noChord ? "-" : c.symbol)).join());

describe("bars", () => {
  it("before the first chord are empty instead of showing it too early", () => expect(bars(4)).toEqual(["-", "-", "F#m", "F#m", "G", "G"]));
  it("a chord that starts inside a bar stays in that bar", () => expect(bars(3)).toEqual(["-", "F#m", "F#m", "F#m", "G", "G"]));
  it("nothing changes when the song starts with a chord", () => expect(bars(0)).toEqual(["F#m", "F#m", "F#m", "F#m", "G", "G"]));
});

describe("colours", () => {
  const root = document.documentElement;
  afterEach(() => {
    root.removeAttribute("style");
    delete root.dataset.theme;
  });

  it("a dark PDF from a light page keeps light text on dark cards", () => {
    root.dataset.theme = "light";
    root.style.setProperty("--color-ns-text", "#0a1b3d");
    root.style.setProperty("--color-ns-card", "#fff");
    expect(sheet().palette).toMatchObject({ text: "#f4f6ff", card: "#0d1630", bg: "#050a18" });
  });

  it("a dark page's own colours are used, also when the build shortened them", () => {
    root.dataset.theme = "dark";
    root.style.setProperty("--color-ns-text", "#eef");
    root.style.setProperty("--color-ns-card", "#0f1a38");
    expect(sheet().palette).toMatchObject({ text: "#eeeeff", card: "#0f1a38" });
  });
});
