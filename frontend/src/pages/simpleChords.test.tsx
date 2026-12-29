/** "Simple chord names": G7/D reads as a big G7 with "D in the bass". Display only: the data and every export keep G7/D. */
import { beforeEach, describe, expect, it, vi } from "vitest";
import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { renderApp } from "../test/renderApp";
import { makeSession, resetFakeSupabase } from "../test/fakeSupabase";
import { installFakeAudio } from "../test/fakeAudio";
import { installFakeFetch } from "../test/fakeNetwork";
import { makeAnalysis, seedSong } from "../test/fixtures";
import { LiveChordSync } from "../components/analysis/LiveChordSync";
import { InstrumentVoicings } from "../components/analysis/InstrumentVoicings";
import { SettingsProvider } from "../lib/settings/SettingsProvider";
import { DEFAULT_SETTINGS } from "../lib/settings/model";
import { chordText, sameLookRuns, splitBass, withHeardBass } from "../lib/simpleChords";
import { applyChordView } from "../lib/chordViews";
import { transposeAnalysis } from "../lib/transpose";
import { resolveLibrarySong } from "../lib/library";
import type { AnalysisResult } from "../lib/api";

vi.mock("../lib/supabase", async () => (await import("../test/fakeSupabase")).fakeSupabaseModule());

const session = makeSession();
const LONG = 20_000;
const timeline = [
  { chord: "C", start: 0, end: 2, confidence: 0.9 },
  { chord: "G7", start: 2, end: 4, confidence: 0.9 },
  { chord: "G7/D", start: 4, end: 6, confidence: 0.3, alternative: "D7" },
  { chord: "Am", start: 6, end: 8, confidence: 0.9 },
];
const song = (over: Partial<AnalysisResult> = {}) =>
  makeAnalysis({ analysisVersion: 3, chordTimeline: timeline, chordProgression: timeline.map((c) => c.chord), durationSeconds: 8, ...over });
const page = () => within(screen.getByRole("main"));

function choose({ simple = true, view = "intermediate" as "beginner" | "intermediate" | "advanced" } = {}) {
  const s = { ...DEFAULT_SETTINGS, display: { ...DEFAULT_SETTINGS.display, simpleChordNames: simple }, practice: { ...DEFAULT_SETTINGS.practice, chordView: view } };
  localStorage.setItem(SETTINGS_KEY, JSON.stringify(s));
}
const SETTINGS_KEY = "wilsify_settings_v1";

function player(analysis = song()) {
  render(
    <SettingsProvider>
      <LiveChordSync analysis={analysis} audioUrl="blob:song" selectedChord={null} onActiveChordChange={() => {}} onSelectChord={() => {}} />
    </SettingsProvider>,
  );
  const audio = document.querySelector("audio")!;
  return (t: number) => act(() => {
    audio.currentTime = t;
    fireEvent.timeUpdate(audio);
  });
}
const big = () => document.querySelector("[aria-live=polite]")!;
const blocks = () => screen.getAllByRole("button", { name: /· \d:\d\d–/ });

beforeEach(() => {
  resetFakeSupabase();
  installFakeAudio();
  installFakeFetch();
});

it("splits only a real slash bass, and moves both parts when the song is transposed", () => {
  expect(splitBass("G7/D")).toEqual({ name: "G7", bass: "D" });
  expect(splitBass("C#m7/G#")).toEqual({ name: "C#m7", bass: "G#" });
  expect(splitBass("Am")).toEqual({ name: "Am", bass: null });
  const up = transposeAnalysis(song(), 2);
  expect(chordText(up.chordTimeline[2].chord, true)).toBe("A7, E in the bass");
});

it("joins chords only when they look the same, touch, and are both heard", () => {
  const seg = (chord: string, start: number, end: number, added?: string) => ({ chord, start, end, added });
  expect(sameLookRuns([seg("G7", 0, 1), seg("G7/D", 1, 2), seg("G", 2, 3), seg("G", 5, 6), seg("G/B", 6, 7, "idea")], true)).toEqual([0, 0, 2, 3, 4]);
  expect(sameLookRuns([seg("G7", 0, 1), seg("G7/D", 1, 2)], false)).toEqual([0, 1]);
});

describe("big chord and timeline", () => {
  it("is on by default: G7 stays put while only its bass text changes, and both keep their times", () => {
    const at = player();
    at(3);
    expect(big()).toHaveTextContent(/^G7/);
    expect(big()).not.toHaveTextContent("in the bass");
    expect(screen.getByRole("button", { name: /^Next chord Am, play from 0:06/ })).toBeInTheDocument();
    at(5);
    expect(big()).toHaveTextContent("G7D in the bass");
    expect(big()).toHaveTextContent("Not sure, could be D7");
    expect(screen.getByRole("button", { name: /^Next chord Am/ })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /^Previous chord C,/ })).toBeInTheDocument();

    expect(blocks()).toHaveLength(4);
    const [, first, second] = blocks();
    expect(first).toHaveTextContent("G7");
    expect(second).not.toHaveTextContent("G7");
    expect(second).toHaveAccessibleName(/^G7, D in the bass · 0:04–0:06/);
    expect(second.style.background).toBe(first.style.background);
    expect(parseFloat(first.style.left) + parseFloat(first.style.width)).toBeCloseTo(parseFloat(second.style.left)); // no gap
    expect(second).toHaveAttribute("aria-current", "true"); // the bass change keeps its own time
    expect([first, second].map((b) => b.style.boxShadow)).toEqual(["", ""]); // one frame around both instead
    expect(screen.getByText("3 chord changes")).toBeInTheDocument();
  });

  it.each([
    ["the setting is off", { simple: false }],
    ["the level is Advanced", { view: "advanced" as const }],
  ])("shows G7/D in full when %s", (_name, how) => {
    choose(how);
    const at = player();
    at(5);
    expect(big()).toHaveTextContent(/^G7\/D/);
    expect(document.body).not.toHaveTextContent("in the bass");
    expect(screen.getByText("4 chord changes")).toBeInTheDocument();
    expect(blocks()[2]).toHaveTextContent("G7/D");
    expect(blocks()[2]).toHaveAttribute("aria-current", "true");
    expect(screen.getByRole("button", { name: /^Previous chord G7,/ })).toBeInTheDocument();
  });
});

it("chord cards: one card for G7 and G7/D, whose shape is the G7 shape", () => {
  const cards = (chords: string[], playing: string | null) =>
    render(
      <SettingsProvider>
        <InstrumentVoicings chords={chords} songKey="C Major" playingChord={playing} selectedChord={null} onSelectChord={() => {}} />
      </SettingsProvider>,
    );
  const both = cards(["G7", "G7/D"], "G7/D");
  expect(screen.getByText("1 / 1")).toBeInTheDocument();
  expect(screen.getAllByText("D in the bass")).toHaveLength(2);
  const shape = both.container.querySelector("svg[role=img], .grid svg")?.outerHTML;
  const shapes = [...both.container.querySelectorAll("svg")].map((s) => s.outerHTML).join();
  both.unmount();
  const plain = cards(["G7"], "G7");
  expect(shape).toBeTruthy();
  expect([...plain.container.querySelectorAll("svg")].map((s) => s.outerHTML).join()).toBe(shapes);
  plain.unmount();
  choose({ simple: false });
  cards(["G7", "G7/D"], "G7/D");
  expect(screen.getByText("2 / 2")).toBeInTheDocument();
  expect(screen.getAllByText("G7/D").length).toBeGreaterThan(0);
});

it("practice page: one card per look, each part still its own button; saved data keeps G7/D", async () => {
  const saved = seedSong(undefined, song());
  const { user } = await renderApp({ session, path: `/song/${saved.id}` });
  await user.click(await page().findByRole("button", { name: "Practice This Song" }));
  const part = await page().findByRole("button", { name: /^Chord G7, D in the bass at position 3/ });
  const first = page().getByRole("button", { name: /^Chord G7 at position 2/ });
  expect(part.parentElement).toBe(first.parentElement);
  expect(part).toHaveTextContent(/^D in the bass$/);
  await user.click(part);
  await waitFor(() => expect(page().getByText("Current: G7, D in the bass")).toBeInTheDocument());
  expect(resolveLibrarySong(saved.id)?.analysis.chordTimeline[2].chord).toBe("G7/D");
}, LONG);

describe("only the screen changes", () => {
  async function exported(setting: Parameters<typeof choose>[0]) {
    choose(setting);
    const saved = seedSong(undefined, song());
    let body = "";
    installFakeFetch({
      "/api/export/midi": (_u, init) => ((body += String(init?.body)), new Response("m")),
      "/api/export/pdf": (_u, init) => ((body += String(init?.body).replace(/"generatedOn":"[^"]*"/, "")), new Response("p")),
    });
    const app = await renderApp({ session, path: `/song/${saved.id}` });
    await app.user.click(await page().findByRole("button", { name: "Analysis Overview" }));
    await app.user.click(await page().findByRole("button", { name: /Download Standard MIDI/ }));
    await waitFor(() => expect(body).toContain("chordTimeline"));
    const half = body.length;
    await app.user.click(await page().findByRole("button", { name: /Download Chord Chart PDF/ }));
    await waitFor(() => expect(body.length).toBeGreaterThan(half));
    expect(resolveLibrarySong(saved.id)?.analysis.chordTimeline[2].chord).toBe("G7/D");
    app.unmount();
    return body;
  }

  it("MIDI and PDF are the same with the setting on and off, and the full chord is in them in Advanced", async () => {
    expect(await exported({ simple: true })).toBe(await exported({ simple: false }));
    const full = await exported({ simple: true, view: "advanced" });
    expect(full.match(/G7\/D/g)!.length).toBeGreaterThan(1);
    expect(await exported({ simple: false, view: "advanced" })).toBe(full);
  }, 60_000);

  it("the bass is put back only for the screen, only where it was heard, and quick ones are left out", () => {
    const heard = song({ bpm: 60, chordTimeline: [
      { chord: "C", start: 0, end: 4 }, { chord: "C/E", start: 4, end: 8 }, { chord: "G7", start: 8, end: 12 }, { chord: "G7/B", start: 12, end: 12.5 }, { chord: "Am/G", start: 12.5, end: 16 },
    ] });
    const level = applyChordView(heard, "intermediate");
    expect(level.chordProgression).toEqual(["C", "G7", "Am"]);
    expect(withHeardBass(level, heard).chordTimeline.map((c) => [c.chord, c.start, c.end])).toEqual([["C", 0, 4], ["C/E", 4, 8], ["G7", 8, 12.5], ["Am/G", 12.5, 16]]);
    expect(withHeardBass(heard, heard)).toBe(heard);
  });
});

it("correcting the tempo in Practice keeps every chord that was heard, whatever the level", async () => {
  choose({ view: "beginner" });
  const saved = seedSong(undefined, song({ bpm: 100 }));
  const { user } = await renderApp({ session, path: `/song/${saved.id}` });
  await user.click(await page().findByRole("button", { name: "Practice This Song" }));
  await user.click((await page().findAllByRole("button", { name: /½|half/i }))[0]);
  await waitFor(() => expect(resolveLibrarySong(saved.id)?.analysis.bpm).toBe(50));
  expect(resolveLibrarySong(saved.id)?.analysis.chordTimeline.map((c) => c.chord)).toEqual(["C", "G7", "G7/D", "Am"]);
}, LONG);
