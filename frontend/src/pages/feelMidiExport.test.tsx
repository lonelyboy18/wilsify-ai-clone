/** The MIDI download plays what was heard. Idea chords ("+" in Feel) only go in when the user asks for them. */
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { screen } from "@testing-library/react";
import { renderApp } from "../test/renderApp";
import { makeSession, resetFakeSupabase } from "../test/fakeSupabase";
import { installFakeAudio } from "../test/fakeAudio";
import { seedSong } from "../test/fixtures";

vi.mock("../lib/supabase", async () => (await import("../test/fakeSupabase")).fakeSupabaseModule());

const midi = vi.hoisted(() => ({ calls: [] as unknown[][] }));
vi.mock("../lib/api", async (original) => ({
  ...(await original<typeof import("../lib/api")>()),
  exportMidi: async (...args: unknown[]) => void midi.calls.push(args),
}));

const IDEAS = /Include idea chords/;
const sent = () => {
  const [progression, , name, timeline] = midi.calls.at(-1) as [string[], number, string, { chord: string; start: number; end: number }[]];
  return { progression, name, timeline: timeline.map((c) => [c.chord, c.start, c.end]) };
};

async function open(view: string) {
  seedSong("song.v2.mp3", {
    bpm: 60, beats: [0, 1, 2, 3, 4, 5, 6, 7, 8], durationSeconds: 8, chordProgression: ["D", "G"],
    chordTimeline: [{ chord: "D", start: 0, end: 4, confidence: 0.9 }, { chord: "G", start: 4, end: 8, confidence: 0.9 }],
  });
  const { user } = await renderApp({ session: makeSession(), path: "/analysis" });
  await user.click(await screen.findByRole("radio", { name: view }));
  return { user, download: () => user.click(screen.getByRole("button", { name: /Download Standard MIDI/ })) };
}

beforeEach(() => {
  resetFakeSupabase();
  installFakeAudio();
  midi.calls.length = 0;
});
afterEach(() => localStorage.clear());

it("leaves idea chords out by default, and the chord before one keeps its full time", async () => {
  const { download } = await open("Feel");
  expect(screen.getByRole("checkbox", { name: IDEAS })).not.toBeChecked();
  await download();
  expect(sent().timeline).toEqual([["D", 0, 4], ["G", 4, 8]]);
  expect(sent().progression).toEqual(["D", "G"]);
  expect(sent().name).not.toMatch(/ideas/);
}, 60_000);

it("adds them when asked, and says so in the option and the file name", async () => {
  const { user, download } = await open("Feel");
  const box = screen.getByRole("checkbox", { name: IDEAS });
  expect(box).toHaveAccessibleName("Include idea chords (suggestions, not heard in the song)");
  await user.click(box);
  await download();
  expect(sent().timeline).toEqual([["D", 0, 3], ["D7", 3, 4], ["G", 4, 8]]);
  expect(sent().name).toBe("song.v2 with ideas.mid");
}, 60_000);

it.each(["Beginner", "Intermediate", "Advanced"])("the option isn't there in %s", async (view) => {
  const { download } = await open(view);
  expect(screen.queryByRole("checkbox", { name: IDEAS })).not.toBeInTheDocument();
  await download();
  expect(sent().timeline).toEqual([["D", 0, 4], ["G", 4, 8]]);
}, 60_000);

it("a ticked box does nothing after leaving Feel", async () => {
  const { user, download } = await open("Feel");
  await user.click(screen.getByRole("checkbox", { name: IDEAS }));
  await user.click(screen.getByRole("radio", { name: "Advanced" }));
  await download();
  expect(sent().timeline).toEqual([["D", 0, 4], ["G", 4, 8]]);
  expect(sent().name).not.toMatch(/ideas/);
}, 60_000);
