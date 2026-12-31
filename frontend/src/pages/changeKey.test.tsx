/** On the real Analysis page: a new key asks the server for the shortest move, and Low asks for the other one with the same chord names. */
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { screen, waitFor, within } from "@testing-library/react";
import { renderApp } from "../test/renderApp";
import { makeSession, resetFakeSupabase } from "../test/fakeSupabase";
import { installFakeAudio } from "../test/fakeAudio";
import { seedSong } from "../test/fixtures";

vi.mock("../lib/supabase", async () => (await import("../test/fakeSupabase")).fakeSupabaseModule());
const asked = vi.hoisted(() => ({ semitones: [] as number[] }));
vi.mock("../lib/api", async (original) => ({
  ...(await original<typeof import("../lib/api")>()),
  pitchShiftAudio: async (_url: string, semitones: number) => {
    asked.semitones.push(semitones);
    return new Blob(["x"], { type: "audio/mp4" });
  },
}));

beforeEach(() => {
  resetFakeSupabase();
  installFakeAudio();
  asked.semitones.length = 0;
});
afterEach(() => localStorage.clear());

const player = () => (document.getElementById("analysis-audio-player") as HTMLAudioElement).src;
const chordNames = () => screen.getAllByRole("button", { name: / · \d+:\d+/ }).map((b) => b.getAttribute("aria-label")!.split(" · ")[0]);

it("Eb to F plays a recording moved up 2; Low plays one moved down 10 with the same chords; Same octave goes back", async () => {
  seedSong("song.v2.mp3", {
    key: "Eb Major", audioUrl: "/api/audio/abc", chordProgression: ["Eb", "Bb"],
    chordTimeline: [{ chord: "Eb", start: 0, end: 4, confidence: 0.9 }, { chord: "Bb", start: 4, end: 8, confidence: 0.9 }],
  });
  const { user } = await renderApp({ session: makeSession(), path: "/analysis" });
  const keys = await screen.findByRole("combobox", { name: "Change to key" });
  const original = player();
  await user.selectOptions(keys, within(keys).getByRole("option", { name: /^F major/ }));
  await waitFor(() => expect(player()).not.toBe(original));
  const up = player();
  const names = chordNames();
  expect(names.length).toBeGreaterThan(1);
  await user.click(screen.getByRole("radio", { name: /^Low/ }));
  await waitFor(() => expect(player()).not.toBe(up));
  expect(chordNames()).toEqual(names);
  await user.click(screen.getByRole("radio", { name: /^Same octave/ }));
  await waitFor(() => expect(player()).toBe(up));
  expect(asked.semitones).toEqual([2, -10]);
}, 60_000);
