/** Beginner says which chords still need a barre, instead of calling them easy. */
import { afterEach, expect, it, vi } from "vitest";
import { screen } from "@testing-library/react";
import { renderApp } from "../../test/renderApp";
import { makeSession, resetFakeSupabase } from "../../test/fakeSupabase";
import { installFakeAudio } from "../../test/fakeAudio";
import { seedSong } from "../../test/fixtures";

vi.mock("../../lib/supabase", async () => (await import("../../test/fakeSupabase")).fakeSupabaseModule());

async function open(chords: string[]) {
  resetFakeSupabase();
  installFakeAudio();
  seedSong("song.v2.mp3", {
    key: "A Major", bpm: 60, beats: [0, 1, 2, 3, 4, 5, 6, 7, 8], durationSeconds: 8, chordProgression: chords,
    chordTimeline: chords.map((chord, i) => ({ chord, start: 4 * i, end: 4 * i + 4, confidence: 0.9 })),
  });
  const { user } = await renderApp({ session: makeSession(), path: "/analysis" });
  await user.click(await screen.findByRole("radio", { name: "Beginner" }));
  return user;
}
afterEach(() => localStorage.clear());

it("names the barre chords and doesn't count them as easy", async () => {
  const user = await open(["A", "F#m7"]);
  expect(screen.getByText(/Needs a barre: F[#♯]m\. A capo can help\./)).toBeInTheDocument();
  expect(screen.getByText("50% easy, 50% medium")).toBeInTheDocument();
  expect(screen.queryByText(/Easy chords only/)).not.toBeInTheDocument();
  await user.click(screen.getByRole("radio", { name: "Intermediate" }));
  expect(screen.queryByText(/Needs a barre/)).not.toBeInTheDocument();
}, 60_000);

it("says nothing about barres when every chord is open", async () => {
  await open(["A", "D"]);
  expect(screen.getByText("100% easy, 0% medium")).toBeInTheDocument();
  expect(screen.queryByText(/Needs a barre/)).not.toBeInTheDocument();
}, 60_000);
