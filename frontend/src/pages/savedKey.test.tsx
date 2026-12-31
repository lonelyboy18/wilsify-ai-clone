/** A saved song remembers how far its recording was moved, and gets it back only when the recording is really there. */
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { screen, waitFor, within } from "@testing-library/react";
import { renderApp } from "../test/renderApp";
import { makeSession, resetFakeSupabase } from "../test/fakeSupabase";
import { installFakeAudio } from "../test/fakeAudio";
import { audioFile, makeAnalysis, seedSong } from "../test/fixtures";
import { getSavedById, saveToLibrary, updateLibrarySongState } from "../lib/library";

vi.mock("../lib/supabase", async () => (await import("../test/fakeSupabase")).fakeSupabaseModule());
const server = vi.hoisted(() => ({ asked: [] as number[], fail: null as string | null, wait: null as Promise<void> | null }));
vi.mock("../lib/api", async (original) => ({
  ...(await original<typeof import("../lib/api")>()),
  pitchShiftAudio: async (_url: string, semitones: number) => {
    server.asked.push(semitones);
    await server.wait;
    if (server.fail) throw new Error(server.fail);
    return new Blob(["x"], { type: "audio/mp4" });
  },
}));

beforeEach(() => {
  resetFakeSupabase();
  installFakeAudio();
  server.asked.length = 0;
  server.fail = null;
  server.wait = null;
});
afterEach(() => localStorage.clear());

const song = (audioUrl?: string) =>
  seedSong("song.mp3", {
    key: "Eb Major", ...(audioUrl ? { audioUrl } : {}), chordProgression: ["Eb", "Bb"],
    chordTimeline: [{ chord: "Eb", start: 0, end: 4, confidence: 0.9 }, { chord: "Bb", start: 4, end: 8, confidence: 0.9 }],
  });
const open = () => renderApp({ session: makeSession(), path: "/analysis" });
const player = () => (document.getElementById("analysis-audio-player") as HTMLAudioElement).src;
const names = () => screen.getAllByRole("button", { name: / · \d+:\d+/ }).map((b) => b.getAttribute("aria-label")!.split(" · ")[0]);
const keys = () => screen.findByRole("combobox", { name: "Change to key" });
const moved = (by: string) => waitFor(() => expect(screen.getByLabelText(`audio and chords transpose: ${by}`)).toBeInTheDocument());

it("keeps Low with the song and brings back the recording and the chords together", async () => {
  const saved = song("/api/audio/abc");
  const first = await open();
  await first.user.selectOptions(await keys(), within(await keys()).getByRole("option", { name: /^F major/ }));
  await waitFor(() => expect(getSavedById(saved.id)!.audioShift).toBe(2));
  await first.user.click(screen.getByRole("radio", { name: /^Low/ }));
  await waitFor(() => expect(getSavedById(saved.id)!.audioShift).toBe(-10));
  const chords = names();
  first.unmount();

  server.asked.length = 0;
  await open();
  await waitFor(() => expect(player()).toContain("blob:"));
  await moved("−10");
  expect(server.asked).toEqual([-10]);
  expect(names()).toEqual(chords);
  expect(screen.getByRole("radio", { name: /^Low/ })).toBeChecked();
  expect(screen.queryByTestId("saved-key-notice")).toBeNull();
}, 60_000);

it("without the recording: says so, and shows the chords of the original key", async () => {
  const saved = song();
  updateLibrarySongState(saved.id, { audioShift: 2 });
  await open();
  const notice = await screen.findByTestId("saved-key-notice");
  expect(notice).toHaveTextContent(/recording isn't available/i);
  expect(notice).toHaveTextContent(/F Major/i);
  expect(names()[0]).toMatch(/^(D#|E♭|D♯|Eb)$/);
  expect(server.asked).toEqual([]);
  expect(getSavedById(saved.id)!.audioShift).toBe(2);
}, 60_000);

it("when the recording can't be moved: gives the reason, keeps the original chords and doesn't forget the saved key", async () => {
  const saved = song("/api/audio/gone");
  updateLibrarySongState(saved.id, { audioShift: 2 });
  server.fail = "This song's recording isn't on the server any more.";
  await open();
  await waitFor(async () => expect(await screen.findByTestId("saved-key-notice")).toHaveTextContent(server.fail!));
  await moved("0");
  expect(names()[0]).toMatch(/^(D#|E♭|D♯|Eb)$/);
  expect(getSavedById(saved.id)!.audioShift).toBe(2);
}, 60_000);

it("keeping the original key forgets the saved one", async () => {
  const saved = song();
  updateLibrarySongState(saved.id, { audioShift: 2 });
  const { user } = await open();
  await user.click(await screen.findByRole("button", { name: "Keep the original key" }));
  expect(screen.queryByTestId("saved-key-notice")).toBeNull();
  expect(getSavedById(saved.id)!.audioShift).toBe(0);
}, 60_000);

it("choosing another key for the chords, without the recording, replaces the saved one", async () => {
  const saved = song();
  updateLibrarySongState(saved.id, { audioShift: 2 });
  const { user } = await open();
  await user.click(await screen.findByRole("button", { name: "Raise chords-only transpose" }));
  expect(getSavedById(saved.id)).toMatchObject({ transpose: 1, audioShift: 0 });
}, 60_000);

it("changing the capo while the saved key is on its way doesn't cancel it", async () => {
  const saved = song("/api/audio/abc");
  updateLibrarySongState(saved.id, { audioShift: 2 });
  let ready = () => {};
  server.wait = new Promise((done) => (ready = done));
  const { user } = await open();
  await keys();
  expect(screen.getByTestId("saved-key-notice")).toHaveTextContent(/moving it again/i);
  await user.click(screen.getByRole("button", { name: "Raise capo" }));
  expect(names()[0]).toBe("D");
  ready();
  await moved("+2");
  await waitFor(() => expect(player()).toContain("blob:"));
  expect(names()[0]).toBe("E");
  expect(server.asked).toEqual([2]);
  expect(getSavedById(saved.id)).toMatchObject({ capo: 1, audioShift: 2 });
}, 60_000);

it("an older saved song, or one with a broken value, opens as before", async () => {
  const saved = song("/api/audio/abc");
  updateLibrarySongState(saved.id, { transpose: 1, capo: 0 });
  expect(getSavedById(saved.id)).not.toHaveProperty("audioShift");
  const first = await open();
  await keys();
  await moved("0");
  expect(server.asked).toEqual([]);
  first.unmount();
  const all = JSON.parse(localStorage.getItem("wilsify_library_v1")!);
  localStorage.setItem("wilsify_library_v1", JSON.stringify(all.map((s: object) => ({ ...s, audioShift: "up" }))));
  expect(getSavedById(saved.id)).not.toHaveProperty("audioShift");
}, 60_000);

it("is checked and kept by the Library like the other settings", () => {
  const saved = saveToLibrary("x.mp3", makeAnalysis(), { audioShift: -10 });
  expect(getSavedById(saved.id)!.audioShift).toBe(-10);
  expect(saveToLibrary("x.mp3", makeAnalysis()).audioShift).toBe(-10);
  expect(() => updateLibrarySongState(saved.id, { audioShift: 13 })).toThrow(RangeError);
});

it("uses the recording when it is added again", async () => {
  const saved = song();
  updateLibrarySongState(saved.id, { audioShift: 2 });
  const { user } = await open();
  await screen.findByTestId("saved-key-notice");
  const input = [...document.querySelectorAll<HTMLInputElement>('input[type="file"]')].find((i) => i.accept === "audio/*,video/*")!;
  await user.upload(input, audioFile("song.mp3"));
  await moved("+2");
  expect(server.asked).toEqual([2]);
}, 60_000);
