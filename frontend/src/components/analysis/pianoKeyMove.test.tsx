/** "Hear chord" on the Analysis page: the piano and the other keys follow the key change; string instruments play the shape on the screen. */
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { screen, waitFor, within } from "@testing-library/react";
import { renderApp } from "../../test/renderApp";
import { makeSession, resetFakeSupabase } from "../../test/fakeSupabase";
import { installFakeAudio } from "../../test/fakeAudio";
import { seedSong } from "../../test/fixtures";
import { getGuitarVoicings, getUkuleleShape, parseChordSymbol } from "../../lib/chordTheory";
import { buildChordModel, modelMidi } from "../../lib/chords/model";
import { findDefinition } from "../../lib/instruments/definitions";

vi.mock("../../lib/supabase", async () => (await import("../../test/fakeSupabase")).fakeSupabaseModule());
const heard = vi.hoisted(() => ({ piano: [] as number[][], strum: [] as unknown[], sampled: [] as [string, number[]][] }));
vi.mock("../../lib/audio", async (original) => {
  const real = await original<typeof import("../../lib/audio")>();
  real.audioEngine.playChord = ((o: { frets: unknown }) => heard.strum.push(o.frets)) as never;
  return { ...real, playSynth: async (_v: string, notes: number[]) => (heard.piano.push(notes), { ok: true }) };
});
vi.mock("../../lib/audio/soundfontPlayer", async (original) => ({
  ...(await original<typeof import("../../lib/audio/soundfontPlayer")>()),
  playSampledChord: async (id: string, notes: number[]) => heard.sampled.push([id, notes]) > 0,
}));
vi.mock("../../lib/api", async (original) => ({
  ...(await original<typeof import("../../lib/api")>()),
  pitchShiftAudio: async () => new Blob(["x"], { type: "audio/mp4" }),
}));

beforeEach(() => { resetFakeSupabase(); installFakeAudio(); heard.piano.length = 0; heard.strum.length = 0; heard.sampled.length = 0; });
afterEach(() => localStorage.clear());

async function open(instrument: string, capo = 0, root = "Bb", to = "C") {
  localStorage.clear();
  seedSong("a.mp3", {
    key: `${root} Major`, audioUrl: "/api/audio/abc", chordProgression: [root], chordTimeline: [{ chord: root, start: 0, end: 4, confidence: 0.9 }],
    ...(capo ? { capo: { detected: true, fret: capo, confidence: 0.9 } as never } : {}),
  });
  const { user } = await renderApp({ session: makeSession(), path: "/analysis" });
  const keys = await screen.findByRole("combobox", { name: "Change to key" });
  if (instrument !== "Guitar") {
    await user.click(screen.getByRole("button", { name: /^Instrument/ }));
    await user.click((await screen.findAllByRole("radio", { name: new RegExp(`^${instrument}`) }))[0]);
  }
  const hear = () => user.click(screen.getByRole("button", { name: /^Hear/ }));
  const change = async () => {
    await user.selectOptions(keys, within(keys).getByRole("option", { name: new RegExp(`^${to} major`) }));
    await waitFor(() => expect(screen.getByLabelText("audio and chords transpose: +2")).toBeInTheDocument());
    await waitFor(() => expect((document.getElementById("analysis-audio-player") as HTMLAudioElement).src).toContain("blob:"));
  };
  return { hear, change };
}

it("piano: Bb to C is 2 higher", async () => {
  const { hear, change } = await open("Piano");
  await hear();
  await change();
  await hear();
  expect(heard.piano[0]).toEqual([70, 74, 77]);
  expect(heard.piano[1]).toEqual([72, 76, 79]);
}, 60_000);

it("piano with a capo: as before without a key change, 2 higher with one", async () => {
  const { hear, change } = await open("Piano", 1, "C", "D");
  await hear();
  await change();
  await hear();
  expect(heard.piano).toEqual([[71, 75, 78], [73, 77, 80]]);
}, 60_000);

it("guitar and ukulele play the shape on the screen", async () => {
  const c = parseChordSymbol("C");
  const guitar = await open("Guitar");
  await guitar.change();
  await guitar.hear();
  expect(heard.strum).toEqual([getGuitarVoicings(c)[0].frets]);
  document.body.innerHTML = "";
  const ukulele = await open("Ukulele");
  await ukulele.change();
  await ukulele.hear();
  expect(heard.strum[1]).toEqual(getUkuleleShape(c));
  expect(heard.piano).toEqual([]);
}, 60_000);

it.each([["Keyboard", "keyboard"], ["Organ", "organ"], ["Synthesizer", "synthesizer"]])("%s: Bb to C is 2 higher", async (name, id) => {
  const { hear, change } = await open(name);
  await hear();
  await change();
  await hear();
  expect(heard.sampled).toEqual([[id, [70, 74, 77]], [id, [72, 76, 79]]]);
}, 60_000);

it("mandolin plays the shape on the screen", async () => {
  const { hear, change } = await open("Mandolin");
  await change();
  await hear();
  const c = buildChordModel(parseChordSymbol("C"), findDefinition("mandolin")!, { inversion: 0 })!;
  expect(heard.sampled).toEqual([["mandolin", modelMidi(c)]]);
}, 60_000);
