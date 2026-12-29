import { afterEach, expect, it, vi } from "vitest";
import { exportMidi } from "./api";

afterEach(() => vi.unstubAllGlobals());

it("sends every chord's real times and the song's length, so the MIDI file lines up with the song", async () => {
  const fetchMock = vi.fn(async (_url: string, _init: RequestInit) => new Response("", { status: 500 }));
  vi.stubGlobal("fetch", fetchMock);
  await expect(exportMidi(["G/B"], 122.1, "a.mp3", [{ chord: "G/B", start: 0.81, end: 2.97 }], 97.25)).rejects.toThrow();
  expect(JSON.parse(fetchMock.mock.calls[0][1].body as string)).toEqual({
    chordProgression: ["G/B"], bpm: 122.1, chordTimeline: [{ chord: "G/B", start: 0.81, end: 2.97 }], durationSeconds: 97.25,
  });
});
