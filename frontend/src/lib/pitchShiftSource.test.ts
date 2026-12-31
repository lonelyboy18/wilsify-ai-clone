/** A recording that has been deleted from the server is reported as that, and its error page isn't sent off to be re-pitched. */
import { afterEach, expect, it, vi } from "vitest";
import { pitchShiftAudio } from "./api";

afterEach(() => vi.unstubAllGlobals());

it("says the recording is gone", async () => {
  const fetch = vi.fn(async () => new Response('{"detail":"Not found"}', { status: 404 }));
  vi.stubGlobal("fetch", fetch);
  await expect(pitchShiftAudio("http://127.0.0.1:8000/api/audio/gone", 2)).rejects.toThrow(/recording isn't available/i);
  expect(fetch).toHaveBeenCalledTimes(1);
});
