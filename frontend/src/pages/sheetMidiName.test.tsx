/** The Sheet page's MIDI download is named after the song. alphaTab, which writes the file, names it "File.mid" otherwise. */
import { act, screen, waitFor } from "@testing-library/react";
import { expect, it, vi } from "vitest";
import { installFakeAudio } from "../test/fakeAudio";
import { installFakeFetch } from "../test/fakeNetwork";
import { makeSession } from "../test/fakeSupabase";
import { renderApp } from "../test/renderApp";

const tab = vi.hoisted(() => ({ score: { title: "", tracks: [] as unknown[] }, names: [] as string[], loaded: [] as (() => void)[] }));
vi.mock("../lib/supabase", async () => (await import("../test/fakeSupabase")).fakeSupabaseModule());
vi.mock("@coderline/alphatab", () => {
  const event = { on: () => {}, off: () => {} };
  class AlphaTabApi {
    constructor() {
      return new Proxy(this, {
        get: (_t, key) => {
          if (key === "score") return tab.score;
          if (key === "scoreLoaded") return { on: (f: () => void) => tab.loaded.push(f), off: () => {} };
          if (key === "downloadMidi") return () => tab.names.push(tab.score.title ? `${tab.score.title}.mid` : "File.mid"); // as alphaTab does it
          return String(key).match(/Finished|Ready|Loaded|Changed|Down|Up|Move|error/) ? event : () => {};
        },
      }) as AlphaTabApi;
    }
  }
  const names = new Proxy({}, { get: (_t, key) => key });
  return { AlphaTabApi, NotationElement: names, PlayerMode: names, model: { TrackNamePolicy: names }, synth: { PlayerState: names } };
});

it("is named after the song, and the title doesn't stay on the page", async () => {
  installFakeAudio();
  installFakeFetch();
  const { user } = await renderApp({ session: makeSession(), path: "/sheet" });
  await screen.findByText("Upload a song", {}, { timeout: 20_000 });
  const input = document.querySelectorAll<HTMLInputElement>('input[type="file"]')[1];
  await user.upload(input, new File(["<score-partwise/>"], "My song.musicxml", { type: "application/xml" }));
  await waitFor(() => expect(tab.loaded.length).toBeGreaterThan(0));
  act(() => tab.loaded[0]());
  await user.click(await screen.findByRole("button", { name: "MIDI" }));
  expect(tab.names).toEqual(["My song.mid"]);
  expect(tab.score.title).toBe("");
}, 30_000);
