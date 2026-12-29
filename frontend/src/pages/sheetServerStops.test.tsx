/** The server stops while a sheet is being made: the page says so instead of showing the same percentage for ever. */
import { screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { act } from "react";
import { setPublicConfig } from "../lib/publicMode";
import { installFakeAudio } from "../test/fakeAudio";
import { installFakeFetch } from "../test/fakeNetwork";
import { makeSession, resetFakeSupabase } from "../test/fakeSupabase";
import { audioFile } from "../test/fixtures";
import { renderApp } from "../test/renderApp";

vi.mock("../lib/supabase", async () => (await import("../test/fakeSupabase")).fakeSupabaseModule());
vi.mock("@coderline/alphatab", () => {
  const event = { on: () => {}, off: () => {} };
  class AlphaTabApi {
    constructor() {
      return new Proxy(this, { get: (_t, key) => (String(key).match(/Finished|Ready|Loaded|Changed|Down|Up|Move|error/) ? event : () => {}) }) as AlphaTabApi;
    }
  }
  const names = new Proxy({}, { get: (_t, key) => key });
  return { AlphaTabApi, NotationElement: names, PlayerMode: names, model: { TrackNamePolicy: names }, synth: { PlayerState: names } };
});

const json = (body: unknown, status = 200) => new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } });
const running = { status: "processing", stage: "guitar", percent: 35, elapsed: 7, eta_seconds: 25 };
let asked = 0;

beforeEach(() => {
  resetFakeSupabase();
  installFakeAudio();
  asked = 0;
});
afterEach(() => act(() => setPublicConfig({})));

/** Starts a sheet whose first two progress answers are fine; `after` answers the rest. */
async function start(after: () => Response) {
  installFakeFetch({ "/api/uploads": () => json({ uploads: [] }), "/api/sheet/generate": () => json({ job_id: "j1" }), "/api/sheet/progress/j1": () => (++asked <= 2 ? json(running) : after()) });
  const { user } = await renderApp({ session: makeSession(), path: "/sheet" });
  await screen.findByText("Upload a song", {}, { timeout: 20_000 });
  const tick = screen.queryByRole("checkbox", { name: /I have the right/ });
  if (tick) await user.click(tick);
  await user.upload(document.querySelectorAll<HTMLInputElement>('input[type="file"]')[0], audioFile());
  await screen.findByText("35%", {}, { timeout: 5_000 });
}

it.each([
  ["it can't be reached", () => { throw new TypeError("Failed to fetch"); }],
  ["it is back but no longer knows the job", () => json({ status: "waiting", stage: "initializing", percent: 0 })],
  ["it is back and the job is gone (public mode)", () => json({ detail: "Not found" }, 404)],
])("%s", async (_name, after) => {
  await start(after);
  await waitFor(() => expect(screen.getByRole("alert")).toHaveTextContent(/server (stopped answering|was restarted)/i), { timeout: 20_000 });
  expect(screen.queryByText("35%")).toBeNull();
}, 45_000);

it("a short break doesn't stop it", async () => {
  await start(() => { if (asked < 8) throw new TypeError("Failed to fetch"); return json({ ...running, percent: 60 }); });
  expect(await screen.findByText("60%", {}, { timeout: 8_000 })).toBeInTheDocument();
  expect(screen.queryByRole("alert")).toBeNull();
}, 45_000);

it("public mode doesn't name a splitter it isn't using", async () => {
  setPublicConfig({ publicMode: true, links: false, lyrics: false, stems: false, melodySheets: false, tabAudio: false, termsVersion: "v" });
  await start(() => json(running));
  expect(screen.getByRole("main").textContent).not.toMatch(/demucs/i);
}, 45_000);
