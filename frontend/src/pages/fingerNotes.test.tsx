/** Fingerstyle notes: made on request, shared by the Analysis and Sheet pages, and never touching the chords. */
import { beforeEach, describe, expect, it, vi } from "vitest";
import { act, fireEvent, screen, waitFor, within } from "@testing-library/react";
import { renderApp } from "../test/renderApp";
import { makeSession, resetFakeSupabase } from "../test/fakeSupabase";
import { installFakeAudio } from "../test/fakeAudio";
import { installFakeFetch, type FetchRoute } from "../test/fakeNetwork";
import { audioFile, seedSong } from "../test/fixtures";
import { clearNotes } from "../lib/guitar/notes";
import { setPublicConfig } from "../lib/publicMode";
import { resolveLibrarySong } from "../lib/library";

vi.mock("../lib/supabase", async () => (await import("../test/fakeSupabase")).fakeSupabaseModule());
vi.mock("@coderline/alphatab", () => {
  const event = { on: () => {}, off: () => {} };
  class AlphaTabApi {
    constructor() {
      return new Proxy(this, { get: (_t, key) => (/^(score|tracks|renderer)$/.test(String(key)) ? null : /Finished|Ready|Loaded|Changed|error/.test(String(key)) ? event : () => {}) }) as AlphaTabApi;
    }
  }
  const names = new Proxy({}, { get: (_t, key) => key });
  return { AlphaTabApi, NotationElement: names, PlayerMode: names, model: { TrackNamePolicy: names }, synth: { PlayerState: names } };
});

const session = makeSession();
const LONG = 30_000;
const page = () => within(screen.getByRole("main"));
const json = (body: unknown, status = 200) => new Response(JSON.stringify(body), { status });
const note = (string: number, fret: number, t: number, open: number, more = {}) => ({
  start: t * 2, end: t * 2 + 1, t0: t, t1: t + 0.9, midi: open + fret, string, fret, velocity: 0.8, rightFinger: string > 3 ? "p" : "i", ...more,
});
const MODEL = {
  instrument: "guitar", title: "core_loop_test", bpm: 120, beatsPerBar: 4, key: "C Major", chords: [{ start: 0, end: 4, name: "C" }],
  notes: [note(5, 3, 0, 45), note(2, 1, 0, 59), note(1, 3, 2, 64), note(3, 2, 3, 55, { velocity: 0.1 })], beatTimes: [[0, 0], [16, 8]],
};
let calls: ReturnType<typeof installFakeFetch>;
let polls = 0;

function serve(result: object = {}, more: Record<string, FetchRoute> = {}) {
  polls = 0;
  calls = installFakeFetch({
    "blob:": () => ({ blob: async () => audioFile() }) as unknown as Response, // jsdom files and Node responses do not mix
    "/api/sheet/generate": () => json({ job_id: "j1" }),
    "/api/sheet/progress/j1": () =>
      ++polls < 2
        ? json({ status: "processing", stage: "notes", percent: 55 })
        : json({ status: "completed", result: { title: "core_loop_test", musicxml: "<x/>", notice: "Draft", model: MODEL, fullBand: false, ...result } }),
    "/api/sheet/render": () => json({ musicxml: "<y/>" }),
    ...more,
  });
}
const generated = () => calls.filter((c) => c.url.includes("/api/sheet/generate"));

async function openSong() {
  const saved = seedSong();
  const app = await renderApp({ session, path: `/song/${saved.id}` });
  await app.user.click(await page().findByRole("button", { name: "Analysis Overview" }));
  await page().findByRole("button", { name: "Show notes" });
  return { ...app, saved };
}
async function attach() {
  const input = [...document.querySelectorAll<HTMLInputElement>('input[type="file"]')].at(-1)!;
  fireEvent.change(input, { target: { files: [audioFile()] } });
  await waitFor(() => expect(document.querySelector("#analysis-audio-player")).not.toBeNull());
}
async function showNotes(user: Awaited<ReturnType<typeof renderApp>>["user"]) {
  await attach();
  await user.click(page().getByRole("button", { name: "Show notes" }));
  return page().findByRole("button", { name: /^C, string 5, fret 3/ }, { timeout: 8000 });
}

beforeEach(async () => {
  resetFakeSupabase();
  installFakeAudio();
  setPublicConfig({});
  await clearNotes();
  serve();
});

describe("Show notes", () => {
  it("runs only when asked, shows progress, sends the song's own chords and changes none of them", async () => {
    const { user, saved } = await openSong();
    expect(generated()).toHaveLength(0);
    const before = JSON.stringify(resolveLibrarySong(saved.id)?.analysis);
    await attach();
    await user.click(page().getByRole("button", { name: "Show notes" }));
    expect(await page().findByText(/Finding every note… 55%/)).toBeInTheDocument();
    await page().findByRole("button", { name: /^C, string 5, fret 3, at 0:00, thumb$/ }, { timeout: 8000 });
    expect(page().getByRole("button", { name: /^C, string 2, fret 1, at 0:00, melody$/ })).toBeInTheDocument();
    const [ask] = generated();
    expect(ask.url).toContain("instrument=guitar");
    expect(JSON.parse(String((ask.init!.body as FormData).get("saved_analysis"))).chordTimeline).toHaveLength(4);
    expect(JSON.stringify(resolveLibrarySong(saved.id)?.analysis)).toBe(before);
    expect(screen.queryByText(/sounds like a full band/)).toBeNull();
    expect(page().getByText(/thumb \(a guess/)).toBeInTheDocument();
  }, LONG);

  it("without the file it says what to do, and asks the server for nothing", async () => {
    const { user } = await openSong();
    await user.click(page().getByRole("button", { name: "Show notes" }));
    expect(await page().findByText(/Re-attach audio file.*then try again/)).toBeInTheDocument();
    expect(generated()).toHaveLength(0);
  }, LONG);

  it.each([
    [{ fullBand: true, singing: true }, "This sounds like a full band."],
    [{ fullBand: false, singing: true }, "Someone is singing here."],
  ])("warns when the recording is more than a guitar: %o", async (heard, text) => {
    serve(heard);
    const { user } = await openSong();
    await showNotes(user);
    expect(page().getByText(text)).toBeInTheDocument();
  }, LONG);

  it("in public mode the tick comes first", async () => {
    const { user } = await openSong();
    act(() => setPublicConfig({ publicMode: true, termsVersion: "v", links: false, lyrics: false, stems: false }));
    expect(page().getByRole("button", { name: "Show notes" })).toBeDisabled();
    await user.click(page().getAllByRole("checkbox", { name: /I have the right/ }).at(-1)!);
    expect(page().getByRole("button", { name: "Show notes" })).toBeEnabled();
    act(() => setPublicConfig({}));
  }, LONG);
});

describe("the notes on the page", () => {
  it("TAB first as one way to play it, with weak notes hidden, note names as the second choice, the plucked notes marked, and frets that follow the capo", async () => {
    const { user } = await openSong();
    const bass = await showNotes(user);
    expect(bass).toHaveTextContent(/^3$/);
    expect(page().queryByRole("button", { name: /^A, string 3/ })).toBeNull();
    expect(page().getByText(/3 notes and 1 faded \(hidden\)/)).toBeInTheDocument();
    expect(page().getByRole("button", { name: "TAB (one way to play it)" })).toHaveAttribute("aria-pressed", "true");
    await user.click(page().getByRole("button", { name: "Note names" }));
    expect(page().getByRole("button", { name: /^C, string 5, fret 3/ })).toHaveTextContent(/^C$/);
    await user.click(page().getByRole("button", { name: "TAB (one way to play it)" }));

    await user.click(page().getByRole("button", { name: "Show faded notes" }));
    expect(page().getByRole("button", { name: /^A, string 3, fret 2, at 0:03, melody, not sure$/ })).toHaveStyle({ opacity: "0.45" });

    await user.click(page().getByRole("button", { name: "Hide faded notes" }));
    expect(page().queryByRole("button", { name: /^A, string 3/ })).toBeNull();
    expect(page().getByText(/3 notes and 1 faded/)).toBeInTheDocument();

    const audio = document.querySelector("audio")!;
    act(() => {
      audio.currentTime = 2.2;
      fireEvent.timeUpdate(audio);
    });
    expect(page().getByRole("button", { name: /^G, string 1/ })).toHaveAttribute("aria-current", "true");
    expect(bass).not.toHaveAttribute("aria-current");

    for (let i = 0; i < 2; i++) await user.click(page().getByRole("button", { name: "Raise capo" }));
    expect(await page().findByRole("button", { name: /string 5, fret 1, at 0:00/ })).toBeInTheDocument();
    expect(page().getByText(/frets counted from the capo on 2/)).toBeInTheDocument();
  }, LONG);

  it("corrections are kept with the song, can be undone, and the Sheet page shows the same notes without making them again", async () => {
    const { user } = await openSong();
    await user.click(await showNotes(user));
    await user.click(page().getByRole("button", { name: "Fret up" }));
    await user.click(page().getByRole("button", { name: /^G, string 1/ }));
    await user.click(page().getByRole("button", { name: "Delete note" }));
    expect(page().queryByRole("button", { name: /^G, string 1/ })).toBeNull();
    await user.click(page().getByRole("button", { name: "Undo" }));
    expect(page().getByRole("button", { name: /^G, string 1/ })).toBeInTheDocument();
    expect(page().getByRole("button", { name: /string 5, fret 4/ })).toBeInTheDocument();

    await user.click(page().getAllByRole("link", { name: /sheet music/i })[0]);
    await user.click(await page().findByRole("button", { name: /Piano lead sheet/ }, { timeout: 15_000 }));
    await user.click(await screen.findByRole("option", { name: /Guitar notation/ }));
    await user.click(page().getByRole("button", { name: "Use my current song" }));
    expect(await page().findByText(/this song's saved notes, the same as on the Analysis page/)).toBeInTheDocument();
    expect(generated()).toHaveLength(1);
    const drawn = JSON.parse(String(calls.filter((c) => c.url.includes("/api/sheet/render")).at(-1)!.init!.body)) as { model: typeof MODEL };
    expect(drawn.model.notes.map((n) => [n.string, n.fret])).toEqual([[5, 4], [2, 1], [1, 3], [3, 2]]);
  }, LONG);

  it("tapping a number goes there; the neck shows what sounds and, faintly, what comes next", async () => {
    const { user } = await openSong();
    await showNotes(user);
    const audio = document.querySelector("audio")!;
    await user.click(page().getByRole("button", { name: /^G, string 1/ }));
    expect(audio.currentTime).toBeCloseTo(2, 1);
    expect(page().queryByRole("img", { name: /Guitar neck/ })).toBeNull();
    await user.click(page().getByRole("button", { name: "Show guitar neck" }));
    act(() => {
      audio.currentTime = 0.1;
      fireEvent.timeUpdate(audio);
    });
    expect(page().getByRole("img", { name: "Guitar neck: string 5 fret 3, string 2 fret 1" })).toBeInTheDocument();
    expect(page().getAllByTestId("neck-next")).toHaveLength(1);
    expect(page().getByTestId("play-line")).toBeInTheDocument();
  }, LONG);

  it("moves a phrase along the neck without changing its notes, with Undo, and keeps it with the song", async () => {
    const { user } = await openSong();
    await showNotes(user);
    const names = () => page().getAllByRole("button", { name: /string \d, fret/ }).map((b) => b.getAttribute("aria-label")!);
    const before = names();
    await user.click(page().getByRole("button", { name: /^C, string 5, fret 3/ }));
    await user.click(page().getByRole("button", { name: "Higher on the neck" }));
    const moved = names();
    expect(moved).not.toEqual(before);
    expect(moved.map((n) => n.split(",")[0]).sort()).toEqual(before.map((n) => n.split(",")[0]).sort());
    await user.click(page().getByRole("button", { name: "Undo" }));
    expect(names()).toEqual(before);
  }, LONG);
});
