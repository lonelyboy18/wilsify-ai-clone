/** A chord corrected while a sheet is open: the Sheet page asks, and keeps what was edited on the sheet. */
import { act, cleanup, screen, waitFor, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { getLibrary, saveChordEdits } from "../lib/library";
import { endAllJobs } from "../lib/jobs/store";
import { dropSheet, savedSheet, type KeptSheet } from "../lib/keptSheet";
import type { SheetModel } from "../lib/sheetEdit";
import { installFakeAudio } from "../test/fakeAudio";
import { installFakeIndexedDB } from "../test/fakeIndexedDB";
import { installFakeFetch } from "../test/fakeNetwork";
import { makeSession, resetFakeSupabase } from "../test/fakeSupabase";
import { audioFile, seedSong } from "../test/fixtures";
import { renderApp } from "../test/renderApp";

vi.mock("../lib/supabase", async () => (await import("../test/fakeSupabase")).fakeSupabaseModule());
vi.mock("@coderline/alphatab", () => {
  const event = { on: () => {}, off: () => {} };
  class AlphaTabApi {
    constructor() {
      return new Proxy(this, { get: (_t, key) => (key === "score" ? undefined : String(key).match(/Finished|Ready|Changed|Down|Up|Move|error/) ? event : String(key) === "scoreLoaded" ? { on: (f: (s: object) => void) => f({}), off: () => {} } : () => {}) }) as AlphaTabApi;
    }
  }
  const names = new Proxy({}, { get: (_t, key) => key });
  return { AlphaTabApi, NotationElement: names, PlayerMode: names, model: { TrackNamePolicy: names, BarNumberDisplay: names, TrackNameMode: names, TrackNameOrientation: names }, synth: { PlayerState: names } };
});

const HASH = "9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08";
const json = (body: unknown) => new Response(JSON.stringify(body), { status: 200, headers: { "Content-Type": "application/json" } });
const session = makeSession();
const page = () => within(screen.getByRole("main"));
let drawn: SheetModel[] = [];
let sent = "";

beforeEach(() => {
  resetFakeSupabase();
  installFakeAudio();
  act(() => endAllJobs());
  drawn = [];
});

/** Makes a sheet of a saved song (C G Am F, two seconds each, 120 bpm). */
async function open(reused = true) {
  const saved = seedSong(undefined, { fileHash: HASH });
  vi.spyOn(crypto.subtle, "digest").mockResolvedValue(Uint8Array.from(HASH.match(/../g)!.map((x) => parseInt(x, 16))).buffer);
  const model: SheetModel = {
    title: "Song", bpm: 120, beatsPerBar: 4, key: "C Major", notes: [{ start: 0, end: 4, midi: 64 }],
    chords: ["C", "G", "Am", "F"].map((name, i) => ({ name, start: i * 4, end: i * 4 + 4 })),
    beatTimes: Array.from({ length: 17 }, (_, i) => [i, i / 2]),
  };
  installFakeFetch({
    "/api/uploads": () => json({ uploads: [] }),
    "/api/sheet/generate": (_url, init) => ((sent = String((init!.body as FormData).get("saved_analysis"))), json({ job_id: "j1" })),
    "/api/sheet/progress/j1": () => json({ status: "completed", percent: 100, result: { title: "Song", musicxml: "<score/>", model, analysisReused: reused, engine: "wavo" } }),
    "/api/sheet/render": (_url, init) => (drawn.push(JSON.parse(String(init?.body)).model), json({ musicxml: `<score n="${drawn.length}"/>` })),
  });
  const app = await renderApp({ session, path: "/sheet" });
  await screen.findByText("Upload a song", {}, { timeout: 20_000 });
  await app.user.upload(document.querySelectorAll<HTMLInputElement>('input[type="file"]')[0], audioFile());
  await page().findByText(/Chords, beats and key/, {}, { timeout: 8000 });
  return { ...app, song: () => getLibrary().find((s) => s.id === saved.id)! };
}
const correct = (song: ReturnType<typeof getLibrary>[number], at: number, chord: string) => act(() => saveChordEdits(song.id, song.fileName, [{ op: "set", at, chord }], song.analysis));
const ask = () => page().queryByText("Chords changed. Update sheet?");
const names = (m: SheetModel | undefined) => m?.chords.map((c) => c.name).join(" ");

describe("Chords changed. Update sheet?", () => {
  it("asks, puts the corrected chord in, and can be undone", async () => {
    const { user, song } = await open();
    expect(JSON.parse(sent).chordTimeline).toHaveLength(4);
    expect(ask()).toBeNull();
    correct(song(), 2, "Em");
    expect(ask()).toBeInTheDocument();
    await user.click(page().getByRole("button", { name: "Update sheet" }));
    await waitFor(() => expect(names(drawn[drawn.length - 1])).toBe("C Em Am F"));
    expect(drawn[drawn.length - 1].notes).toEqual([{ start: 0, end: 4, midi: 64 }]);
    expect(ask()).toBeNull();
    await user.click(page().getByRole("button", { name: "Undo update" }));
    await waitFor(() => expect(names(drawn[drawn.length - 1])).toBe("C G Am F"));
    expect(ask()).toBeInTheDocument();
  }, 45_000);

  it("Not now leaves the sheet alone until the chords change again; taking the correction back ends the question", async () => {
    const { user, song } = await open();
    correct(song(), 2, "Em");
    await user.click(page().getByRole("button", { name: "Not now" }));
    expect(ask()).toBeNull();
    correct(song(), 2, "Dm");
    expect(ask()).toBeInTheDocument();
    act(() => saveChordEdits(song().id, song().fileName, [], song().analysis));
    expect(ask()).toBeNull();
  }, 45_000);

  it("the open sheet is still there after correcting the chord on another page, with its edits", async () => {
    const { user, song } = await open();
    correct(song(), 2, "Em");
    await user.click(page().getByRole("button", { name: "Update sheet" }));
    await user.click(document.querySelector('a[href="/library"]')!);
    await waitFor(() => expect(window.location.pathname).toBe("/library"));
    act(() => saveChordEdits(song().id, song().fileName, [{ op: "set", at: 2, chord: "Em" }, { op: "set", at: 6, chord: "Dm" }], song().analysis));
    await user.click(document.querySelector('a[href="/sheet"]')!);
    expect(await page().findByText("Chords changed. Update sheet?", {}, { timeout: 8000 })).toBeInTheDocument();
    await user.click(page().getByRole("button", { name: "Update sheet" }));
    await waitFor(() => expect(names(drawn[drawn.length - 1])).toBe("C Em Am Dm"));
  }, 45_000);

  it("doesn't ask when the sheet's chords didn't come from the saved song", async () => {
    const { song } = await open(false);
    correct(song(), 2, "Em");
    expect(ask()).toBeNull();
  }, 45_000);
});

/** What a refresh does: the page and everything in memory is gone, the browser's own storage stays. */
async function refresh() {
  cleanup();
  dropSheet();
  return renderApp({ session, path: "/sheet" });
}

describe("The open sheet after a refresh", () => {
  let browser: ReturnType<typeof installFakeIndexedDB>;
  beforeEach(() => void (browser = installFakeIndexedDB()));
  afterEach(() => browser.remove());
  const saved = () => (browser.rows("wilsify-sheet", "open") as { kept: KeptSheet | null }[]).map((r) => r.kept);

  it("comes back with its edits, their undo and the song it belongs to, without the song's file", async () => {
    const { user, song } = await open();
    correct(song(), 2, "Em");
    await user.click(page().getByRole("button", { name: "Update sheet" }));
    await waitFor(() => expect(names(saved()[0]?.model ?? undefined)).toBe("C Em Am F"));
    expect(saved()[0]!.sheet).toMatchObject({ title: "Song", sourceFile: undefined });
    drawn = [];
    const again = await refresh();
    expect(await page().findByText(/Chords, beats and key/, {}, { timeout: 20_000 })).toBeInTheDocument();
    await waitFor(() => expect(names(drawn[drawn.length - 1])).toBe("C Em Am F"));
    expect(ask()).toBeNull();
    await again.user.click(page().getByRole("button", { name: "Edit" }));
    await again.user.click(page().getByRole("button", { name: "Undo" }));
    await waitFor(() => expect(names(drawn[drawn.length - 1])).toBe("C G Am F"));
    expect(ask()).toBeInTheDocument();
  }, 60_000);

  it("is only for the user who made it, and is gone after signing out", async () => {
    await open();
    await waitFor(() => expect(saved()).toHaveLength(1));
    expect(await savedSheet()).not.toBeNull();
    const rows = browser.rows("wilsify-sheet", "open") as { owner: string }[];
    expect(rows[0].owner).toBe(session.user.id);
    act(() => endAllJobs());
    await waitFor(() => expect(saved()).toHaveLength(0));
    expect(await savedSheet()).toBeNull();
  }, 45_000);
});
