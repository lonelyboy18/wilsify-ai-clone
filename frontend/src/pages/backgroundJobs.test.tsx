/** Songs go on being analysed whatever page is open, one after the other, through refreshes, and end up in the Library once. */
import { act } from "react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { screen, waitFor, within } from "@testing-library/react";
import { renderApp } from "../test/renderApp";
import { makeSession, resetFakeSupabase } from "../test/fakeSupabase";
import { installFakeAudio } from "../test/fakeAudio";
import { installFakeFetch, installFakeXhr, xhrBehaviour } from "../test/fakeNetwork";
import { audioFile, makeAnalysis } from "../test/fixtures";
import { getLibrary, keepAnalysis } from "../lib/library";
import { endAllJobs, getJobs, reloadForTests, startJob } from "../lib/jobs/store";
import type { AnalysisResult } from "../lib/api";

const kept = vi.hoisted(() => new Map<string, Blob>());
vi.mock("../lib/supabase", async () => (await import("../test/fakeSupabase")).fakeSupabaseModule());
vi.mock("../lib/mediaStore", async (original) => ({
  ...(await original<typeof import("../lib/mediaStore")>()),
  rememberMedia: async (key: string, file: Blob) => void kept.set(key, file),
  recallMedia: async (key: string) => kept.get(key) ?? null,
}));

const T = 40_000;
const session = makeSession();
const page = () => within(screen.getByRole("main"));
const bar = () => within(screen.getByRole("region", { name: "Songs in progress" }));
const noBar = () => screen.queryByRole("region", { name: "Songs in progress" });
const json = (body: unknown, status = 200) => new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } });
type User = Awaited<ReturnType<typeof renderApp>>["user"];

/** A server with a queue: each upload becomes job "1", "2" …; `server.jobs[id]` is what it answers. */
let server: { jobs: Record<string, Record<string, unknown> | null>; deleted: string[]; down: boolean; uploads: string[] };
const finish = (id: string, over: Partial<AnalysisResult> = {}) =>
  (server.jobs[id] = { status: "completed", stage: "complete", progress: 100, ahead: 0, analysis: makeAnalysis({ fileName: server.uploads[Number(id) - 1], fileHash: `hash${id}`, ...over }), error: null });

beforeEach(() => {
  resetFakeSupabase();
  installFakeAudio();
  installFakeXhr();
  reloadForTests();
  kept.clear();
  URL.createObjectURL = () => "blob:song";
  URL.revokeObjectURL = () => undefined;
  server = { jobs: {}, deleted: [], down: false, uploads: [] };
  xhrBehaviour.script = (xhr) => {
    server.uploads.push(((xhr.body as FormData).get("file") as File).name);
    const id = String(server.uploads.length);
    server.jobs[id] = { status: "running", stage: "beats", progress: 40, ahead: 0, analysis: null, error: null };
    xhr.status = 200;
    xhr.responseText = JSON.stringify({ jobId: id });
    xhr.onload?.();
  };
  installFakeFetch({
    "/api/rights-attestation": () => json({}),
    "/api/analyze/jobs/": (url, init) => {
      if (server.down) throw new TypeError("Failed to fetch");
      const id = url.split("/").pop()!;
      if (init?.method === "DELETE") return server.deleted.push(id), json({ status: "cancelled" });
      return server.jobs[id] ? json(server.jobs[id]) : json({ detail: "gone" }, 404);
    },
  });
});

async function analyse(user: User, name: string) {
  await page().findByRole("heading", { name: "Select media" }, { timeout: 20_000 });
  await user.upload(document.querySelector<HTMLInputElement>('input[type="file"]')!, audioFile(name));
  await user.click(page().getByRole("checkbox", { name: /I confirm I own this audio/ }));
  await user.click(page().getByRole("button", { name: "Analyze Song" }));
}
const go = (user: User, name: RegExp) => user.click(screen.getAllByRole("link", { name })[0]);

describe("leaving the page", () => {
  it("shows the song on every page, doesn't pull the user away, saves it once and opens it when asked", async () => {
    const { user } = await renderApp({ session, path: "/upload" });
    await analyse(user, "one.mp3");
    expect(await page().findByText("Tracking beats and tempo")).toBeInTheDocument();
    expect(xhrBehaviour.instances[0].headers["X-Background"]).toBe("1");
    expect(noBar()).toBeNull(); // shown large here

    await go(user, /My songs/);
    const progress = await bar().findByRole("progressbar", { name: "Analysing one.mp3" });
    expect(progress).toHaveAttribute("aria-valuenow", "50");
    expect(bar().getByRole("button", { name: "Cancel" })).toBeInTheDocument();
    await go(user, /Analyze a song/i);
    expect(await page().findByText("Tracking beats and tempo")).toBeInTheDocument(); // not an empty form

    await go(user, /My songs/);
    finish("1");
    expect(await bar().findByText("Analysis ready", {}, { timeout: 5000 })).toBeInTheDocument();
    expect(window.location.pathname).toBe("/library");
    expect(getLibrary().map((s) => s.fileName)).toEqual(["one.mp3"]);
    expect(await page().findByText("one")).toBeInTheDocument(); // the open Library page shows it too
    await user.click(bar().getByRole("button", { name: "Open" }));
    await waitFor(() => expect(window.location.pathname).toBe("/analysis"));
    expect(noBar()).toBeNull();
    expect(getLibrary()).toHaveLength(1);
  }, T);

  it("cancel from another page tells the server and leaves nothing", async () => {
    const { user } = await renderApp({ session, path: "/upload" });
    await analyse(user, "one.mp3");
    await page().findByText("Tracking beats and tempo");
    await go(user, /My songs/);
    await user.click(await bar().findByRole("button", { name: "Cancel" }));
    await waitFor(() => expect(server.deleted).toEqual(["1"]));
    expect(noBar()).toBeNull();
    expect(getLibrary()).toEqual([]);
  }, T);

  it("two songs: both are kept apart, and both are saved", async () => {
    const { user } = await renderApp({ session, path: "/upload" });
    await analyse(user, "one.mp3");
    await user.click(await page().findByRole("button", { name: "Add another song" }));
    await analyse(user, "two.mp3");
    server.jobs["2"] = { ...server.jobs["2"], status: "queued", stage: "queued", progress: 0, ahead: 1 };
    expect(await page().findByText("Waiting for one song before this one", {}, { timeout: 5000 })).toBeInTheDocument();
    expect(bar().getByRole("progressbar", { name: "Analysing one.mp3" })).toBeInTheDocument();
    finish("2", { key: "D" });
    finish("1");
    await waitFor(() => expect(getLibrary()).toHaveLength(2), { timeout: 5000 });
    expect(Object.fromEntries(getLibrary().map((s) => [s.fileName, s.analysis.key]))).toEqual({ "one.mp3": "C", "two.mp3": "D" });
    await user.click(page().getByRole("button", { name: "Open" }));
    await waitFor(() => expect(window.location.pathname).toBe("/analysis"));
    expect((await page().findAllByText(/two\.mp3/)).length).toBeGreaterThan(0);
    expect(bar().getByText("one.mp3")).toBeInTheDocument();
  }, T);
});

describe("a refresh", () => {
  const refresh = async (app: { unmount: () => void }, path: string) => {
    await act(async () => app.unmount());
    reloadForTests();
    return renderApp({ session, path });
  };

  it("goes on with the same analysis, without sending the song again", async () => {
    const first = await renderApp({ session, path: "/upload" });
    await analyse(first.user, "one.mp3");
    await page().findByText("Tracking beats and tempo");
    await refresh(first, "/library");
    expect(await bar().findByRole("progressbar", { name: "Analysing one.mp3" })).toBeInTheDocument();
    finish("1");
    expect(await bar().findByText("Analysis ready", {}, { timeout: 5000 })).toBeInTheDocument();
    expect(server.uploads).toEqual(["one.mp3"]);
    expect(server.deleted).toEqual([]);
    expect(getLibrary()).toHaveLength(1);
  }, T);

  it("in the middle of the upload sends the kept file again", async () => {
    const real = xhrBehaviour.script;
    xhrBehaviour.script = () => {}; // the upload never ends
    const first = await renderApp({ session, path: "/upload" });
    await analyse(first.user, "one.mp3");
    await waitFor(() => expect(xhrBehaviour.instances).toHaveLength(1));
    xhrBehaviour.script = real;
    await refresh(first, "/library");
    await waitFor(() => expect(server.uploads).toEqual(["one.mp3"]), { timeout: 5000 });
  }, T);

  it("after a server restart says so, and Try again uses the same file", async () => {
    const { user } = await renderApp({ session, path: "/upload" });
    await analyse(user, "one.mp3");
    await page().findByText("Tracking beats and tempo");
    await go(user, /My songs/);
    server.down = true;
    expect(await bar().findByText(/isn't answering/, {}, { timeout: 8000 })).toBeInTheDocument();
    server.down = false;
    server.jobs = {};
    expect(await bar().findByText(/server was restarted/i, {}, { timeout: 8000 })).toBeInTheDocument();
    await user.click(bar().getByRole("button", { name: "Try again" }));
    await waitFor(() => expect(server.uploads).toEqual(["one.mp3", "one.mp3"]));
    finish("2");
    await waitFor(() => expect(getLibrary()).toHaveLength(1), { timeout: 5000 });
  }, T);

  it("another user doesn't get the jobs of the one before", async () => {
    const first = await renderApp({ session, path: "/upload" });
    await analyse(first.user, "one.mp3");
    await page().findByText("Tracking beats and tempo");
    const stored = JSON.parse(sessionStorage.getItem("wilsify.jobs")!);
    sessionStorage.setItem("wilsify.jobs", JSON.stringify({ ...stored, owner: "somebody-else" }));
    await refresh(first, "/library");
    expect(noBar()).toBeNull();
    startJob("analysis", "x.mp3", { origin: "file", sourceType: "file" });
    act(() => endAllJobs());
    expect(getJobs()).toEqual([]);
  }, T);
});

it("the same song again stays one song, with the user's tempo", () => {
  const first = keepAnalysis("a.mp3", makeAnalysis({ fileHash: "h", engine: "wavo", engineVersion: "1.2" }));
  first.analysis.bpm = 90;
  localStorage.setItem("wilsify_library_v1", JSON.stringify([first]));
  keepAnalysis("renamed.mp3", makeAnalysis({ fileHash: "h", engine: "wavo", engineVersion: "1.2", audioUrl: "/api/audio/new" }));
  expect(getLibrary()).toHaveLength(1);
  expect(getLibrary()[0]).toMatchObject({ id: first.id, fileName: "a.mp3", analysis: { bpm: 90, audioUrl: "/api/audio/new" } });
  keepAnalysis("a.mp3", makeAnalysis({ fileHash: "h", engine: "wavo", engineVersion: "1.3" }));
  expect(getLibrary()[0].analysis).toMatchObject({ bpm: 120, engineVersion: "1.3" });
  keepAnalysis("a.mp3", makeAnalysis({ fileHash: "other", engine: "wavo", engineVersion: "1.2" }));
  expect(getLibrary()).toHaveLength(2);
});
