/**
 * Public mode on the website: what is hidden, the tick before every upload, the sign-in sent as a header, private audio
 * and "Delete now". That nothing changes with the mode off is shown by all the other tests, which run with it off, and
 * by the ones at the end. The server refuses all of this by itself (backend/tests/test_public_mode.py).
 */
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { renderApp } from "../test/renderApp";
import { fakeSupabaseState, makeSession, resetFakeSupabase } from "../test/fakeSupabase";
import { installFakeAudio } from "../test/fakeAudio";
import { installFakeFetch, installFakeXhr, successfulAnalysisEvents, xhrBehaviour, type FetchRoute } from "../test/fakeNetwork";
import { audioFile, makeAnalysis, seedSong, SONG_FILE } from "../test/fixtures";
import { apiFetch, loadPublicConfig, setPublicConfig } from "../lib/publicMode";
import { saveLyrics, loadLyrics } from "../lib/song/songStore";
import { followTimelineJob } from "../lib/timeline/api";
import { openSource } from "../lib/timeline/liveCapture";
import { AiTutorDrawer } from "../components/AiTutorDrawer";
import { getJobStems } from "../lib/stemJob";

vi.mock("../lib/supabase", async () => (await import("../test/fakeSupabase")).fakeSupabaseModule());
vi.mock("@coderline/alphatab", () => {
  const event = { on: () => {}, off: () => {} };
  class AlphaTabApi {
    constructor(_host: unknown, settings: unknown) {
      (globalThis as { sheetSettings?: unknown }).sheetSettings = settings;
      return new Proxy(this, { get: (_t, key) => (String(key).match(/Finished|Ready|Loaded|Changed|Down|Up|Move|error/) ? event : () => {}) }) as AlphaTabApi;
    }
  }
  const names = new Proxy({}, { get: (_t, key) => key });
  return { AlphaTabApi, NotationElement: names, PlayerMode: names, model: { TrackNamePolicy: names }, synth: { PlayerState: names } };
});

const session = makeSession();
const LONG = 20_000;
const ON = { publicMode: true, links: false, lyrics: false, stems: false, melodySheets: false, tabAudio: false, termsVersion: "v-test", keepHours: 2, maxHours: 6 };
const TICK = /I have the right to use this file/;
const page = () => within(screen.getByRole("main"));
const json = (body: unknown, status = 200) => new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } });
const headersOf = (init?: RequestInit) => new Headers(init?.headers);
const fileInput = (i = 0) => document.querySelectorAll<HTMLInputElement>('input[type="file"]')[i];
let calls: ReturnType<typeof installFakeFetch>;
const serve = (routes: Record<string, FetchRoute> = {}) => (calls = installFakeFetch({ ...routes, "/api/uploads": () => json({ uploads: [] }) }));

beforeEach(() => {
  resetFakeSupabase();
  installFakeAudio();
  installFakeXhr();
  serve();
  setPublicConfig(ON);
});
afterEach(() => act(() => setPublicConfig({})));

describe("what is hidden", () => {
  it("Upload has only the microphone and files", async () => {
    await renderApp({ session, path: "/upload" });
    await page().findByRole("heading", { name: "Select media" });
    expect(page().getAllByRole("tab").map((t) => t.textContent)).toHaveLength(2);
    expect(screen.getByRole("main").textContent).not.toMatch(/link|youtube/i);
  });

  it("Timeline has no link box, no lyrics choice and no browser tab recording", async () => {
    await renderApp({ session, path: "/timeline" });
    await screen.findByRole("button", { name: /live mic/i }, { timeout: LONG });
    expect(screen.queryByLabelText("Media link")).toBeNull();
    expect(screen.queryByText(/transcribe lyrics/i)).toBeNull();
    expect(screen.queryByRole("button", { name: /browser tab/i })).toBeNull();
    await expect(openSource("browser_tab")).rejects.toThrow(/isn't available/);
  }, LONG);

  it("Sheet has no vocals and no piano lead sheet, starts on guitar, and one server setting brings both back", async () => {
    serve({ "/api/sheet/generate": () => json({ detail: "stop here" }, 500) });
    const { user } = await renderApp({ session, path: "/sheet" });
    await user.click(await page().findByRole("button", { name: /Guitar notation/ }, { timeout: LONG }));
    const types = () => screen.getAllByRole("option").map((o) => o.textContent).join();
    expect(types()).toMatch(/Bass guitar/);
    expect(types()).not.toMatch(/Vocals|lead sheet/);
    expect(screen.getByRole("main").textContent).not.toMatch(/vocal/i);
    await user.keyboard("{Escape}");
    await user.click(page().getByRole("checkbox", { name: TICK }));
    await user.upload(fileInput(0), audioFile());
    await waitFor(() => expect(calls.find((c) => c.url.includes("/api/sheet/generate"))?.url).toContain("instrument=guitar"));
    act(() => setPublicConfig({ ...ON, melodySheets: true }));
    await user.click(await page().findByRole("button", { name: /Piano lead sheet/ }));
    expect(types()).toMatch(/Vocals/);
  }, LONG);

  it("the tutor sends the sign-in, and shows the server's reason when it says no", async () => {
    serve({
      "/api/tutor/quota": () => json({ remaining_free: 10, daily_limit: 10, is_pro: false, cached: false }),
      "/api/tutor/ask": () => json({ detail: "Too many requests. Please wait a minute and try again." }, 429),
    });
    fakeSupabaseState.session = session;
    render(<AiTutorDrawer isOpen onClose={() => {}} />);
    fireEvent.change(screen.getByPlaceholderText(/Ask about passing chords/), { target: { value: "What is a tritone?" } });
    fireEvent.click(screen.getByRole("button", { name: "Send" }));
    expect(await screen.findByText(/Please wait a minute/)).toBeInTheDocument();
    for (const path of ["quota", "ask"]) {
      expect(headersOf(calls.find((c) => c.url.endsWith(`/api/tutor/${path}`))?.init).get("Authorization")).toBe(`Bearer ${session.access_token}`);
    }
  });

  it("saved lyrics are hidden everywhere but stay stored", async () => {
    const saved = seedSong();
    saveLyrics(saved.id, { raw: "[00:00.00]secretwords here\n[00:04.00]more secretwords", source: "pasted", updatedAt: "2026-01-01" });
    const app = await renderApp({ session, path: `/song/${saved.id}` });
    await page().findByRole("tablist", { name: "Sheet view" });
    expect(document.body.textContent).not.toMatch(/secretwords|add lyrics|edit lyrics|generate lyrics|no lyrics yet/i);
    await app.user.click(page().getByRole("button", { name: "Analysis Overview" }));
    await page().findByRole("heading", { name: "Chord Sheet" });
    expect(document.body.textContent).not.toMatch(/secretwords|lyric|translat/i);
    expect(loadLyrics(saved.id)?.raw).toContain("secretwords");

    act(() => setPublicConfig({}));
    expect(await page().findByRole("heading", { name: "Chord & Lyric Sheet" })).toBeInTheDocument();
    expect(document.body.textContent).toContain("secretwords");
  }, LONG);

  it("the stems page says it isn't available, and one server setting brings the same page back behind the tick", async () => {
    const { user } = await renderApp({ session, path: "/stems" });
    expect(await page().findByText("This isn't available in this version of Wilsify.")).toBeInTheDocument();
    expect(fileInput()).toBeUndefined();
    act(() => setPublicConfig({ ...ON, stems: true }));
    await waitFor(() => expect(fileInput()).toBeDefined());
    expect(fileInput().closest("[inert]")).not.toBeNull();
    await user.click(page().getByRole("checkbox", { name: TICK }));
    expect(fileInput().closest("[inert]")).toBeNull();
  }, LONG);
});

describe("the tick before an upload", () => {
  it("Upload: needed for each file, and sent with the sign-in as headers", async () => {
    serve({ "/api/pipeline/info": () => json({ analysis_engine: "v2" }) });
    xhrBehaviour.script = (xhr) => xhr.streamEvents(successfulAnalysisEvents(makeAnalysis()));
    const { user } = await renderApp({ session, path: "/upload" });
    await page().findByRole("heading", { name: "Select media" });
    await user.upload(fileInput(), audioFile());
    const analyse = page().getByRole("button", { name: "Analyze Song" });
    expect(analyse).toBeDisabled();
    await user.click(page().getByRole("checkbox", { name: TICK }));
    expect(analyse).toBeEnabled();
    await user.upload(fileInput(), audioFile("another.mp3"));
    expect(analyse).toBeDisabled();
    await user.click(page().getByRole("checkbox", { name: TICK }));
    await user.click(analyse);
    // It never leaves the page by itself: the user opens it.
    await user.click(await page().findByRole("button", { name: "Open" }, { timeout: 10_000 }));
    await waitFor(() => expect(window.location.pathname).toBe("/analysis"), { timeout: 5000 });
    const [xhr] = xhrBehaviour.instances;
    expect(xhr.headers).toMatchObject({ Authorization: `Bearer ${session.access_token}`, "X-Rights-Confirmed": "v-test" });
    expect(xhr.url).not.toContain(session.access_token);
    expect(calls.some((c) => c.url.includes("rights-attestation"))).toBe(false);
  }, LONG);

  it("Upload: cancelling at once sends nothing", async () => {
    const { analyzeFile } = await import("../lib/api");
    const stop = new AbortController();
    const run = analyzeFile(audioFile(), { signal: stop.signal });
    stop.abort();
    await expect(run).rejects.toMatchObject({ kind: "cancelled" });
    await Promise.resolve();
    expect(xhrBehaviour.instances[0].body).toBeNull();
  });

  it("Timeline: a file can't be chosen or dropped before it", async () => {
    serve({ "/api/timeline/file": () => json({ detail: "stop here" }, 500) });
    const { user } = await renderApp({ session, path: "/timeline" });
    const choose = await screen.findByRole("button", { name: /drop or choose/i }, { timeout: LONG });
    expect(choose).toBeDisabled();
    fireEvent.drop(choose.parentElement!, { dataTransfer: { files: [audioFile()] } });
    expect(await screen.findByText(/Tick .*first/)).toBeInTheDocument();
    expect(calls.some((c) => c.url.includes("/api/timeline/file"))).toBe(false);
    await user.click(page().getByRole("checkbox", { name: TICK }));
    await user.upload(screen.getByLabelText("Audio file"), audioFile());
    await waitFor(() => expect(calls.some((c) => c.url.includes("/api/timeline/file"))).toBe(true));
    const sent = calls.find((c) => c.url.includes("/api/timeline/file"))!;
    expect(headersOf(sent.init).get("X-Rights-Confirmed")).toBe("v-test");
    expect(page().getByRole("checkbox", { name: TICK })).not.toBeChecked();
  }, LONG);

  it("Sheet: songs and photos need it, a MusicXML file doesn't, and words are never drawn", async () => {
    serve({ "/api/sheet/scan": () => json({ detail: "stop here" }, 500) });
    const { user } = await renderApp({ session, path: "/sheet" });
    await screen.findByText("Upload a song", {}, { timeout: LONG });
    expect(screen.queryByLabelText("Link to a video or song")).toBeNull();
    expect(page().getByRole("note")).toHaveTextContent(/can't separate the instruments/);
    const [song, sheet] = [fileInput(0), fileInput(1)];
    expect(song).toBeDisabled();
    expect(sheet).toBeEnabled();
    const photo = new File(["x"], "page.png", { type: "image/png" });
    await user.upload(sheet, photo);
    expect(await screen.findByRole("alert")).toHaveTextContent(/Tick/);
    expect(calls.some((c) => c.url.includes("/api/sheet/scan"))).toBe(false);
    await user.click(page().getByRole("checkbox", { name: TICK }));
    expect(song).toBeEnabled();
    await user.upload(sheet, photo);
    await waitFor(() => expect(calls.some((c) => c.url.includes("/api/sheet/scan"))).toBe(true));
    const { notation } = (globalThis as unknown as { sheetSettings: { notation: { elements: Map<string, boolean> } } }).sheetSettings;
    expect(notation.elements.get("EffectLyrics")).toBe(false);
  }, LONG);
});

describe("private audio on the server", () => {
  const opened = () => ({ ...makeAnalysis(), audioUrl: "/api/audio/abc123" });
  const link = (n: number) => json({ url: `/api/audio/abc123?expires=${n}&signature=s${n}` });

  it("plays through a short-lived link, renews it when it runs out, and carries on at the same place", async () => {
    let n = 0;
    serve({ "/api/audio/abc123/link": () => link(++n) });
    const saved = seedSong(SONG_FILE, opened());
    await renderApp({ session, path: `/song/${saved.id}` });
    const audio = await waitFor(() => {
      const el = document.querySelector<HTMLAudioElement>("audio");
      expect(el?.getAttribute("src")).toBe("/api/audio/abc123?expires=1&signature=s1");
      return el!;
    });
    const ask = calls.find((c) => c.url.endsWith("/link"))!;
    expect(ask.init?.method).toBe("POST");
    expect(headersOf(ask.init).get("Authorization")).toBe(`Bearer ${session.access_token}`);
    expect(calls.map((c) => c.url).join() + audio.src).not.toContain(session.access_token);

    // Playing, the user seeks, and the link has run out in the meantime.
    Object.defineProperty(audio, "duration", { value: 180, configurable: true });
    fireEvent(audio, new Event("loadedmetadata"));
    fireEvent.play(audio);
    fireEvent.change(screen.getByLabelText("Playback position"), { target: { value: "42" } });
    const later = Date.now() + 16 * 60_000;
    vi.spyOn(Date, "now").mockReturnValue(later);
    Object.defineProperty(audio, "error", { value: { code: 2 }, configurable: true }); // Chrome's order: error, then pause
    fireEvent.error(audio);
    fireEvent.pause(audio);
    await waitFor(() => expect(audio.getAttribute("src")).toContain("signature=s2"));
    audio.currentTime = 0; // what a browser does when it loads the new address
    vi.mocked(HTMLMediaElement.prototype.play).mockClear();
    fireEvent(audio, new Event("loadedmetadata"));
    expect(audio.currentTime).toBe(42);
    expect(HTMLMediaElement.prototype.play).toHaveBeenCalled();

    fireEvent.error(audio); // straight away again: a file that can't be played must not ask forever
    await Promise.resolve();
    expect(n).toBe(2);
  }, LONG);

  it("a page refresh gets a new link, and a deleted song says there is no audio", async () => {
    let n = 0;
    serve({ "/api/audio/abc123/link": () => (++n < 3 ? link(n) : json({ detail: "Not found." }, 404)) });
    const saved = seedSong(SONG_FILE, opened());
    for (const signature of ["s1", "s2"]) {
      const app = await renderApp({ session, path: `/song/${saved.id}` });
      await waitFor(() => expect(document.querySelector("audio")?.getAttribute("src")).toContain(signature));
      app.unmount();
    }
    await renderApp({ session, path: `/song/${saved.id}` });
    expect(await page().findByText("Audio playback unavailable.")).toBeInTheDocument();
  }, LONG);

  it("follows a job by asking, because an EventSource can't send the sign-in", async () => {
    fakeSupabaseState.session = session;
    const source = vi.fn();
    vi.stubGlobal("EventSource", source);
    serve({ "/api/timeline/jobs/j1": () => json({ status: "completed", events: [{ type: "complete" }] }) });
    const seen = vi.fn();
    followTimelineJob("j1", 0, seen);
    await waitFor(() => expect(seen).toHaveBeenCalled());
    expect(source).not.toHaveBeenCalled();
    expect(headersOf(calls[0].init).get("Authorization")).toBe(`Bearer ${session.access_token}`);
  });

  it("gives the stems page local copies of private stems", async () => {
    serve({ "/file/vocals": () => new Response("wav"), "/stems": () => json({ stems: [{ id: "vocals", url: "/api/stems/job/j/file/vocals", confidence: "high", size_bytes: 3 }] }) });
    const { stems } = await getJobStems("j", "wav", null);
    expect(stems[0].url).toMatch(/^blob:/);
    act(() => setPublicConfig({}));
    expect((await getJobStems("j", "wav", null)).stems[0].url).toBe("/api/stems/job/j/file/vocals");
  });
});

describe("Delete now", () => {
  const song = { fileHash: "a".repeat(64), name: "My demo.mp3", busy: false, deletedBy: 1_800_000_000 };

  it("deletes the song and everything made from it, and says so", async () => {
    let left = [song];
    calls = installFakeFetch({
      "/api/uploads": (_url, init) => {
        if (init?.method !== "DELETE") return json({ uploads: left });
        left = [];
        return json({ status: "deleted" });
      },
    });
    const { user } = await renderApp({ session, path: "/settings/privacy" });
    await user.click(await screen.findByRole("button", { name: "Delete My demo.mp3 now" }));
    expect(await screen.findByText(/everything made from it were deleted/)).toBeInTheDocument();
    expect(screen.queryByText("My demo.mp3")).toBeNull();
    expect(calls.find((c) => c.init?.method === "DELETE")!.url).toContain(song.fileHash);
  }, LONG);

  it("doesn't claim it worked when it didn't", async () => {
    calls = installFakeFetch({ "/api/uploads": (_url, init) => (init?.method === "DELETE" ? json({}, 500) : json({ uploads: [song] })) });
    const { user } = await renderApp({ session, path: "/settings/privacy" });
    await user.click(await screen.findByRole("button", { name: "Delete My demo.mp3 now" }));
    expect(await screen.findByText(/Couldn't delete/)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Delete My demo.mp3 now" })).toBeInTheDocument();
  }, LONG);
});

describe("the server decides the mode", () => {
  it("reads it at the start, and an older server means off", async () => {
    calls = installFakeFetch({ "/api/config": () => json({ ...ON, termsVersion: "from-server" }), "/x": () => json({}) });
    setPublicConfig({});
    await loadPublicConfig();
    await apiFetch("/x");
    expect(headersOf(calls[1].init).has("Authorization")).toBe(true);
    calls = installFakeFetch({ "/api/config": () => json({}, 404), "/x": () => json({}) });
    await loadPublicConfig();
    await apiFetch("/x");
    expect(calls[1]).toEqual({ url: "/x", init: undefined });
  });
});

describe("with the mode off", () => {
  beforeEach(() => act(() => setPublicConfig({})));

  it("requests go out exactly as written, with no sign-in or tick added", async () => {
    serve({ "/api/x": () => json({}) });
    const init = { method: "POST", body: "b" };
    await apiFetch("/api/x", init);
    expect(calls[0].init).toBe(init);
  });

  it("every source, the stems page and lyrics are there, and no tick, song list or legal link is", async () => {
    const { user } = await renderApp({ session, path: "/upload" });
    await page().findByRole("heading", { name: "Select media" });
    expect(page().getAllByRole("tab")).toHaveLength(4);
    expect(page().queryByRole("checkbox", { name: TICK })).toBeNull();
    await user.click(screen.getAllByRole("link", { name: /stem splitter/i })[0]);
    await waitFor(() => expect(window.location.pathname).toBe("/stems"));
    await waitFor(() => expect(fileInput()).toBeDefined());
    expect(document.querySelector("[inert]")).toBeNull();
    expect(calls.some((c) => c.url.includes("/api/uploads"))).toBe(false);
  }, LONG);
});

describe("draft legal pages", () => {
  it.each(["/terms", "/copyright", "/privacy"])("%s opens without signing in and is marked as a draft", async (path) => {
    await renderApp({ session: null, path });
    expect(await screen.findByRole("note")).toHaveTextContent("Draft, for lawyer review");
  });

  it("are linked from sign-up only in public mode", async () => {
    await renderApp({ session: null, path: "/signup" });
    expect(await screen.findByRole("link", { name: "Terms of use" })).toHaveAttribute("href", "/terms");
    expect(screen.getByRole("link", { name: "Privacy policy" })).toHaveAttribute("href", "/privacy");
    act(() => setPublicConfig({}));
    expect(screen.queryByRole("link", { name: /Terms of use|Privacy policy/ })).toBeNull();
  });
});
