/** A chord corrected on one page is the chord on every page and in every download, and it can always be undone. */
import { beforeEach, describe, expect, it, vi } from "vitest";
import { fireEvent, screen, waitFor, within } from "@testing-library/react";
import { renderApp } from "../test/renderApp";
import { makeSession, resetFakeSupabase } from "../test/fakeSupabase";
import { installFakeAudio } from "../test/fakeAudio";
import { installFakeFetch } from "../test/fakeNetwork";
import { makeAnalysis, seedSong } from "../test/fixtures";
import { getLibrary, loadChordEdits, resolveLibrarySong, saveChordEdits, saveToLibrary } from "../lib/library";
import { withCorrections } from "../lib/song/corrections";

vi.mock("../lib/supabase", async () => (await import("../test/fakeSupabase")).fakeSupabaseModule());
const T = 40_000;
const session = makeSession();
const page = () => within(screen.getByRole("main"));
type User = Awaited<ReturnType<typeof renderApp>>["user"];

/** Opens the editor on this page and renames the chord at 0:02 (G). */
async function correct(user: User, chord: string) {
  await user.click(await page().findByRole("button", { name: /^Edit chords/ }));
  const field = page().getByRole("textbox", { name: "Chord at 0:02" });
  await user.clear(field);
  await user.type(field, chord);
  fireEvent.blur(field);
}

let sent: { path: string; body: Record<string, never> }[] = [];
beforeEach(() => {
  resetFakeSupabase();
  installFakeAudio();
  sent = [];
  URL.createObjectURL = () => "blob:x";
  URL.revokeObjectURL = () => undefined;
  const file = (path: string) => (_: string, init?: RequestInit) => {
    sent.push({ path, body: JSON.parse(String(init?.body)) });
    return new Response(new Blob(["x"]), { status: 200 });
  };
  installFakeFetch({ "/api/export/midi": file("midi"), "/api/export/pdf": file("pdf") } as never);
});

describe("one correction, everywhere", () => {
  it("made on the Analysis page: seen there, in Practice, on the Chord sheet, in MIDI and PDF, and undone everywhere", async () => {
    const song = seedSong("song.mp3", { fileHash: "h1" });
    const { user } = await renderApp({ session, path: "/analysis" });
    await correct(user, "Em7");
    await waitFor(() => expect(resolveLibrarySong(song.id)?.chordEdits).toEqual([{ op: "set", at: 2, chord: "Em7" }]));
    expect(resolveLibrarySong(song.id)?.analysis.chordTimeline.map((c) => c.chord)).toEqual(["C", "G", "Am", "F"]);
    expect((await page().findByRole("region", { name: /Chord.* Sheet/ })).textContent).toContain("Em");

    await user.click(page().getByRole("button", { name: /MIDI/ }));
    await waitFor(() => expect(sent).toHaveLength(1));
    expect((sent[0].body.chordProgression as string[])[1]).toMatch(/^Em/);
    expect((sent[0].body.chordTimeline as { chord: string }[])[1].chord).toMatch(/^Em/);
    await user.click(page().getByRole("button", { name: /PDF/ }));
    await waitFor(() => expect(sent).toHaveLength(2));
    expect(JSON.stringify(sent[1].body)).toContain("Em");

    await user.click(screen.getAllByRole("link", { name: /Practice/ })[0]);
    await page().findByRole("heading", { name: "Interactive Practice Studio" });
    const chords = page().getByRole("heading", { name: "Chord Progression" }).closest(".rounded-2xl")!;
    expect(chords.textContent).toContain("Em");
    await user.click(page().getByRole("button", { name: "Edit chords (1)" }));
    await user.click(page().getByRole("button", { name: "Undo" }));
    await waitFor(() => expect(chords.textContent).not.toContain("Em"));
    expect(resolveLibrarySong(song.id)?.chordEdits).toEqual([]);
  }, T);

  it("survives a refresh and transpose, for a song that isn't saved too", () => {
    const analysis = makeAnalysis({ fileName: "a.mp3", fileHash: "h1" });
    saveChordEdits("a.mp3", "a.mp3", [{ op: "set", at: 2, chord: "Em" }], analysis);
    expect(withCorrections(analysis, loadChordEdits("a.mp3", "a.mp3", analysis)).chordProgression).toEqual(["C", "Em", "Am", "F"]);
    // Saving the song takes them along.
    expect(saveToLibrary("a.mp3", analysis).chordEdits).toEqual([{ op: "set", at: 2, chord: "Em" }]);
  });
});

describe("two different songs with the same file name", () => {
  const one = makeAnalysis({ fileName: "song.mp3", fileHash: "h1" });
  const two = makeAnalysis({ fileName: "song.mp3", fileHash: "h2", chordProgression: ["D", "A"], chordTimeline: [{ chord: "D", start: 0, end: 3 }, { chord: "A", start: 3, end: 8 }] });

  it("don't share corrections", () => {
    saveChordEdits("song.mp3", "song.mp3", [{ op: "set", at: 0, chord: "Em" }], one);
    expect(loadChordEdits("song.mp3", "song.mp3", two)).toEqual([]);
    expect(loadChordEdits("song.mp3", "song.mp3", one)).toHaveLength(1);
  });

  it("are two songs in the library, and saving one again doesn't replace the other", () => {
    const a = saveToLibrary("song.mp3", one);
    saveChordEdits(a.id, "song.mp3", [{ op: "set", at: 0, chord: "Em" }], one);
    const b = saveToLibrary("song.mp3", two);
    expect(b.id).not.toBe(a.id);
    expect(b.chordEdits).toBeUndefined();
    saveToLibrary("song.mp3", { ...one, bpm: 90 });
    expect(getLibrary()).toHaveLength(2);
    expect(resolveLibrarySong(a.id)?.analysis.bpm).toBe(90);
    expect(resolveLibrarySong(b.id)?.analysis.chordProgression).toEqual(["D", "A"]);
  });
});

describe("corrections stored by file name, from before", () => {
  const old = (edits: unknown) => localStorage.setItem("wilsify.song.chordEdits.song.mp3", JSON.stringify(edits));
  const analysis = makeAnalysis({ fileName: "song.mp3", fileHash: "h1" });

  it("are used when they fit the song, and stay gone after a reset", () => {
    old([{ op: "set", at: 2, chord: "Em" }]);
    expect(loadChordEdits("song.mp3", "song.mp3", analysis)).toHaveLength(1);
    saveChordEdits("song.mp3", "song.mp3", [], analysis);
    expect(loadChordEdits("song.mp3", "song.mp3", analysis)).toEqual([]);
  });

  it("are not used for a song they don't fit, and are kept for the one they belong to", () => {
    old([{ op: "set", at: 3.2, chord: "Em" }]);
    expect(loadChordEdits("song.mp3", "song.mp3", analysis)).toEqual([]);
    saveChordEdits("song.mp3", "song.mp3", [{ op: "set", at: 2, chord: "Dm" }], analysis);
    expect(localStorage.getItem("wilsify.song.chordEdits.song.mp3")).toContain("3.2");
  });
});
