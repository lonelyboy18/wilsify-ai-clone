import { beforeEach, describe, expect, it, vi } from "vitest";
import { makeAnalysis, seedSong } from "../test/fixtures";
import { updateLibrarySongState } from "./library";
import { withTempo } from "./rhythm";
import { analysisForSheet, currentSong, hashFile, matchUpload, type OpenSong } from "./sheetSource";

const kept = vi.hoisted(() => ({ file: null as Blob | null }));
vi.mock("./mediaStore", async (original) => ({ ...(await original<typeof import("./mediaStore")>()), recallMedia: async () => kept.file }));

const NONE: OpenSong = { libraryId: null, fileName: null, audioUrl: null, analysis: null };
const file = (fill: number, name = "song.mp3") => {
  const f = new File([new Uint8Array(64).fill(fill)], name);
  // jsdom's File has no arrayBuffer()
  Object.defineProperty(f, "arrayBuffer", { value: async () => new Uint8Array(64).fill(fill).buffer });
  return f;
};
const chords = (saved: string | null) => (JSON.parse(saved!) as { chordTimeline: { chord: string }[] }).chordTimeline.map((c) => c.chord);

beforeEach(() => {
  localStorage.clear();
  kept.file = null;
});

describe("matching an uploaded song", () => {
  it("matches a renamed copy, not a different file with the same name and size", async () => {
    seedSong("song.mp3", { fileHash: await hashFile(file(1)), fileSizeBytes: 64 });
    expect(chords((await matchUpload(file(1, "other name.mp3"), NONE)).saved)).toEqual(["C", "G", "Am", "F"]);
    expect(await matchUpload(file(2), NONE)).toEqual({ saved: null, note: null });
  });

  it("an older save without a hash is not matched by its name, and the user is told", async () => {
    seedSong("song.mp3");
    const r = await matchUpload(file(1), NONE);
    expect(r.saved).toBeNull();
    expect(r.note).toContain("Use my current song");
  });

  it("the open song wins, with the tempo the user just set", async () => {
    const hash = await hashFile(file(1));
    seedSong("song.mp3", { fileHash: hash });
    const analysis = withTempo(makeAnalysis({ fileHash: hash, beats: [0, 0.5, 1], downbeats: [0], beatsPerBar: 3, timeSignature: "3/4", key: "D minor" }), 90);
    const sent = JSON.parse((await matchUpload(file(1), { ...NONE, fileName: "song.mp3", analysis })).saved!);
    expect(sent).toMatchObject({ bpm: 90, beatsPerBar: 3, timeSignature: "3/4", key: "D minor" });
    expect(sent.beats[1] - sent.beats[0]).toBeCloseTo(60 / 90, 2);
  });
});

describe("what is sent", () => {
  it("has the corrected chords in the song's own key, whatever transpose and capo are set", async () => {
    const song = seedSong("song.mp3", { fileHash: await hashFile(file(1)) });
    updateLibrarySongState(song.id, { chordEdits: [{ op: "set", at: 2, chord: "Bb/D" }], transpose: 5, capo: 3 });
    expect(chords((await matchUpload(file(1), NONE)).saved)).toEqual(["C", "Bb/D", "Am", "F"]);
  });

  it("does not invent an engine for an older song", () => {
    expect(JSON.parse(analysisForSheet(makeAnalysis(), []))).not.toHaveProperty("engine");
  });
});

describe("Use my current song", () => {
  const open = (analysis = makeAnalysis()): OpenSong => ({ ...NONE, fileName: "song.mp3", analysis });

  it("works for an older save without the new fields", async () => {
    kept.file = file(1);
    const r = await currentSong(open());
    expect(r.file.name).toBe("song.mp3");
    expect(JSON.parse(r.saved)).toMatchObject({ fileHash: null, key: "C" });
  });

  it("refuses a kept file that isn't the analysed one", async () => {
    kept.file = file(2);
    await expect(currentSong(open(makeAnalysis({ fileHash: await hashFile(file(1)) })))).rejects.toThrow(/isn't the one/);
  });

  it("says what to do when the file is gone", async () => {
    await expect(currentSong(open())).rejects.toThrow(/Upload it below/);
  });
});
