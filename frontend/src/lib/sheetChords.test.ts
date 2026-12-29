import { describe, expect, it } from "vitest";
import { mergeSongChords, placeChords, updateFromSong, type SongLink } from "./sheetChords";
import type { SheetChord, SheetModel } from "./sheetEdit";

/** "C0-4 G4-8" */
const list = (text: string): SheetChord[] =>
  text.split(" ").filter(Boolean).map((c) => {
    const [, name, a, b] = /^([A-G][^\d]*)(\d+)-(\d+)$/.exec(c)!;
    return { name, start: +a, end: +b };
  });
const text = (chords: SheetChord[]) => chords.map((c) => `${c.name}${c.start}-${c.end}`).join(" ");
const merge = (sheet: string, placed: string, before: string, after: string) => {
  const r = mergeSongChords(list(sheet), list(placed), list(before), list(after));
  return [text(r.chords), text(r.placed)];
};

describe("the song's corrections in a sheet", () => {
  const song = "C0-4 G4-8 Am8-12 F12-16";

  it("only the corrected chord changes", () => {
    expect(merge(song, song, song, "C0-4 Em4-8 Am8-12 F12-16")).toEqual(["C0-4 Em4-8 Am8-12 F12-16", "C0-4 Em4-8 Am8-12 F12-16"]);
  });
  it("chords renamed, added or removed on the sheet stay", () => {
    expect(merge("Cm0-4 G4-6 D6-8 F12-16", song, song, "C0-4 G4-8 Am8-12 Dm12-16")[0]).toBe("Cm0-4 G4-6 D6-8 Dm12-16");
  });
  it("where both changed the same chord, the sheet's own chord wins, and the song's is remembered", () => {
    const [chords, placed] = merge("C0-4 D4-8 Am8-12 F12-16", song, song, "C0-4 Em4-8 Am8-12 F12-16");
    expect(chords).toBe("C0-4 D4-8 Am8-12 F12-16");
    expect(placed).toBe("C0-4 Em4-8 Am8-12 F12-16");
  });
  it("a chord split, moved or removed in the song", () => {
    expect(merge(song, song, song, "C0-4 G4-6 D6-8 Am8-12 F12-16")[0]).toBe("C0-4 G4-6 D6-8 Am8-12 F12-16");
    expect(merge(song, song, song, "C0-2 G2-8 Am8-12 F12-16")[0]).toBe("C0-2 G2-8 Am8-12 F12-16");
    expect(merge(song, song, song, "C0-8 Am8-12 F12-16")[0]).toBe("C0-8 Am8-12 F12-16");
  });
  it("undoing the correction brings the first chord back", () => {
    const fixed = "C0-4 Em4-8 Am8-12 F12-16";
    expect(merge(fixed, fixed, fixed, song)).toEqual([song, song]);
  });
  it("places where the server's sheet differs a little stay as the server made them", () => {
    expect(merge("C0-5 G5-8 Am8-12", "C0-5 G5-8 Am8-12", "C0-4 G4-8 Am8-12", "C0-4 G4-8 Dm8-12")[0]).toBe("C0-5 G5-8 Dm8-12");
  });
});

it("chords stand on the sheet's own beats, also after a pick-up bar and with a tempo that moves", () => {
  const beats: [number, number][] = [[4, 0.5], [5, 1], [6, 1.5], [7, 2.1], [8, 2.7]];
  expect(text(placeChords(JSON.stringify([{ chord: "C", start: 0, end: 0.5 }, { chord: "G?", start: 0.5, end: 1.49 }, { chord: "N", start: 1.49, end: 2.1 }, { chord: "Am", start: 2.1, end: 3.9 }]), beats))).toBe("C3-4 G4-6 Am7-10");
});

it("notes are never touched", () => {
  const model = { bpm: 60, beatsPerBar: 4, key: "C Major", title: "x", notes: [{ start: 0, end: 1, midi: 61 }], chords: list("C0-4"), beatTimes: [[0, 0], [4, 4]] } as SheetModel;
  const link: SongLink = { hash: "h", fileName: "a", from: JSON.stringify([{ chord: "C", start: 0, end: 4 }]), placed: model.chords };
  const next = updateFromSong(model, link, JSON.stringify([{ chord: "Am", start: 0, end: 4 }]));
  expect(next.model.notes).toBe(model.notes);
  expect(text(next.model.chords)).toBe("Am0-4");
  expect(updateFromSong(next.model, next.link, next.link.from).model.chords).toEqual(next.model.chords);
});
