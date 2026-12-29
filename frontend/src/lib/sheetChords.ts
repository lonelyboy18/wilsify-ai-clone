/**
 * A sheet's chords and the song's own chords. A sheet is made with the chords the song had then; when the user corrects a
 * chord later, only what changed in the song is put into the sheet, so chords that were changed on the sheet itself stay.
 */
import type { AnalysisResult } from "./api";
import { getLibrary } from "./library";
import type { SheetChord, SheetModel } from "./sheetEdit";
import { analysisForSheet, editsOf, type OpenSong } from "./sheetSource";

type Beats = NonNullable<SheetModel["beatTimes"]>;

/** The song a sheet was made from, and the chords it gave. */
export interface SongLink {
  hash: string | null;
  fileName: string;
  /** The song's chords (`chordsOf`) that are in the sheet now. */
  from: string;
  /** Those chords as they stood in the sheet before any change made on the sheet. */
  placed: SheetChord[];
}

/** The chords of an analysis made ready for a sheet (`analysisForSheet`), as text that can be compared. */
export const chordsOf = (saved: string) => JSON.stringify((JSON.parse(saved) as Pick<AnalysisResult, "chordTimeline">).chordTimeline);

/** A half goes to the even beat, as on the server. */
const round = (x: number) => (Math.abs(x % 1) === 0.5 ? 2 * Math.round(x / 2) : Math.round(x));

/** The song's chords on the sheet's beats, the way the server places them. */
export function placeChords(chords: string, beats: Beats): SheetChord[] {
  const quarter = (t: number) => {
    let i = beats.findIndex(([, s]) => s > t);
    i = i < 0 ? beats.length - 1 : Math.max(1, i);
    const [[q0, t0], [q1, t1]] = [beats[i - 1], beats[i]];
    return Math.max(0, round(q0 + ((t - t0) / (t1 - t0 || 1)) * (q1 - q0)));
  };
  const out: SheetChord[] = [];
  for (const c of JSON.parse(chords) as AnalysisResult["chordTimeline"]) {
    const [start, end, name] = [quarter(c.start), quarter(c.end), c.chord.replace(/\?$/, "")];
    const last = out[out.length - 1];
    if (end <= start || !/^[A-G]/.test(name)) continue;
    if (last?.name === name && start <= last.end) last.end = Math.max(last.end, end);
    else out.push({ start, end, name });
  }
  return out;
}

/** The sheet's chords with the song's changes from `placed` ... in them, and `placed` brought up to date. */
export function mergeSongChords(sheet: SheetChord[], placed: SheetChord[], before: SheetChord[], after: SheetChord[]): { chords: SheetChord[]; placed: SheetChord[] } {
  const cuts = [...new Set([sheet, placed, before, after].flat().flatMap((c) => [c.start, c.end]))].sort((a, b) => a - b);
  const at = (list: SheetChord[], q: number) => list.find((c) => c.start <= q && q < c.end);
  const chords: SheetChord[] = [];
  const now: SheetChord[] = [];
  /** The same name twice in a row on the sheet is written twice on purpose. */
  const twice = new Set(sheet.filter((c) => sheet.some((d) => d.end === c.start && d.name === c.name)).map((c) => c.start));
  const add = (list: SheetChord[], from: SheetChord | undefined, start: number, end: number) => {
    const last = list[list.length - 1];
    if (!from) return;
    if (last && last.end === start && last.name === from.name && !twice.has(start)) last.end = end;
    else list.push({ start, end, name: from.name });
  };
  for (let i = 0; i + 1 < cuts.length; i++) {
    const [a, b] = [cuts[i], cuts[i + 1]];
    const [mine, song, was, is] = [at(sheet, a), at(placed, a), at(before, a), at(after, a)];
    const current = was?.name !== is?.name ? is : song;
    add(now, current, a, b);
    add(chords, mine?.name !== song?.name ? mine : was?.name !== is?.name ? is : mine, a, b);
  }
  return { chords, placed: now };
}

/** The sheet with the song's chords as they are now (`chords` from `songChordsNow`). Notes are never touched. */
export function updateFromSong(model: SheetModel, link: SongLink, chords: string): { model: SheetModel; link: SongLink } {
  const beats = model.beatTimes ?? [];
  const merged = mergeSongChords(model.chords, link.placed, placeChords(link.from, beats), placeChords(chords, beats));
  return { model: { ...model, chords: merged.chords }, link: { ...link, from: chords, placed: merged.placed } };
}

/** The link for a sheet that was just made or opened. Null when it can't be kept up to date with a song. */
export function linkToSong(model: SheetModel | null | undefined, saved: string | null | undefined, fileName: string, placed?: SheetChord[]): SongLink | null {
  if (!model || !saved || (model.beatTimes?.length ?? 0) < 2) return null;
  const { fileHash } = JSON.parse(saved) as { fileHash?: string | null };
  return { hash: fileHash ?? null, fileName, from: chordsOf(saved), placed: placed ?? model.chords };
}

/** The song's chords as they are now, with every correction. Null when the song isn't here any more. */
export function songChordsNow(link: SongLink, open: OpenSong): string | null {
  const same = (hash: string | null | undefined, name: string | null) => (link.hash ? hash === link.hash : !hash && name === link.fileName);
  // The open song first, as when a sheet is made.
  if (open.analysis && same(open.analysis.fileHash, open.fileName)) return chordsOf(analysisForSheet(open.analysis, editsOf(open)));
  const item = getLibrary().find((s) => same(s.analysis.fileHash, s.fileName));
  return item ? chordsOf(analysisForSheet(item.analysis, item.chordEdits ?? [])) : null;
}
