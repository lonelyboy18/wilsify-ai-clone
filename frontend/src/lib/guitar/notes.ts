/**
 * The guitar notes of a song: made once by the server's Guitar TAB code, then kept in this browser (IndexedDB) and shared
 * by the Analysis page and the Sheet page, so both always show the same notes and the same corrections. They never touch
 * the song's analysis or its chords.
 */
import { chordsOf, mergeSongChords, placeChords } from "../sheetChords";
import type { SheetChord, SheetModel } from "../sheetEdit";
import { supabase } from "../supabase";

export interface GuitarNotes {
  model: SheetModel;
  /** The rest of what /api/sheet/generate answered, for the Sheet page. */
  sheet: Record<string, unknown>;
  /** The recording sounds like a full band: the notes may be wrong. null = couldn't tell. */
  fullBand: boolean | null;
  /** Someone sings: the voice may be mixed in. */
  singing: boolean | null;
  /** The song's chords when the sheet's chords were last set from them. */
  chordsFrom?: string;
  /** Those chords on the sheet's beats, before any change made on the sheet. */
  songChords?: SheetChord[];
}

// ── storage ────────────────────────────────────────────────────────────────

const DB = "wilsify-notes";
const STORE = "notes";
/** Used where IndexedDB is missing or full: the notes then last until the page is closed. */
const memory = new Map<string, GuitarNotes>();

async function run<T>(mode: IDBTransactionMode, work: (s: IDBObjectStore) => IDBRequest<T>): Promise<T | undefined> {
  if (typeof indexedDB === "undefined") return undefined;
  return new Promise((resolve, reject) => {
    const open = indexedDB.open(DB, 1);
    open.onupgradeneeded = () => open.result.createObjectStore(STORE);
    open.onerror = () => reject(open.error);
    open.onsuccess = () => {
      const db = open.result;
      const tx = db.transaction(STORE, mode);
      const request = work(tx.objectStore(STORE));
      tx.oncomplete = () => {
        db.close();
        resolve(request.result);
      };
      tx.onabort = tx.onerror = () => {
        db.close();
        reject(tx.error);
      };
    };
  });
}

/** The song's own key: its file's fingerprint (older saves: name and size), kept apart for each account. */
export async function notesKey(song: { fileHash?: string | null; fileName: string; fileSizeBytes?: number }): Promise<string> {
  const { data } = await supabase.auth.getSession();
  return `${data.session?.user?.id ?? ""}|${song.fileHash || `${song.fileName}|${song.fileSizeBytes ?? 0}`}`;
}

export async function loadNotes(key: string): Promise<GuitarNotes | null> {
  try {
    return (await run("readonly", (s) => s.get(key) as IDBRequest<GuitarNotes | undefined>)) ?? memory.get(key) ?? null;
  } catch {
    return memory.get(key) ?? null;
  }
}

export async function saveNotes(key: string, notes: GuitarNotes): Promise<void> {
  memory.set(key, notes);
  try {
    await run("readwrite", (s) => s.put(notes, key));
  } catch {
    // private window or full disk: `memory` still has them
  }
}

export async function forgetNotes(key: string): Promise<void> {
  memory.delete(key);
  await run("readwrite", (s) => s.delete(key)).catch(() => undefined);
}

export async function clearNotes(): Promise<void> {
  memory.clear();
  await run("readwrite", (s) => s.clear()).catch(() => undefined);
}

// ── what a finished job gives ──────────────────────────────────────────────

type SheetAnswer = { model?: SheetModel; fullBand?: boolean | null; singing?: boolean | null } & Record<string, unknown>;

/** What is kept of a finished Guitar TAB job. */
export function fromSheet(result: SheetAnswer, savedAnalysis: string | null): GuitarNotes {
  const { model, fullBand, singing, ...sheet } = result;
  return { model: model!, sheet, fullBand: fullBand ?? null, singing: singing ?? null, ...(savedAnalysis ? { chordsFrom: chordsOf(savedAnalysis), songChords: model!.chords } : {}) };
}

// ── the sheet's chords ─────────────────────────────────────────────────────

/**
 * Saved notes with the song's chords as they are now, in case the user corrected some since the notes were made. Chords
 * changed on the sheet itself stay. (Notes made before Dec 2026 don't say which those are, so all their chords follow the song.)
 */
export function withCurrentChords(notes: GuitarNotes, savedAnalysis: string | null): GuitarNotes {
  const beats = notes.model.beatTimes ?? [];
  const chordsFrom = savedAnalysis ? chordsOf(savedAnalysis) : notes.chordsFrom;
  if (!chordsFrom || chordsFrom === notes.chordsFrom || beats.length < 2) return notes;
  const after = placeChords(chordsFrom, beats);
  if (!notes.songChords || !notes.chordsFrom) return { ...notes, chordsFrom, songChords: after, model: { ...notes.model, chords: after } };
  const { chords, placed } = mergeSongChords(notes.model.chords, notes.songChords, placeChords(notes.chordsFrom, beats), after);
  return { ...notes, chordsFrom, songChords: placed, model: { ...notes.model, chords } };
}
