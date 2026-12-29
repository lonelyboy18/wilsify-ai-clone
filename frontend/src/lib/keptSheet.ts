/**
 * The sheet that is open on the Sheet page, with its edits and their undo. Kept in memory while another page is open (for
 * example to correct a chord), and saved in this browser (IndexedDB) after every change, so a refresh doesn't lose it.
 * Each browser tab has its own; a new tab starts with the sheet that was changed last. Never sent anywhere from here.
 */
import type { GuitarNotes } from "./guitar/notes";
import type { SongLink } from "./sheetChords";
import type { SheetModel } from "./sheetEdit";
import { supabase } from "./supabase";

export interface SheetState {
  model: SheetModel;
  link: SongLink | null;
}
export interface KeptSheet<Sheet = unknown> {
  sheet: Sheet;
  model: SheetModel | null;
  link: SongLink | null;
  history: SheetState[];
  leftHand: string;
  transpose: number;
  /** What is drawn, for a sheet without a model. */
  shown: string;
  sharedNotes: { key: string; notes: GuitarNotes } | null;
}

let kept: KeptSheet | null = null;
export const keptSheet = <Sheet>() => kept as KeptSheet<Sheet> | null;

/** Another user is here: what is in memory isn't theirs. (What is saved carries its owner.) */
export const dropSheet = () => void ((kept = null), (waiting = null));

// ── in this browser ────────────────────────────────────────────────────────

const DB = "wilsify-sheet";
const STORE = "open";
const TAB = "wilsify.tab";
const KEEP = 3;

interface Saved {
  key: string;
  owner: string;
  savedAt: number;
  /** null = the tab's sheet can't be saved, and an older one shouldn't come back in its place. */
  kept: KeptSheet | null;
}

function run<T>(mode: IDBTransactionMode, work: (store: IDBObjectStore) => IDBRequest<T>): Promise<T> {
  return new Promise((resolve, reject) => {
    const open = indexedDB.open(DB, 1);
    open.onupgradeneeded = () => open.result.createObjectStore(STORE, { keyPath: "key" });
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

function tab(): string {
  const id = sessionStorage.getItem(TAB) ?? crypto.randomUUID();
  sessionStorage.setItem(TAB, id);
  return id;
}
const owner = async () => (await supabase.auth.getSession()).data.session?.user?.id;

let waiting: { kept: KeptSheet | null } | null = null;
let writing = false;

async function write() {
  if (writing) return;
  writing = true;
  try {
    while (waiting) {
      const user = await owner();
      const now = waiting as { kept: KeptSheet | null } | null; // signing out meanwhile empties it
      waiting = null;
      if (!user || !now) continue;
      const key = `${user}|${tab()}`;
      await run("readwrite", (s) => s.put({ key, owner: user, savedAt: Date.now(), kept: now.kept } satisfies Saved));
      const old = (await run<Saved[]>("readonly", (s) => s.getAll())).sort((a, b) => b.savedAt - a.savedAt).slice(KEEP);
      for (const o of old) await run("readwrite", (s) => s.delete(o.key));
    }
  } catch {
    // private window or full disk: the sheet then lasts until a refresh
  } finally {
    writing = false;
  }
}

/** Called after every change. The song's file isn't saved: it can be 100 MB, and the sheet doesn't need it. */
export function keepSheet<Sheet extends { sourceFile?: File }>(k: KeptSheet<Sheet> | null) {
  kept = k;
  waiting = { kept: k && { ...k, sheet: { ...k.sheet, sourceFile: undefined } } };
  void write();
}

/** The sheet from before a refresh: this tab's own, or in a new tab the one that was changed last. */
export async function savedSheet<Sheet>(): Promise<KeptSheet<Sheet> | null> {
  try {
    const user = await owner();
    if (!user) return null;
    const mine = (await run<Saved[]>("readonly", (s) => s.getAll())).filter((s) => s.owner === user);
    const found = mine.find((s) => s.key === `${user}|${tab()}`) ?? mine.sort((a, b) => b.savedAt - a.savedAt)[0];
    return (found?.kept ?? null) as KeptSheet<Sheet> | null;
  } catch {
    return null;
  }
}

/** Signing out, or "Delete my data": nothing of it stays in this browser. */
export async function forgetSheets(): Promise<void> {
  dropSheet();
  await run("readwrite", (s) => s.clear()).catch(() => undefined);
}
