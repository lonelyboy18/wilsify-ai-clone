/**
 * The files of the last few analysed songs, kept in this browser (IndexedDB) so the video and sound are
 * still there after a refresh or when a song is reopened. They are never sent anywhere from here.
 * Everything fails quietly: without storage the song just asks for its file again, as before.
 */
const DB = "wilsify-media";
const STORE = "files";
const KEEP = 3;

interface StoredMedia {
  key: string;
  file: Blob;
  savedAt: number;
}

/** Same name and size = same song, before and after it is saved to the Library. */
export function mediaKey(fileName: string, sizeBytes: number | null | undefined): string {
  return `${fileName}|${sizeBytes ?? 0}`;
}

function run<T>(mode: IDBTransactionMode, work: (store: IDBObjectStore) => IDBRequest<T> | void): Promise<T | undefined> {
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
        resolve(request ? request.result : undefined);
      };
      tx.onabort = tx.onerror = () => {
        db.close();
        reject(tx.error);
      };
    };
  });
}

async function quietly<T>(work: () => Promise<T>): Promise<T | undefined> {
  if (typeof indexedDB === "undefined") return undefined;
  try {
    return await work();
  } catch {
    return undefined; // private mode, or the browser is out of space
  }
}

export async function rememberMedia(key: string, file: Blob): Promise<void> {
  await quietly(async () => {
    const all = ((await run("readonly", (s) => s.getAll())) ?? []) as StoredMedia[];
    const old = all.filter((m) => m.key !== key).sort((a, b) => b.savedAt - a.savedAt).slice(KEEP - 1);
    // Make room first: videos can be 100 MB each.
    if (old.length) await run("readwrite", (s) => old.forEach((m) => s.delete(m.key)));
    await run("readwrite", (s) => s.put({ key, file, savedAt: Date.now() } satisfies StoredMedia));
  });
}

export async function recallMedia(key: string): Promise<Blob | null> {
  const found = await quietly(() => run("readonly", (s) => s.get(key) as IDBRequest<StoredMedia | undefined>));
  return found?.file ?? null;
}

export async function forgetMedia(key: string): Promise<void> {
  await quietly(() => run("readwrite", (s) => s.delete(key)));
}

export async function clearMedia(): Promise<void> {
  await quietly(() => run("readwrite", (s) => s.clear()));
}
