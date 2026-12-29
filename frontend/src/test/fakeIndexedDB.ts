/** The little of IndexedDB that the app uses, for tests (jsdom has none). Like the real one it stores copies, and refuses what can't be copied. */
export function installFakeIndexedDB() {
  const databases = new Map<string, Map<string, Map<string, unknown>>>();
  const later = (work: () => void) => void setTimeout(work, 0);
  const open = (name: string) => {
    const fresh = !databases.has(name);
    const stores = databases.get(name) ?? new Map<string, Map<string, unknown>>();
    databases.set(name, stores);
    const db = {
      close: () => {},
      createObjectStore: (store: string) => void stores.set(store, new Map()),
      transaction: (store: string) => {
        const rows = stores.get(store)!;
        const tx: Record<string, unknown> = {};
        const answer = (result: unknown) => ({ result: structuredClone(result) });
        tx.objectStore = () => ({
          put: (value: { key: string }, key?: string) => (rows.set(key ?? value.key, structuredClone(value)), answer(undefined)),
          get: (key: string) => answer(rows.get(key)),
          getAll: () => answer([...rows.values()]),
          delete: (key: string) => (rows.delete(key), answer(undefined)),
          clear: () => (rows.clear(), answer(undefined)),
        });
        later(() => (tx.oncomplete as () => void)());
        return tx;
      },
    };
    const request: Record<string, unknown> = { result: db };
    later(() => {
      if (fresh) (request.onupgradeneeded as () => void)();
      (request.onsuccess as () => void)();
    });
    return request;
  };
  Object.defineProperty(globalThis, "indexedDB", { configurable: true, writable: true, value: { open } });
  return { rows: (name: string, store: string) => [...(databases.get(name)?.get(store)?.values() ?? [])], remove: () => void Reflect.deleteProperty(globalThis, "indexedDB") };
}
