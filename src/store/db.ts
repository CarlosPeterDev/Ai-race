// Tiny IndexedDB wrapper with an in-memory fallback so the app still works in
// private windows or when storage is blocked.

const DB_NAME = 'ai-race';
const STORES = ['kv', 'brains', 'maps', 'checkpoints'] as const;
export type StoreName = (typeof STORES)[number];

let dbPromise: Promise<IDBDatabase | null> | null = null;
const mem: Record<string, Map<string, any>> = {};
for (const s of STORES) mem[s] = new Map();
export let persistent = true;

function open(): Promise<IDBDatabase | null> {
  if (dbPromise) return dbPromise;
  dbPromise = new Promise((resolve) => {
    try {
      if (typeof indexedDB === 'undefined') throw new Error('no idb');
      const req = indexedDB.open(DB_NAME, 1);
      req.onupgradeneeded = () => {
        const db = req.result;
        for (const s of STORES) if (!db.objectStoreNames.contains(s)) db.createObjectStore(s);
      };
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => {
        persistent = false;
        resolve(null);
      };
      req.onblocked = () => {
        persistent = false;
        resolve(null);
      };
    } catch {
      persistent = false;
      resolve(null);
    }
  });
  return dbPromise;
}

function tx<T>(store: StoreName, mode: IDBTransactionMode, fn: (s: IDBObjectStore) => IDBRequest<T>): Promise<T | undefined> {
  return open().then(
    (db) =>
      new Promise<T | undefined>((resolve) => {
        if (!db) return resolve(undefined);
        try {
          const t = db.transaction(store, mode);
          const r = fn(t.objectStore(store));
          t.oncomplete = () => resolve(r.result);
          t.onerror = () => resolve(undefined);
          t.onabort = () => resolve(undefined);
        } catch {
          resolve(undefined);
        }
      }),
  );
}

export async function dbGet<T = any>(store: StoreName, key: string): Promise<T | undefined> {
  const db = await open();
  if (!db) return mem[store].get(key);
  const v = await tx<T>(store, 'readonly', (s) => s.get(key));
  return v;
}

/** Resolves true once the write is committed. */
export async function dbPut(store: StoreName, key: string, value: any): Promise<boolean> {
  const db = await open();
  if (!db) {
    mem[store].set(key, value);
    return false;
  }
  return new Promise<boolean>((resolve) => {
    try {
      const t = db.transaction(store, 'readwrite');
      t.objectStore(store).put(value, key);
      t.oncomplete = () => resolve(true);
      t.onerror = () => resolve(false);
      t.onabort = () => resolve(false);
    } catch {
      mem[store].set(key, value);
      resolve(false);
    }
  });
}

export async function dbDel(store: StoreName, key: string): Promise<void> {
  const db = await open();
  if (!db) {
    mem[store].delete(key);
    return;
  }
  await tx(store, 'readwrite', (s) => s.delete(key));
}

export async function dbAll<T = any>(store: StoreName): Promise<{ key: string; value: T }[]> {
  const db = await open();
  if (!db) return [...mem[store].entries()].map(([key, value]) => ({ key, value }));
  return new Promise((resolve) => {
    try {
      const out: { key: string; value: T }[] = [];
      const t = db.transaction(store, 'readonly');
      const req = t.objectStore(store).openCursor();
      req.onsuccess = () => {
        const c = req.result;
        if (c) {
          out.push({ key: String(c.key), value: c.value });
          c.continue();
        }
      };
      t.oncomplete = () => resolve(out);
      t.onerror = () => resolve(out);
      t.onabort = () => resolve(out);
    } catch {
      resolve([]);
    }
  });
}

export async function storageEstimate(): Promise<{ used: number; quota: number } | null> {
  try {
    if (navigator.storage?.estimate) {
      const e = await navigator.storage.estimate();
      return { used: e.usage ?? 0, quota: e.quota ?? 0 };
    }
  } catch {
    /* ignore */
  }
  return null;
}

export async function requestPersistence(): Promise<boolean> {
  try {
    if (navigator.storage?.persist) return await navigator.storage.persist();
  } catch {
    /* ignore */
  }
  return false;
}

export const lsGet = <T,>(k: string, d: T): T => {
  try {
    const v = localStorage.getItem(k);
    return v ? (JSON.parse(v) as T) : d;
  } catch {
    return d;
  }
};
export const lsSet = (k: string, v: any) => {
  try {
    localStorage.setItem(k, JSON.stringify(v));
  } catch {
    /* ignore */
  }
};
