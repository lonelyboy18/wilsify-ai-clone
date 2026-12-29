/**
 * Public mode (backend services/public_mode.py): what the website hides and sends when the server is open to everyone.
 *
 * The server refuses everything on its own; hiding it here only keeps people from pressing buttons that can't work.
 * With the mode off, `apiFetch` is plain `fetch` and nothing on the pages changes.
 */
import { useSyncExternalStore } from "react";
import { API_URL } from "./apiUrl";
import { supabase } from "./supabase";

export interface PublicConfig {
  publicMode: boolean;
  links: boolean;
  lyrics: boolean;
  stems: boolean;
  /** The vocals sheet and the piano lead sheet. */
  melodySheets: boolean;
  /** Listening to another browser tab on the Timeline page. */
  tabAudio: boolean;
  termsVersion: string;
  /** Hours a song stays on the server after its last use, and at most after the upload. */
  keepHours: number;
  maxHours: number;
}

const OFF: PublicConfig = { publicMode: false, links: true, lyrics: true, stems: true, melodySheets: true, tabAudio: true, termsVersion: "", keepHours: 2, maxHours: 6 };
const CLOSED: PublicConfig = { ...OFF, publicMode: true, links: false, lyrics: false, stems: false, melodySheets: false, tabAudio: false };
const RIGHTS_KEY = "wilsify:rights-terms";
const RETRY_MS = 5000;

// Until the server has answered, a built website assumes the strict mode; the dev server and tests assume it is off.
let config: PublicConfig = import.meta.env.PROD ? CLOSED : OFF;
const listeners = new Set<() => void>();

export const getPublicConfig = () => config;

export function setPublicConfig(next: Partial<PublicConfig>) {
  config = { ...OFF, ...next };
  listeners.forEach((l) => l());
}

export function usePublicConfig(): PublicConfig {
  return useSyncExternalStore((cb) => {
    listeners.add(cb);
    return () => listeners.delete(cb);
  }, getPublicConfig);
}

/** Asks the server which mode it is in, and keeps asking while it can't be reached. */
export async function loadPublicConfig(): Promise<void> {
  try {
    const res = await fetch(`${API_URL}/api/config`);
    if (res.ok) return setPublicConfig((await res.json()) as PublicConfig);
    if (res.status === 404) return setPublicConfig(OFF); // a backend from before public mode
  } catch {
    // not reachable yet
  }
  setTimeout(() => void loadPublicConfig(), RETRY_MS);
}

/** Remembers that the user ticked "I have the right to use this file" for the current terms. Each new file asks again. */
export function confirmRights() {
  try {
    localStorage.setItem(RIGHTS_KEY, config.termsVersion);
  } catch {
    // private window: the server will ask for the tick
  }
}

function rightsVersion(): string | null {
  try {
    return localStorage.getItem(RIGHTS_KEY);
  } catch {
    return null;
  }
}

export async function accessToken(): Promise<string> {
  const { data } = await supabase.auth.getSession();
  return data.session?.access_token ?? "";
}

async function publicHeaders(): Promise<Record<string, string>> {
  const rights = rightsVersion();
  return { Authorization: `Bearer ${await accessToken()}`, ...(rights ? { "X-Rights-Confirmed": rights } : {}) };
}

/** Pages that list the songs on the server listen for this. */
export const UPLOADS_CHANGED = "wilsify:uploads-changed";
const uploadsChanged = () => window.dispatchEvent(new Event(UPLOADS_CHANGED));

/** `fetch` for our own server. In public mode it adds the sign-in and the rights tick, as headers and never in the address. */
export async function apiFetch(url: string, init?: RequestInit): Promise<Response> {
  if (!config.publicMode) return init ? fetch(url, init) : fetch(url);
  const headers = new Headers(init?.headers);
  for (const [name, value] of Object.entries(await publicHeaders())) headers.set(name, value);
  const res = await fetch(url, { ...init, headers });
  if (res.ok && init?.body instanceof FormData) uploadsChanged();
  return res;
}

/** The same for an XMLHttpRequest that has been opened (uploads that show their progress). */
export function apiSend(xhr: XMLHttpRequest, body: FormData, signal?: AbortSignal) {
  if (!config.publicMode) {
    xhr.send(body);
    return;
  }
  const loaded = xhr.onload;
  xhr.onload = (e) => {
    uploadsChanged();
    loaded?.call(xhr, e);
  };
  void publicHeaders().then((headers) => {
    // Cancelled while the sign-in was being read: aborting an unsent request fires no event of its own.
    if (signal?.aborted) return xhr.onabort?.(new ProgressEvent("abort"));
    for (const [name, value] of Object.entries(headers)) xhr.setRequestHeader(name, value);
    xhr.send(body);
  });
}
