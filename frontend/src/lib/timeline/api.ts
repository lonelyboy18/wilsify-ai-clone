/** Timeline backend calls: progressive file/link jobs (REST + Server-Sent Events) and the live socket URL. */
import { API_URL } from "../api";
import { apiFetch, getPublicConfig } from "../publicMode";
import type { TimelineChunk, TimelineEvent } from "./types";

export interface FileJobStart {
  job_id: string;
  events_url: string;
  poll_url: string;
  status: "running" | "completed" | "failed";
  file_name: string;
  warnings: string[];
  first_chunk: TimelineChunk;
}

export interface UrlJobStart {
  job_id: string;
  events_url: string;
  poll_url: string;
  status: string;
}

async function errorMessage(res: Response, fallback: string): Promise<string> {
  try {
    const body = (await res.json()) as { detail?: unknown };
    if (typeof body.detail === "string") return body.detail;
  } catch {
    /* not JSON */
  }
  return res.status === 429 ? "Too many analyses right now. Please wait a moment and try again." : fallback;
}

/** Uploads a file; resolves with the first 15 s of the timeline (the rest streams via the job events). */
export async function startFileTimeline(file: File, signal?: AbortSignal, lyrics = false): Promise<FileJobStart> {
  const body = new FormData();
  body.append("file", file);
  if (lyrics) body.append("lyrics", "true");
  const res = await apiFetch(`${API_URL}/api/timeline/file`, { method: "POST", body, signal });
  if (!res.ok) throw new Error(await errorMessage(res, "Could not analyse that file."));
  return (await res.json()) as FileJobStart;
}

export async function startUrlTimeline(url: string, signal?: AbortSignal, lyrics = false): Promise<UrlJobStart> {
  const res = await apiFetch(`${API_URL}/api/timeline/url`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ url, lyrics }),
    signal,
  });
  if (!res.ok) throw new Error(await errorMessage(res, "Could not start analysing that link."));
  return (await res.json()) as UrlJobStart;
}

/**
 * Follows a job's events from index `after`. Uses Server-Sent Events, and falls back to polling
 * (every second) where EventSource is missing or the connection drops. Returns an unsubscribe.
 */
export function followTimelineJob(jobId: string, after: number, onEvent: (e: TimelineEvent) => void): () => void {
  let next = after;
  let stopped = false;
  let source: EventSource | null = null;
  let timer: ReturnType<typeof setTimeout> | null = null;

  const deliver = (e: TimelineEvent) => {
    next += 1;
    onEvent(e);
  };
  const finished = (e: TimelineEvent) => e.type === "complete" || e.type === "error";

  const poll = async () => {
    if (stopped) return;
    try {
      const res = await apiFetch(`${API_URL}/api/timeline/jobs/${jobId}?after=${next}`);
      if (res.ok) {
        const body = (await res.json()) as { status: string; events: TimelineEvent[] };
        for (const e of body.events) deliver(e);
        if (body.status !== "running") return;
      } else if (res.status === 404) {
        onEvent({ type: "error", code: "expired", message: "This analysis has expired. Please start it again." });
        return;
      }
    } catch {
      /* network blip: try again */
    }
    timer = setTimeout(poll, 1000);
  };

  // An EventSource can't send the sign-in, which public mode asks for.
  if (typeof EventSource === "undefined" || getPublicConfig().publicMode) {
    void poll();
  } else {
    source = new EventSource(`${API_URL}/api/timeline/jobs/${jobId}/events?after=${after}`);
    const handle = (msg: MessageEvent<string>) => {
      const e = JSON.parse(msg.data) as TimelineEvent;
      deliver(e);
      if (finished(e)) source?.close();
    };
    for (const type of ["chunk", "lyrics", "complete", "media", "error"]) source.addEventListener(type, handle as EventListener);
    source.onerror = () => {
      // The server closes the stream when the job ends; anything else: switch to polling.
      source?.close();
      source = null;
      if (!stopped) void poll();
    };
  }

  return () => {
    stopped = true;
    source?.close();
    if (timer) clearTimeout(timer);
  };
}

/** ws(s)://<api host>/ws/live-analyze — same origin as the page unless VITE_API_URL points elsewhere. */
export function liveSocketUrl(): string {
  const base = API_URL || window.location.origin;
  const url = new URL("/ws/live-analyze", base);
  url.protocol = url.protocol === "https:" ? "wss:" : "ws:";
  return url.toString();
}

export function resolvePlaybackUrl(path: string): string {
  return path.startsWith("http") ? path : `${API_URL}${path}`;
}
