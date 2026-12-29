/** Sheets, sheet photos and guitar notes: the server makes all three as "sheet" jobs. */
import { API_URL } from "../apiUrl";
import { fromSheet, saveNotes } from "../guitar/notes";
import { apiFetch } from "../publicMode";
import { fileOf } from "./analysisJob";
import { defineJob, JobFailure, keptFor, LOST, type Runner } from "./store";

export interface SheetProgress {
  stage: string;
  percent: number;
  elapsed: number;
  eta: number;
}

const POLL_MS = 600;
/** Questions in a row without an answer (about 12 s) before giving up. */
const MISSES = 20;
export const SERVER_SILENT = "The server stopped answering, so this wasn't finished. Please try again.";

type Answer = { status?: string; stage?: string; percent?: number; elapsed?: number; eta?: number; eta_seconds?: number; error?: string | null; result?: Record<string, unknown> | null };

/** Waits for a sheet the server is making. Cancel (the signal) stops it there too. `known`: the server has had this job. */
export async function followSheet(jobId: string, onProgress: (p: SheetProgress) => void, signal: AbortSignal, known = false): Promise<Record<string, unknown>> {
  const url = `${API_URL}/api/sheet/progress/${jobId}`;
  try {
    for (let missed = 0; ; ) {
      const res = await apiFetch(url, { signal }).catch(() => null);
      const job = res?.ok ? ((await res.json().catch(() => null)) as Answer | null) : null;
      signal.throwIfAborted();
      // A restarted server answers "waiting" for a job that it doesn't know.
      if (res?.status === 404 || (known && job?.status === "waiting")) throw new JobFailure("lost", LOST);
      if (!job && ++missed >= MISSES) throw new JobFailure("network", SERVER_SILENT);
      if (job) {
        missed = 0;
        known ||= job.status !== "waiting";
        if (job.status === "failed") throw new JobFailure("server", job.error || "The sheet couldn't be made.");
        if (job.status === "completed" && job.result) return job.result;
        if (job.stage) onProgress({ stage: job.stage, percent: job.percent ?? 0, elapsed: job.elapsed ?? 0, eta: job.eta_seconds ?? job.eta ?? 0 });
      }
      await new Promise((r) => setTimeout(r, POLL_MS));
      signal.throwIfAborted();
    }
  } catch (e) {
    if (signal.aborted && signal.reason !== "reload") void apiFetch(url, { method: "DELETE" }).catch(() => undefined);
    throw e;
  }
}

export interface SheetJobData extends Record<string, unknown> {
  /** Address of the request that starts it, after the server's own address. */
  path: string;
  /** Text fields sent with the file. */
  fields: Record<string, string>;
  size?: number;
  type?: string;
  scan?: boolean;
  /** Guitar notes: where they are kept, for the Analysis page and the Sheet page. */
  notesKey?: string | null;
  saved?: string | null;
  analysisNote?: string | null;
}

/** The server's names for its steps, as the pages say them. */
const STEPS: Record<string, string> = {
  audio: "Reading the recording", analysis: "Using this song's beats and chords", vocals: "Listening for the voice", melody: "Finding the melody",
  guitar: "Listening for the guitar", notes: "Finding every note", strings: "Choosing strings and frets", stems: "Listening to each instrument",
  detect: "Finding the instrument", arrange: "Arranging the notes", score: "Writing the sheet", render: "Writing the sheet", ocr: "Reading the text", omr: "Reading the notes", enrich: "Adding the chords",
};

const makeSheet: Runner = async (job, { signal, update }) => {
  const data = job.data as unknown as SheetJobData;
  let serverId = job.serverId;
  if (!serverId) {
    const file = data.fields.url ? null : await fileOf(job);
    if (!file && !data.fields.url) throw new JobFailure("file", "This device no longer has the file. Choose it again to start over.");
    const form = new FormData();
    if (file) form.append("file", file);
    for (const [name, value] of Object.entries(data.fields)) form.append(name, value);
    const res = await apiFetch(`${API_URL}${data.path}`, { method: "POST", body: form, signal });
    const start = (await res.json().catch(() => null)) as { job_id?: string; detail?: string } | null;
    if (!res.ok || !start?.job_id) throw new JobFailure("server", start?.detail ?? `Server error (${res.status}).`);
    serverId = start.job_id;
    update({ serverId });
  }
  const result = await followSheet(serverId, (p) => update({ percent: p.percent, detail: STEPS[p.stage] ?? "Starting", view: p }), signal, Boolean(job.serverId));
  if (data.notesKey && result.model) await saveNotes(data.notesKey, fromSheet(result, data.saved ?? null));
  return result;
};
defineJob("sheet", makeSheet);
defineJob("notes", makeSheet);

export const sheetFile = (id: string) => keptFor<File>(id);
