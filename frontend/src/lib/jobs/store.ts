/**
 * Work that the server does for a song (analysis, sheets, guitar notes, stems, lyrics). It belongs to the app, not to the
 * page that started it: it goes on while other pages are open, and after a refresh it is found again by its server id.
 *
 * What a job needs for that is kept in sessionStorage. Files and results are only in memory.
 */
import { dropSheet, forgetSheets } from "../keptSheet";
import { useEffect, useSyncExternalStore } from "react";

export type JobKind = "analysis" | "sheet" | "notes" | "stems" | "lyrics";

export interface JobError {
  /** What went wrong; the analysis uses its AnalysisErrorKind, and "lost" = the server no longer knows the job. */
  kind: string;
  message: string;
}

export interface Job {
  id: string;
  kind: JobKind;
  /** The song's file name. */
  name: string;
  status: "running" | "ready" | "failed";
  percent: number | null;
  detail: string;
  /** The server's own id, once it has taken the job. */
  serverId?: string;
  error?: JobError;
  /** The user has seen the finished result on its page. */
  seen?: boolean;
  /** How far it is, in this kind's own words, for the page that shows it large. */
  view?: unknown;
  /** What this kind needs to go on after a refresh, to try again and to open the result (plain JSON). */
  data: Record<string, unknown>;
}

export interface JobControl {
  signal: AbortSignal;
  /** The job as it is now. */
  job: () => Job;
  update: (patch: Partial<Pick<Job, "name" | "percent" | "detail" | "serverId" | "view">> & { data?: Record<string, unknown> }) => void;
}

/** Runs a job to its end, or goes on with one that has a `serverId`. Its answer is kept in memory for whoever opens it. */
export type Runner = (job: Job, control: JobControl) => Promise<unknown>;

export class JobFailure extends Error {
  readonly kind: string;
  constructor(kind: string, message: string) {
    super(message);
    this.kind = kind;
  }
}

export const LOST = "The server was restarted, so this wasn't finished. Press \u201cTry again\u201d.";

const KEY = "wilsify.jobs";
const runners = new Map<JobKind, Runner>();
const running = new Map<string, AbortController>();
const results = new Map<string, unknown>();
/** Files and other things that can't be stored, by job. */
const memory = new Map<string, unknown>();
let owner = "";
let jobs: Job[] = [];
let shown: readonly string[] = [];
let storageWorks = true;
const listeners = new Set<() => void>();

export function defineJob(kind: JobKind, runner: Runner) {
  runners.set(kind, runner);
}

function publish(next: Job[], store = true) {
  jobs = next;
  if (store) {
    try {
      if (jobs.length) sessionStorage.setItem(KEY, JSON.stringify({ owner, jobs }));
      else sessionStorage.removeItem(KEY);
      storageWorks = true;
    } catch {
      storageWorks = false; // private window or full: the jobs then last until a refresh
    }
  }
  listeners.forEach((l) => l());
}

const patch = (id: string, change: Partial<Job>, store = true) => publish(jobs.map((j) => (j.id === id ? { ...j, ...change } : j)), store);

async function run(id: string) {
  const job = jobs.find((j) => j.id === id);
  if (!job) return;
  running.get(id)?.abort();
  const controller = new AbortController();
  running.set(id, controller);
  const mine = () => running.get(id) === controller && !controller.signal.aborted;
  const update: JobControl["update"] = ({ data, ...change }) => {
    const now = jobs.find((j) => j.id === id);
    // The percentage changes many times a second; only what a refresh needs is written down.
    if (now && mine()) patch(id, { ...change, ...(data ? { data: { ...now.data, ...data } } : {}) }, Boolean(data || change.serverId || change.name));
  };
  try {
    const runner = runners.get(job.kind);
    if (!runner) throw new Error("This can't be continued.");
    const result = await runner(job, { signal: controller.signal, update, job: () => jobs.find((j) => j.id === id) ?? job });
    if (!mine()) return;
    results.set(id, result);
    patch(id, { status: "ready", percent: 100, error: undefined });
  } catch (e) {
    if (!mine()) return;
    patch(id, { status: "failed", error: { kind: e instanceof JobFailure ? e.kind : "server", message: e instanceof Error && e.message ? e.message : "Something went wrong." } });
  } finally {
    if (running.get(id) === controller) running.delete(id);
  }
}

/** Starts a job at once and returns its id. `kept` is held in memory for the runner (see `keptFor`). */
export function startJob(kind: JobKind, name: string, data: Record<string, unknown> = {}, kept?: unknown): string {
  const id = `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 8)}`;
  if (kept !== undefined) memory.set(id, kept);
  publish([...jobs, { id, kind, name, status: "running", percent: 0, detail: "", data }]);
  void run(id);
  return id;
}

export const keptFor = <T>(id: string) => memory.get(id) as T | undefined;
export const keepFor = (id: string, value: unknown) => void memory.set(id, value);
export const resultOf = <T>(id: string) => results.get(id) as T | undefined;

function remove(id: string) {
  const controller = running.get(id);
  running.delete(id);
  controller?.abort(); // the runner tells the server
  results.delete(id);
  memory.delete(id);
}

/** Cancel, or take a finished one off the list. */
export function dismissJob(id: string) {
  remove(id);
  publish(jobs.filter((j) => j.id !== id));
}

/** Runs a failed job again from its start. */
export function retryJob(id: string) {
  patch(id, { status: "running", percent: 0, detail: "", error: undefined, serverId: undefined, view: undefined });
  void run(id);
}

/** The app opened for this user: goes on with this user's jobs from before the refresh, and drops anybody else's. */
export function resumeJobs(user: string) {
  let saved: Job[] | null = null;
  try {
    const raw = sessionStorage.getItem(KEY);
    const found = raw ? (JSON.parse(raw) as { owner?: string; jobs?: Job[] }) : null;
    saved = found?.owner === user && Array.isArray(found.jobs) ? found.jobs.filter((j) => j && runners.has(j.kind) && typeof j.id === "string" && !(j.seen && j.kind !== "stems")) : [];
  } catch {
    saved = [];
  }
  if (!storageWorks && owner === user) saved = jobs;
  if (owner !== user) dropSheet();
  const known = new Map(jobs.map((j) => [j.id, j]));
  jobs.filter((j) => !saved.some((s) => s.id === j.id)).forEach((j) => remove(j.id));
  owner = user;
  publish(saved.map((s) => known.get(s.id) ?? s));
  jobs.filter((j) => j.status === "running" && !running.has(j.id)).forEach((j) => void run(j.id));
}

/** Signing out: nothing of this user goes on. */
export function endAllJobs() {
  void forgetSheets();
  jobs.forEach((j) => remove(j.id));
  publish([]);
}

/** The page shows this job by itself, so the bar doesn't show it as well. Once finished and seen, the bar never shows it again. */
export function useShownHere(job: Job | null | undefined) {
  const id = job?.id;
  const over = job?.status === "ready";
  useEffect(() => {
    if (!id) return;
    shown = [...shown, id];
    listeners.forEach((l) => l());
    return () => {
      shown = shown.filter((s) => s !== id);
      listeners.forEach((l) => l());
    };
  }, [id]);
  useEffect(() => {
    if (id && over) patch(id, { seen: true });
  }, [id, over]);
}

export const getJobs = () => jobs;
const subscribe = (l: () => void) => {
  listeners.add(l);
  return () => listeners.delete(l);
};
export const useJobs = () => useSyncExternalStore(subscribe, getJobs);
/** The jobs that some page shows by itself. */
export const useShownJobs = () => useSyncExternalStore(subscribe, () => shown);

/** Tests: what a refresh leaves (only the browser's storage). */
export function reloadForTests() {
  running.forEach((c) => c.abort("reload"));
  [running, results, memory].forEach((m) => m.clear());
  jobs = [];
  shown = [];
}
