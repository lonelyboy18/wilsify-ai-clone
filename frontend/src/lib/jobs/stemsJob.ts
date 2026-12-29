/** Stem separation as a job. The server keeps the finished stems for a while, so they can be opened again after a refresh. */
import { API_URL } from "../apiUrl";
import { apiFetch } from "../publicMode";
import { analyseUpload, getJob, getJobStems, POLL_MS, startSeparation, USE_MOCK, type JobStatus, type SeparateRequest, type StemResults } from "../stemJob";
import { fileOf } from "./analysisJob";
import { defineJob, JobFailure, LOST, type Job, type Runner } from "./store";

export interface StemsJobData extends Record<string, unknown> {
  request: SeparateRequest;
  /** Which page asked: its result opens there. */
  page: "/stems" | "/analysis";
  size?: number;
  type?: string;
}

/** Status questions that may fail in a row (the network, a busy server) before the separation counts as failed. */
const RETRIES = 12;

const separate: Runner = async (job, { signal, update }) => {
  const data = job.data as unknown as StemsJobData;
  let { request } = data;
  let id = job.serverId;
  if (!id) {
    if (!request.upload_id && !USE_MOCK) {
      const file = await fileOf(job);
      if (!file) throw new JobFailure("file", "This device no longer has the song's file. Choose it again to start over.");
      update({ detail: "Sending the song to the separator…" });
      const upload = await analyseUpload(file, (p) => update({ percent: p * 0.05 }));
      if (signal.aborted) return;
      request = { ...request, upload_id: upload.upload_id ?? null, track: upload.track ?? request.track };
    }
    id = (await startSeparation(request)).job_id;
    update({ serverId: id });
  }
  const stop = () => {
    if (signal.reason !== "reload" && !USE_MOCK) void apiFetch(`${API_URL}/api/stems/job/${encodeURIComponent(id!)}`, { method: "DELETE" }).catch(() => undefined);
  };
  if (signal.aborted) return stop();
  signal.addEventListener("abort", stop, { once: true });
  try {
    for (let missed = 0; ; ) {
      let now: JobStatus | null = null;
      try {
        now = await getJob(id);
        missed = 0;
      } catch (e) {
        if (e instanceof Error && /doesn't exist or has expired/.test(e.message)) throw new JobFailure("lost", LOST);
        if (++missed > RETRIES) throw e;
      }
      if (signal.aborted) return;
      if (now?.status === "failed") throw new JobFailure("server", now.error ?? "Separation failed on the server.");
      if (now) update({ percent: Number(now.progress) || 0, detail: now.message ?? "", view: now });
      if (now?.status === "complete") break;
      await new Promise((r) => setTimeout(r, POLL_MS));
      if (signal.aborted) return;
    }
    return await getJobStems(id, request.format, null);
  } finally {
    signal.removeEventListener("abort", stop);
  }
};
defineJob("stems", separate);

/** The finished stems of a job, from the server again after a refresh. */
export async function stemsOf(job: Job): Promise<StemResults> {
  return getJobStems(job.serverId!, (job.data as unknown as StemsJobData).request.format, null);
}
