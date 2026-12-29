/** Lyrics from the song's own audio, as a job. They are saved with the song as soon as they are ready. */
import { API_URL } from "../apiUrl";
import { getLyricsJob, startLyricsTranscription, type AnalysisSection } from "../api";
import { apiFetch } from "../publicMode";
import { transcriptionToLrc } from "../song/autoLyrics";
import { saveLyrics, type StoredLyrics } from "../song/songStore";
import { defineJob, JobFailure, keptFor, LOST, type Runner } from "./store";

export interface LyricsJobData extends Record<string, unknown> {
  songRef: string;
  mediaId: string | null;
  sections: AnalysisSection[];
  /** No singing was found. */
  noVocals?: boolean;
}

const POLL_MS = 2000;
const RETRIES = 10;

const transcribe: Runner = async (job, { signal, update }) => {
  const data = job.data as unknown as LyricsJobData;
  let id: string | null = job.serverId ?? null;
  if (!id) {
    update({ detail: "Starting…" });
    let firstError: unknown = null;
    if (data.mediaId) {
      try {
        id = await startLyricsTranscription({ mediaId: data.mediaId });
      } catch (e) {
        firstError = e; // e.g. the server copy expired: fall back to the file opened this session
      }
    }
    const sessionAudioUrl = keptFor<string>(job.id);
    if (!id && sessionAudioUrl) {
      const blob = await (await fetch(sessionAudioUrl)).blob();
      id = await startLyricsTranscription({ file: blob, fileName: job.name });
    }
    if (!id) throw firstError ?? new JobFailure("needs-audio", "Re-attach the song's file to transcribe its lyrics.");
    update({ serverId: id });
  }
  const stop = () => {
    if (signal.reason !== "reload") void apiFetch(`${API_URL}/api/lyrics/job/${encodeURIComponent(id!)}`, { method: "DELETE" }).catch(() => undefined);
  };
  if (signal.aborted) return stop();
  signal.addEventListener("abort", stop, { once: true });
  try {
    for (let missed = 0; ; ) {
      let now: Awaited<ReturnType<typeof getLyricsJob>> | null = null;
      try {
        now = await getLyricsJob(id);
        missed = 0;
      } catch (e) {
        if (e instanceof Error && /doesn't exist or has expired/.test(e.message)) throw new JobFailure("lost", LOST);
        if (++missed > RETRIES) throw e;
      }
      if (signal.aborted) return;
      if (now?.status === "failed") throw new JobFailure("server", now.error || "Lyrics transcription failed.");
      if (now?.status === "complete" && now.result) {
        if (now.result.noVocals || !now.result.lines.length) {
          update({ data: { noVocals: true } });
          return null;
        }
        const lyrics: StoredLyrics = { raw: transcriptionToLrc(now.result, data.sections), source: "transcribed", updatedAt: new Date().toISOString() };
        saveLyrics(data.songRef, lyrics);
        return lyrics;
      }
      if (now) update({ percent: now.progress, detail: now.message });
      await new Promise((r) => setTimeout(r, POLL_MS));
      if (signal.aborted) return;
    }
  } finally {
    signal.removeEventListener("abort", stop);
  }
};
defineJob("lyrics", transcribe);
