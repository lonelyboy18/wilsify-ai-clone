/** The analysis of one song as a job: link or sample or file → upload → the server's queue → the Library. */
import {
  AnalysisError, analyzeFile, analyzeWithPipeline, fetchMediaFromLink, followAnalysis, followPipeline, getAnalysisEngine, logRightsAttestation,
  validateUploadFile, YOUTUBE_FALLBACK_MESSAGE, type AnalysisResult, type AnalyzeOptions,
} from "../api";
import { isVoiceableChord } from "../chordSync";
import { getGuitarVoicings, getUkuleleShape, parseChordSymbol } from "../chordTheory";
import { generateSampleTrack } from "../generateSampleTrack";
import { keepAnalysis } from "../library";
import { mediaKey, recallMedia, rememberMedia } from "../mediaStore";
import { hashFile } from "../sheetSource";
import { describeRun, type AnalysisRun } from "./analysisSteps";
import { defineJob, JobFailure, keepFor, keptFor, startJob, type Job, type Runner } from "./store";

export interface AnalysisJobData extends Record<string, unknown> {
  origin: "file" | "link" | "sample";
  sourceType: NonNullable<AnalyzeOptions["sourceType"]>;
  link?: string;
  thumbnailUrl?: string | null;
  /** With the name: where this browser keeps the file (mediaStore). */
  size?: number;
  type?: string;
  engine?: "v2" | "pipeline";
  /** Tell the user with a browser notification when another tab is open. */
  notify?: boolean;
  libraryId?: string;
}

export const dataOf = (job: Job) => job.data as unknown as AnalysisJobData;
export const runOf = (job: Job): AnalysisRun => (job.view as AnalysisRun | undefined) ?? { phase: job.serverId ? "analyzing" : "uploading", upload: null, server: null };

/** Works out every chord shape the analysis page will show (real work, cached in chordTheory). */
function prepareVoicings(analysis: AnalysisResult) {
  for (const symbol of new Set(analysis.chordProgression)) {
    if (!isVoiceableChord(symbol)) continue;
    const chord = parseChordSymbol(symbol);
    getGuitarVoicings(chord);
    getUkuleleShape(chord);
  }
}

function notifyFinished(fileName: string) {
  if (!("Notification" in window) || Notification.permission !== "granted" || document.visibilityState === "visible") return;
  try {
    new Notification("Your song is ready", { body: `${fileName} has been analysed. Open Wilsify to see the chords.`, icon: "/favicon.svg" });
  } catch {
    // Some browsers only allow notifications from a service worker.
  }
}

/** The song's file: from memory, or from this browser's storage after a refresh. */
export async function fileOf(job: Pick<Job, "id" | "name" | "data">): Promise<File | null> {
  const kept = keptFor<File>(job.id);
  if (kept) return kept;
  const { size, type } = job.data as { size?: number; type?: string };
  const blob = size ? await recallMedia(mediaKey(job.name, size)) : null;
  if (!blob) return null;
  const file = new File([blob], job.name, { type: type || blob.type });
  keepFor(job.id, file);
  return file;
}

const analyse: Runner = async (job, { signal, update }) => {
  const data = dataOf(job);
  let run: AnalysisRun = { phase: "uploading", upload: null, server: null };
  const show = (next: Partial<AnalysisRun>) => {
    run = { ...run, ...next };
    update({ view: run, ...describeRun(run) });
  };
  try {
    let file = await fileOf(job);
    let name = job.name;
    let { thumbnailUrl } = data;
    if (!file && !job.serverId) {
      if (data.origin === "sample") {
        show({ phase: "preparing" });
        const { blobUrl } = await generateSampleTrack();
        // The generated clip goes through the same real analysis as an upload.
        file = new File([await (await fetch(blobUrl)).blob()], name, { type: "audio/wav" });
      } else if (data.link) {
        show({ phase: "downloading" });
        try {
          const linked = await fetchMediaFromLink(data.link, signal);
          file = linked;
          thumbnailUrl = linked.thumbnailUrl;
        } catch (e) {
          throw new JobFailure("link", e instanceof Error && e.message ? e.message : YOUTUBE_FALLBACK_MESSAGE);
        }
      } else {
        throw new JobFailure("file", "This device no longer has the song's file. Choose it again to start over.");
      }
      const problem = validateUploadFile(file);
      if (problem) throw new JobFailure("link", problem);
      keepFor(job.id, file);
      name = file.name;
    }
    if (signal.aborted) return;
    if (file) {
      update({ name, data: { size: file.size, type: file.type, thumbnailUrl: thumbnailUrl ?? null } });
      // Kept now, so a refresh in the middle of the upload can send it again.
      void rememberMedia(mediaKey(name, file.size), file);
    }
    const options: AnalyzeOptions = {
      signal,
      sourceType: data.sourceType,
      onJob: (serverId) => update({ serverId }),
      onProgress: (server) => show({ phase: "analyzing", server }),
    };
    let analysis: AnalysisResult;
    if (job.serverId) {
      show({ phase: "analyzing" });
      const known = { name, size: data.size ?? 0 };
      analysis = data.engine === "pipeline" ? await followPipeline(job.serverId, known, options) : await followAnalysis(job.serverId, options);
    } else {
      void logRightsAttestation(name);
      show({ phase: "uploading", upload: { loaded: 0, total: file!.size, etaSeconds: null } });
      // ANALYSIS_ENGINE on the server picks the flow. Both end in the same AnalysisResult.
      const engine = await getAnalysisEngine(signal);
      if (signal.aborted) return;
      update({ data: { engine } });
      const started = performance.now();
      options.onUpload = (loaded, total) => {
        // Time left from the measured upload speed (after a second of data, so it's meaningful).
        const elapsed = (performance.now() - started) / 1000;
        show({ upload: { loaded, total, etaSeconds: elapsed > 1 && loaded > 0 && loaded < total ? (total - loaded) / (loaded / elapsed) : null } });
      };
      analysis = await (engine === "pipeline" ? analyzeWithPipeline : analyzeFile)(file!, options);
    }
    if (signal.aborted) return;
    show({ phase: "voicings" });
    await new Promise((r) => setTimeout(r)); // lets the page show it
    prepareVoicings(analysis);
    // The job pipeline doesn't send the file's hash, so it is worked out here.
    const fileHash = analysis.fileHash ?? (file ? await hashFile(file) : undefined);
    if (signal.aborted) return;
    const saved = keepAnalysis(name, { ...analysis, ...(fileHash ? { fileHash } : {}), ...(thumbnailUrl ? { thumbnailUrl } : {}) });
    // The player finds the file by the size that the server counted.
    if (file && analysis.fileSizeBytes !== file.size) void rememberMedia(mediaKey(saved.fileName, analysis.fileSizeBytes), file);
    else if (file && saved.fileName !== name) void rememberMedia(mediaKey(saved.fileName, saved.analysis.fileSizeBytes), file);
    update({ data: { libraryId: saved.id } });
    show({ phase: "complete" });
    if (data.notify) notifyFinished(name);
    return saved.id;
  } catch (e) {
    throw e instanceof AnalysisError ? new JobFailure(e.kind, e.message) : e;
  }
};
defineJob("analysis", analyse);

export const startAnalysis = (name: string, data: AnalysisJobData, file?: File) => startJob("analysis", name, data, file);
