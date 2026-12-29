import { useCallback, useEffect, useRef } from "react";
import type { AnalysisResult } from "../../lib/api";
import type { LyricsJobData } from "../../lib/jobs/lyricsJob";
import "../../lib/jobs/lyricsJob";
import { dismissJob, startJob, useJobs } from "../../lib/jobs/store";
import { mediaIdOf } from "../../lib/song/autoLyrics";
import { loadLyrics, type StoredLyrics } from "../../lib/song/songStore";

export type AutoLyricsState =
  | { status: "idle" }
  | { status: "needs-audio" }
  | { status: "running"; progress: number; message: string }
  | { status: "no-vocals" }
  | { status: "failed"; error: string }
  | { status: "done"; lyrics: StoredLyrics };

/**
 * Lyrics from the song's own audio, started only when the user asks (`generate`): Demucs + Whisper take minutes on CPU.
 * Uses the server's playback copy (no re-upload), else the audio file opened this session; with neither, reports
 * "needs-audio". One transcription per song, shared by every view of it, and it goes on when the page is left.
 */
export function useAutoLyrics(opts: {
  songRef: string;
  fileName: string;
  analysis: AnalysisResult;
  sessionAudioUrl: string | null;
  onLyrics?: (lyrics: StoredLyrics) => void;
}) {
  const { songRef, fileName, analysis, sessionAudioUrl, onLyrics } = opts;
  const job = useJobs().findLast((j) => j.kind === "lyrics" && j.name === fileName);

  const generate = useCallback(() => {
    if (job?.status === "running") return;
    if (job) dismissJob(job.id);
    const data: LyricsJobData = { songRef, mediaId: mediaIdOf(analysis.audioUrl), sections: analysis.sections ?? [] };
    startJob("lyrics", fileName, data, sessionAudioUrl ?? undefined);
  }, [job, songRef, fileName, analysis, sessionAudioUrl]);

  const noVocals = Boolean((job?.data as Partial<LyricsJobData> | undefined)?.noVocals);
  // Hand freshly transcribed lyrics to the view showing them, once.
  const ready = job?.status === "ready" && !noVocals ? job.id : null;
  const handed = useRef<string | null>(null);
  useEffect(() => {
    if (!ready || handed.current === ready) return;
    handed.current = ready;
    const lyrics = loadLyrics(songRef) ?? loadLyrics(`file:${fileName}`);
    if (lyrics) onLyrics?.(lyrics);
  }, [ready, songRef, fileName, onLyrics]);

  let state: AutoLyricsState = { status: "idle" };
  if (job?.status === "running") state = { status: "running", progress: job.percent ?? 0, message: job.detail };
  else if (job?.status === "failed") state = job.error?.kind === "needs-audio" ? { status: "needs-audio" } : { status: "failed", error: job.error?.message ?? "Lyrics transcription failed." };
  else if (job && noVocals) state = { status: "no-vocals" };
  // No audio to transcribe at all: say so up front instead of offering a button that can't work.
  else if (!job && !mediaIdOf(analysis.audioUrl) && !sessionAudioUrl) state = { status: "needs-audio" };
  return { state, generate };
}
