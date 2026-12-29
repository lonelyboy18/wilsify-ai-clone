import type { AnalysisProgress, AnalysisStage } from "../api";

export type AnalysisPhase = "downloading" | "preparing" | "uploading" | "analyzing" | "voicings" | "complete";

/** What the server is doing right now. */
const SERVER_DETAIL: Record<AnalysisStage, string> = {
  uploaded: "Upload received",
  decoding: "Decoding the audio",
  separating: "Isolating the instruments from the drums",
  beats: "Tracking beats and tempo",
  chroma: "Reading the notes in each moment",
  chords: "Recognising chords",
  key: "Estimating the key",
  meter: "Estimating the time signature",
  // Pipeline job stages (GET /api/pipeline/jobs/{id}).
  queued: "Waiting for the analysis server",
  extracting: "Extracting the audio",
  preprocessing: "Checking loudness, silence and clipping",
  rhythm: "Tracking beats, bars and song sections",
  events: "Finding passing chords and drum fills",
  merging: "Putting the results together",
  completed: "Analysis finished",
};

/** One analysis on its way: what the Upload page shows large and the bar on every page shows small. */
export interface AnalysisRun {
  phase: AnalysisPhase;
  upload: { loaded: number; total: number; etaSeconds: number | null } | null;
  server: AnalysisProgress | null;
}

/** Real progress only: upload bytes fill the first 20%, then the server's own percentage. null = no telling yet. */
export function describeRun({ phase, upload, server }: AnalysisRun): { percent: number | null; detail: string } {
  const uploadPct = upload && upload.total ? upload.loaded / upload.total : 0;
  const percent =
    phase === "uploading"
      ? Math.round(uploadPct * 20)
      : phase === "analyzing"
        ? Math.round(20 + (server?.progress ?? 0) * 0.75)
        : phase === "voicings"
          ? 97
          : phase === "complete"
            ? 100
            : null;

  const detail =
    phase === "uploading"
      ? upload && upload.loaded >= upload.total && upload.total > 0
        ? "Upload complete — waiting for the server to start"
        : upload
          ? `${(upload.loaded / 1048576).toFixed(1)} of ${(upload.total / 1048576).toFixed(1)} MB`
          : "Starting upload"
      : phase === "analyzing"
        ? server?.cached
          ? "Already analysed — loading the saved result"
          : server?.unreachable
            ? "The server isn't answering. Still trying…"
            : server?.stage === "queued" && server.ahead
              ? `Waiting for ${server.ahead === 1 ? "one song" : `${server.ahead} songs`} before this one`
              : server
                ? (SERVER_DETAIL[server.stage] ?? "Analysing")
            : "Upload received"
        : phase === "voicings"
          ? "Working out the chord shapes for each instrument"
          : phase === "downloading"
            ? "Downloading the audio from the link"
            : phase === "preparing"
              ? "Synthesising an original demo clip"
              : "Done";
  return { percent, detail };
}
