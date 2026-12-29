/**
 * What a sheet is made from: the song's own file, plus the analysis the user already has for it.
 * The server checks everything sent from here again and analyses the song itself when something is off.
 */
import type { AnalysisResult } from "./api";
import { getLibrary, loadChordEdits } from "./library";
import { mediaKey, recallMedia } from "./mediaStore";
import { applyChordEdits, type ChordEdit } from "./song/chordEdits";

/** The song that is open in the app (useMvp). */
export interface OpenSong {
  libraryId: string | null;
  fileName: string | null;
  audioUrl: string | null;
  analysis: AnalysisResult | null;
}

/** SHA-256 of the file's bytes as hex; null when the browser can't work it out (a page opened over plain http). */
export async function hashFile(file: Blob): Promise<string | null> {
  try {
    const digest = await crypto.subtle.digest("SHA-256", await file.arrayBuffer());
    return [...new Uint8Array(digest)].map((b) => b.toString(16).padStart(2, "0")).join("");
  } catch {
    return null; // the song is then simply analysed again
  }
}

/**
 * The parts of an analysis a sheet needs, with the user's chord corrections in. Always the full chords in
 * the song's own key: transpose, capo and chord level only change what is shown, so they are left out here.
 */
export function analysisForSheet(analysis: AnalysisResult, edits: ChordEdit[]): string {
  const engine = analysis.engine;
  return JSON.stringify({
    fileHash: analysis.fileHash ?? null,
    durationSeconds: analysis.durationSeconds,
    key: analysis.key,
    bpm: analysis.bpm,
    timeSignature: analysis.timeSignature,
    beatsPerBar: analysis.beatsPerBar,
    beats: analysis.beats,
    downbeats: analysis.downbeats,
    chordTimeline: applyChordEdits(analysis.chordTimeline, edits, analysis.durationSeconds).map(({ chord, start, end }) => ({ chord, start, end })),
    // Songs saved before Wavo had its name carry an older id for it.
    engine: engine && engine !== "v2" && engine !== "pipeline" ? "wavo" : engine,
    engineVersion: analysis.engineVersion,
    engineFallback: analysis.engineFallback,
  });
}

/** Extra form fields for an uploaded song, and a line for the user when an older save couldn't be matched. */
export async function matchUpload(file: File, open: OpenSong): Promise<{ saved: string | null; note: string | null }> {
  const hash = await hashFile(file);
  if (hash) {
    // The open song first: it may hold a tempo the user just corrected.
    if (open.analysis?.fileHash === hash) return { saved: analysisForSheet(open.analysis, editsOf(open)), note: null };
    const item = getLibrary().find((s) => s.analysis.fileHash === hash);
    if (item) return { saved: analysisForSheet(item.analysis, item.chordEdits ?? []), note: null };
  }
  const older = getLibrary().some((s) => s.fileName === file.name && !s.analysis.fileHash);
  return {
    saved: null,
    note: older
      ? "You have an older save with this name, but it can't be matched to this file, so the song was analysed again. To use that save, open it and press \u201cUse my current song\u201d."
      : null,
  };
}

export const editsOf = (open: OpenSong) => loadChordEdits(open.libraryId || open.fileName || "", open.fileName ?? undefined, open.analysis ?? undefined);

/** The open song's own file and analysis. Throws a message for the user when this device can't supply them. */
export async function currentSong(open: OpenSong): Promise<{ file: File; saved: string }> {
  const { analysis, fileName, audioUrl } = open;
  if (!analysis || !fileName) throw new Error("Open or analyse a song first.");
  let blob = await recallMedia(mediaKey(fileName, analysis.fileSizeBytes));
  if (!blob && audioUrl?.startsWith("blob:")) blob = await fetch(audioUrl).then((r) => r.blob()).catch(() => null);
  if (!blob) throw new Error("This device no longer has that song's file. Upload it below: the same file is recognised and your chords are still used.");
  const hash = await hashFile(blob);
  if (analysis.fileHash && hash && hash !== analysis.fileHash) {
    throw new Error("The file kept for this song isn't the one that was analysed. Upload the right file below.");
  }
  return { file: new File([blob], fileName, { type: blob.type }), saved: analysisForSheet(analysis, editsOf(open)) };
}
