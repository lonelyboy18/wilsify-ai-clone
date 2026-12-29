/**
 * The one way a chord & lyric sheet is built, shared by the full sheet
 * (/song/:id) and the preview on the Analysis page:
 *   saved analysis + user chord corrections, at the chosen chord level + the song's lyrics → sections.
 * Nothing here re-analyses audio.
 */
import type { AnalysisResult } from "../api";
import { lowConfidenceOf } from "../chordSync";
import { viewTimeline, type ChordView } from "../chordViews";
import { applyChordEdits, type ChordEdit, type EditedSegment } from "./chordEdits";
import type { ParsedLyrics, SongSection } from "./model";
import { buildSongSections } from "./sections";

export interface SheetData {
  /** The analysis with corrections applied to its chord timeline (the stored analysis is untouched). */
  analysis: Omit<AnalysisResult, "chordTimeline"> & { chordTimeline: EditedSegment[] };
  sections: SongSection[];
  hasLyrics: boolean;
  /** Detected chords below the low-confidence threshold that the user hasn't corrected. */
  uncertainCount: number;
  /** Chords below this confidence are marked "?". 0 when the "Show uncertain chords" setting is off. */
  lowConfidence: number;
}

export function buildSheet(analysis: AnalysisResult, edits: ChordEdit[], lyrics: ParsedLyrics | null, view: ChordView = "advanced", showUncertain = true): SheetData {
  const full: EditedSegment[] = applyChordEdits(analysis.chordTimeline, edits, analysis.durationSeconds);
  const chordTimeline: EditedSegment[] = viewTimeline({ ...analysis, chordTimeline: full }, view);
  const edited = { ...analysis, chordTimeline };
  const lowConfidence = showUncertain ? lowConfidenceOf(analysis) : 0;
  return {
    analysis: edited,
    sections: buildSongSections(edited, lyrics),
    hasLyrics: Boolean(lyrics?.sections.some((s) => s.lines.some((l) => l.text.trim()))),
    uncertainCount: chordTimeline.filter((s) => !s.edited && (s.confidence ?? 1) < lowConfidence).length,
    lowConfidence,
  };
}

/** Where the full sheet for a song lives: its Library id when saved, else the session's current song. */
export function sheetPath(libraryId: string | null | undefined, seconds?: number | null): string {
  const base = libraryId ? `/song/${encodeURIComponent(libraryId)}` : "/song/current";
  return typeof seconds === "number" && Number.isFinite(seconds) ? `${base}?t=${Math.max(0, Math.round(seconds * 10) / 10)}` : base;
}
