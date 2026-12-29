/**
 * The song as every page shows and exports it: the analysis with the user's chord corrections in it.
 * The analysis itself is never changed, so a correction can be undone. Corrections are written in the song's own key,
 * so transpose, capo and the chord level are applied after them.
 */
import { useCallback, useMemo, useSyncExternalStore } from "react";
import type { AnalysisResult } from "../api";
import { CHORD_EDITS_EVENT, LIBRARY_CHANGED_EVENT, loadChordEdits, saveChordEdits, type SavedAnalysis } from "../library";
import { applyChordEdits, type ChordEdit } from "./chordEdits";

/** The same analysis when there is nothing to correct. */
export function withCorrections(analysis: AnalysisResult, edits: ChordEdit[] | null | undefined): AnalysisResult {
  if (!edits?.length) return analysis;
  const chordTimeline = applyChordEdits(analysis.chordTimeline, edits, analysis.durationSeconds);
  return { ...analysis, chordTimeline, chordProgression: chordTimeline.map((c) => c.chord) };
}

/** A saved song with its corrections, for lists. */
export const correctedSong = (item: Pick<SavedAnalysis, "analysis" | "chordEdits">) => withCorrections(item.analysis, item.chordEdits);

let version = 0;
function subscribe(changed: () => void) {
  const bump = () => {
    version++;
    changed();
  };
  const events = [CHORD_EDITS_EVENT, LIBRARY_CHANGED_EVENT, "storage"]; // here, from the account, from another tab
  events.forEach((e) => window.addEventListener(e, bump));
  return () => events.forEach((e) => window.removeEventListener(e, bump));
}

/** Changes whenever a song or its corrections change, here or in another tab. */
export const useSongChanges = () => useSyncExternalStore(subscribe, () => version);

/** The song's corrections, kept the same on every open page. `songRef`: its Library id, or its file name when not saved. */
export function useCorrections(analysis: AnalysisResult | null, songRef: string | null | undefined, fileName: string | null | undefined) {
  const now = useSongChanges();
  const ref = songRef || fileName || "";
  const name = fileName || analysis?.fileName || ref;
  // eslint-disable-next-line react-hooks/exhaustive-deps -- `now` says that the stored list changed
  const stored = useMemo(() => JSON.stringify(analysis && ref ? loadChordEdits(ref, name, analysis) : []), [now, analysis, ref, name]);
  const edits = useMemo(() => JSON.parse(stored) as ChordEdit[], [stored]);
  const corrected = useMemo(() => (analysis ? withCorrections(analysis, edits) : null), [analysis, edits]);
  const setEdits = useCallback(
    (next: ChordEdit[]) => {
      if (analysis) saveChordEdits(ref, name, next, analysis);
    },
    [analysis, ref, name],
  );
  return { corrected, edits, setEdits };
}
