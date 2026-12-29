import { useState } from "react";
import { lowConfidenceOf } from "../../lib/chordSync";
import type { ChordEdit } from "../../lib/song/chordEdits";
import type { AnalysisResult } from "../../lib/api";
import { ChordEditor } from "./ChordEditor";

interface Props {
  /** The song with its corrections, in its own key and at the full chord level. */
  song: AnalysisResult;
  edits: ChordEdit[];
  setEdits: (next: ChordEdit[]) => void;
  currentTime: () => number;
  className?: string;
}

/** "Edit chords" for the Analysis and Practice pages: the same editor and the same corrections as the Chord sheet. */
export function ChordCorrections({ song, edits, setEdits, currentTime, className = "" }: Props) {
  const [open, setOpen] = useState(false);
  return (
    <div className={className}>
      <div className="flex flex-wrap items-center gap-3">
        <button type="button" onClick={() => setOpen((v) => !v)} aria-expanded={open} className="btn-secondary px-3 py-1.5 text-xs font-semibold">
          Edit chords{edits.length ? ` (${edits.length})` : ""}
        </button>
        <p className="text-xs text-[var(--color-ns-muted)]">
          {edits.length ? "Your corrections are used on every page and in every download." : "Heard a wrong chord? Correct it here and it changes everywhere."}
        </p>
      </div>
      {open && (
        <div className="mt-3">
          <ChordEditor
            timeline={song.chordTimeline}
            editCount={edits.length}
            lowConfidence={lowConfidenceOf(song)}
            currentTime={currentTime}
            onEdit={(e) => setEdits([...edits, e])}
            onUndo={() => setEdits(edits.slice(0, -1))}
            onReset={() => setEdits([])}
            onClose={() => setOpen(false)}
          />
        </div>
      )}
    </div>
  );
}
