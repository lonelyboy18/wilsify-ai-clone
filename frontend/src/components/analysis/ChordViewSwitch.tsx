import type { ChordSegment } from "../../lib/api";
import { levelShares } from "../../lib/chordLevels";
import { CHORD_VIEWS } from "../../lib/chordViews";
import { useChordView } from "../../lib/useChordView";

/** `timeline`: the chords on screen, to say how much of the song is easy at this level. */
export function ChordViewSwitch({ className = "", timeline }: { className?: string; timeline?: ChordSegment[] }) {
  const shares = timeline ? levelShares(timeline) : null;
  const [view, setView] = useChordView();
  return (
    <div className={`ns-card p-4 sm:p-5 ${className}`}>
      <div className="flex flex-col gap-3 lg:flex-row lg:items-center lg:justify-between lg:gap-6">
        <div className="min-w-0">
          <h2 className="font-heading text-base font-bold text-[var(--color-ns-text)]">How do you want to play it?</h2>
          <p className="mt-0.5 text-[0.8125rem] leading-snug text-[var(--color-ns-muted)]" aria-live="polite">
            {CHORD_VIEWS.find((v) => v.value === view)?.hint}
          </p>
          {shares && (
            <p className="mt-1.5 text-[0.8125rem] font-semibold text-[var(--color-ns-text)]">
              {shares.easy}% easy, {shares.medium}% medium{shares.hard > 0 ? `, ${shares.hard}% hard` : ""}
            </p>
          )}
        </div>
        <div role="radiogroup" aria-label="Chord level" className="grid shrink-0 grid-cols-2 gap-1 rounded-2xl bg-[var(--color-ns-raised)] p-1 sm:grid-cols-4">
          {CHORD_VIEWS.map((v) => (
            <button
              key={v.value}
              type="button"
              role="radio"
              aria-checked={v.value === view}
              onClick={() => setView(v.value)}
              className={`motion-press min-h-[42px] rounded-xl px-4 text-[0.875rem] font-bold focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--color-ns-purple-light)] ${
                v.value === view ? "bg-[var(--color-ns-purple)] text-white" : "text-[var(--color-ns-muted)] hover:text-[var(--color-ns-text)]"
              }`}
            >
              {v.label}
            </button>
          ))}
        </div>
      </div>
    </div>
  );
}
