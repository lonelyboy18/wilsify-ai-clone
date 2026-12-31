import { useId, useState } from "react";
import { EASY_MOVE, keyMoves, moveText, type Octave } from "../../lib/keyChange";
import { transposeKey } from "../../lib/transpose";

const LABEL: Record<Octave, string> = { same: "Same octave", low: "Low", high: "High", up: "Up", down: "Down" };

interface Props {
  /** Detected key of the original recording, e.g. "Eb Major". */
  originalKey: string;
  /** How far the recording is moved, or is being moved, from the original. */
  semitones: number;
  disabled: boolean;
  displayKey: (key: string) => string;
  /** A new key was picked: the recording and the chords move together. */
  onKey: (semitones: number) => void;
  /** The same key in another octave: only the recording moves. */
  onOctave: (semitones: number) => void;
}

/** Picks the key of the recording. The shortest move is used unless the user chooses the other direction. */
export function KeyPicker({ originalKey, semitones, disabled, displayKey, onKey, onOctave }: Props) {
  const id = useId();
  // Half an octave has no shortest way, so nothing moves until up or down is chosen. Any other change in between drops the question.
  const [asking, setAsking] = useState<{ at: number } | null>(null);
  const undecided = asking?.at === semitones;
  const step = undecided ? 6 : ((semitones % 12) + 12) % 12;
  const target = transposeKey(originalKey, step);
  const moves = keyMoves(originalKey, target);
  const short = (key: string) => displayKey(key).replace(/ (major|minor)$/i, "");

  function pick(up: number) {
    const [first] = keyMoves(originalKey, transposeKey(originalKey, up));
    if (first?.octave === "same") {
      setAsking(null);
      onKey(first.semitones);
    } else setAsking({ at: semitones });
  }

  return (
    <div className="mt-4 border-t border-[var(--color-ns-border)] pt-3">
      <label htmlFor={id} className="text-[0.75rem] font-bold text-[var(--color-ns-text)]">Change to key</label>
      <select
        id={id}
        value={step}
        disabled={disabled}
        onChange={(e) => pick(Number(e.target.value))}
        className="mt-1.5 min-h-[42px] w-full rounded-xl border border-[var(--color-ns-border)] bg-[var(--color-ns-bg)] px-3 text-sm font-semibold text-[var(--color-ns-text)] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--color-ns-purple-light)] disabled:cursor-not-allowed disabled:opacity-40"
      >
        {Array.from({ length: 12 }, (_, up) => (
          <option key={up} value={up}>
            {displayKey(transposeKey(originalKey, up))}
            {up === 0 ? " (original)" : ""}
          </option>
        ))}
      </select>
      {moves.length > 1 && !disabled && (
        <>
          {undecided && <p className="mt-2 text-[0.75rem] text-[var(--color-ns-muted)]">Both are the same distance. Pick one:</p>}
          <div role="radiogroup" aria-label="Octave of the recording" className="mt-2 grid gap-1.5">
            {moves.map((m) => {
              const on = !undecided && m.semitones === semitones;
              return (
                <button
                  key={m.octave}
                  type="button"
                  role="radio"
                  aria-checked={on}
                  onClick={() => {
                    setAsking(null);
                    if (undecided) onKey(m.semitones);
                    else onOctave(m.semitones);
                  }}
                  className={`min-h-[42px] rounded-xl border px-3 py-1.5 text-left focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--color-ns-purple-light)] ${
                    on
                      ? "border-[var(--color-ns-cyan)] bg-[var(--color-ns-cyan)]/10"
                      : "border-[var(--color-ns-border)] hover:border-[var(--color-ns-cyan)]/60"
                  }`}
                >
                  <span className="block text-[0.8125rem] font-bold text-[var(--color-ns-text)]">{LABEL[m.octave]}</span>
                  <span className="block text-[0.75rem] leading-snug text-[var(--color-ns-muted)]">
                    {moveText(short(originalKey), short(target), m.semitones)}
                    {Math.abs(m.semitones) > EASY_MOVE ? ". Big change, may sound unnatural." : ""}
                  </span>
                </button>
              );
            })}
          </div>
        </>
      )}
    </div>
  );
}
