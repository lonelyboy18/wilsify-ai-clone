import type { CSSProperties, ReactNode } from "react";
import { useMemo, useState } from "react";
import { getVoicingBadge, NOTE_NAMES, type QualityDef, type ParsedChord } from "../../lib/chordTheory";
import { buildChordModel, type ChordSettings } from "../../lib/chords/model";
import { playArpeggio, playModel, playModelArpeggio, usesSynthVoice } from "../../lib/chords/play";
import { usePlayback } from "./usePlayback";
import { findDefinition } from "../../lib/instruments/definitions";
import { ChordDiagram } from "./ChordDiagram";

const pretty = (s: string) => s.replace(/#/g, "♯").replace(/(?<=[A-G])b/g, "♭");

/** "C♯ minor seventh" — root spelled as the symbol writes it (B♭, not A♯). */
function chordDisplayName(chord: ParsedChord): string {
  const root = /^[A-G][#b♯♭]?/.exec(chord.label)?.[0] ?? "";
  const bass = chord.slashBassNote ? ` · bass ${pretty(chord.slashBassNote)}` : "";
  return `${pretty(root)} ${chord.quality.name}${bass}`;
}

/** One plain word for how a chord feels, for people who don't read music yet. */
function chordFeel(q: Pick<QualityDef, "suffix" | "category">): string {
  const s = q.suffix;
  if (/sus/.test(s)) return "open";
  if (/dim|m7b5|m11b5|^b5$/.test(s)) return "tense";
  if (/aug|#5|^mMaj/.test(s)) return "mysterious";
  if (q.category === "Altered") return "spicy";
  if (/^maj/.test(s)) return "dreamy";
  if (/^m(7|9|11|13)/.test(s)) return "mellow";
  if (/^m/.test(s)) return "sad";
  if (/^(7|9|11|13)/.test(s)) return "bluesy";
  if (s === "5") return "punchy";
  return "bright";
}

const LETTER_PC: Record<string, number> = { C: 0, D: 2, E: 4, F: 5, G: 7, A: 9, B: 11 };

/** Pitch class of a note name like "F♯", "Bb" or "E" (null if it isn't one). */
function notePc(name: string): number | null {
  const m = /^([A-G])([#♯b♭𝄪𝄫x]*)/u.exec(name.trim());
  if (!m) return null;
  let pc = LETTER_PC[m[1]];
  for (const ch of m[2]) pc += ch === "#" || ch === "♯" ? 1 : ch === "𝄪" || ch === "x" ? 2 : ch === "𝄫" ? -2 : -1;
  return ((pc % 12) + 12) % 12;
}

const toneVar = (pc: number) => `var(--tone-${((pc % 12) + 12) % 12})`;

/** Chord symbol set as type: big root, raised smaller suffix, lighter slash bass. */
function ChordSymbol({ label }: { label: string }) {
  const m = /^([A-G][#b]?)(.*?)(?:\/([A-G][#b]?))?$/.exec(label);
  if (!m) return <>{pretty(label)}</>;
  return (
    <>
      <span>{pretty(m[1])}</span>
      {m[2] && <span className="ml-px align-[0.45em] text-[0.55em] font-semibold">{pretty(m[2])}</span>}
      {m[3] && <span className="ml-0.5 text-[0.6em] font-medium text-[var(--color-ns-muted)]">/{pretty(m[3])}</span>}
    </>
  );
}

export function FilterPill({
  selected,
  onClick,
  title,
  children,
}: {
  selected: boolean;
  onClick: () => void;
  title?: string;
  children: ReactNode;
}) {
  return (
    <button
      type="button"
      title={title}
      aria-pressed={selected}
      onClick={onClick}
      className={`inline-flex h-8 shrink-0 items-center justify-center rounded-full px-3 text-xs font-medium transition-colors ${
        selected
          ? "border border-[var(--color-ns-purple)] bg-[var(--color-ns-purple)] text-white font-semibold shadow-sm"
          : "border border-[var(--color-ns-border)] bg-[var(--color-ns-surface)] text-[var(--color-ns-muted)] hover:border-[var(--color-ns-border-strong)] hover:text-[var(--color-ns-text)] hover:bg-[var(--color-ns-raised)]"
      }`}
    >
      {children}
    </button>
  );
}

const subtleBtn =
  "flex h-8 items-center justify-center rounded-full border border-[var(--color-ns-border)] px-3 text-[0.6875rem] font-medium text-[var(--color-ns-muted)] transition-colors hover:border-[var(--color-ns-border-strong)] hover:text-[var(--color-ns-text)]";

export function ChordCard({
  chord,
  settings,
  onExplore,
}: {
  chord: ParsedChord;
  settings: ChordSettings;
  onExplore?: (chord: ParsedChord) => void;
}) {
  const [shapeIndex, setShapeIndex] = useState(0);
  const playback = usePlayback();
  const isPlaying = playback.playing;
  const definition = findDefinition(settings.definitionId);
  const model = useMemo(() => (definition ? buildChordModel(chord, definition, settings) : null), [chord, definition, settings]);
  if (!model || !definition) return null;
  const shapeCount = model.kind === "fretted" ? model.shapes.length : 0;
  const showInversion = model.kind === "keyboard" || model.kind === "mallet" || model.kind === "accordion";
  const currentShape = model.kind === "fretted" ? model.shapes[shapeIndex % Math.max(shapeCount, 1)] : null;
  const voicingBadge = currentShape ? getVoicingBadge(currentShape.name, currentShape.frets) : null;
  const windBadge = model.kind === "wind" ? { label: "Arpeggiated Tones", type: "arpeggio" } : null;
  const harmBadge = model.kind === "harmonica"
    ? model.groups.length > 0
      ? { label: "Hole Group Chord", type: "open" }
      : { label: "Diatonic Arpeggio", type: "arpeggio" }
    : null;
  const badge = voicingBadge ?? windBadge ?? harmBadge;
  const capo = typeof settings.capo === "number" && settings.capo > 0 ? settings.capo : 0;

  const handlePlayAudio = () => playback.run(() => playModel(model, shapeIndex));

  const title = (
    <>
      <h3 className="font-heading text-2xl font-bold leading-none tracking-tight text-[var(--color-ns-text)] sm:text-[1.65rem]">
        <ChordSymbol label={chord.label} />
      </h3>
      <p className="mt-1 truncate text-[0.6875rem] capitalize text-[var(--color-ns-muted)]">{chordDisplayName(chord)}</p>
    </>
  );

  return (
    <article
      className="tone-card ns-card-interactive group flex h-full flex-col rounded-2xl border bg-[var(--color-ns-surface)] p-3 pt-3.5 sm:p-4"
      style={{ "--tone": toneVar(chord.root) } as CSSProperties}
      data-playing={isPlaying}
    >
      <div className="flex items-start justify-between gap-2">
        {onExplore ? (
          <button
            type="button"
            onClick={() => onExplore(chord)}
            className="min-w-0 rounded-md text-left focus-visible:outline-none"
            title={`Explore ${chord.label} in depth`}
          >
            {title}
          </button>
        ) : (
          <div className="min-w-0">{title}</div>
        )}
        <span className="tone-chip shrink-0 rounded-full px-2 py-0.5 text-[0.625rem] font-semibold lowercase">{chordFeel(chord.quality)}</span>
      </div>

      {(capo > 0 || badge) && (
        <div className="mt-2 flex flex-wrap gap-1">
          {capo > 0 && (
            <span className="inline-flex items-center rounded-md border border-[var(--color-ns-amber)]/35 bg-[var(--color-ns-amber)]/12 px-1.5 py-0.5 text-[0.625rem] font-semibold text-[color-mix(in_srgb,var(--color-ns-amber)_75%,var(--color-ns-text))]">
              Sounds {NOTE_NAMES[(chord.root + capo) % 12]}
              {chord.quality.suffix} · capo {capo}
            </span>
          )}
          {badge && (
            <span className="inline-flex items-center rounded-md border border-[var(--color-ns-border)] px-1.5 py-0.5 text-[0.5625rem] font-semibold uppercase tracking-wider text-[var(--color-ns-muted)]">
              {badge.label}
            </span>
          )}
        </div>
      )}

      {/* The diagram is what people came for: it gets the space. */}
      <div className="tone-diagram my-2 flex min-h-[8.5rem] w-full flex-1 items-center justify-center">
        <ChordDiagram model={model} shapeIndex={shapeIndex} onShape={setShapeIndex} />
      </div>

      {shapeCount > 1 && (
        <div className="mx-auto mb-2 flex w-full max-w-[15rem] items-center justify-between" role="group" aria-label={`${chord.label} voicings`}>
          <button
            type="button"
            onClick={() => setShapeIndex((i) => (i - 1 + shapeCount) % shapeCount)}
            className="flex h-6 w-6 items-center justify-center rounded-full text-sm font-bold text-[var(--color-ns-muted)] hover:bg-[var(--color-ns-raised)] hover:text-[var(--color-ns-text)]"
            aria-label="Previous voicing"
          >
            ‹
          </button>
          <div className="flex items-center gap-1.5">
            <span className="text-[0.625rem] tabular-nums text-[var(--color-ns-dim)]">
              {((shapeIndex % shapeCount) + shapeCount) % shapeCount + 1}/{shapeCount}
            </span>
            <div className="flex items-center gap-1">
              {model.kind === "fretted" &&
                model.shapes.map((v, i) => (
                  <button
                    key={v.frets.join(",")}
                    type="button"
                    aria-label={`Voicing ${i + 1}: ${v.name}`}
                    aria-pressed={i === shapeIndex % shapeCount}
                    onClick={() => setShapeIndex(i)}
                    className={`h-1.5 rounded-full transition-all ${
                      i === shapeIndex % shapeCount ? "w-3.5 bg-[var(--tone)]" : "w-1.5 bg-[var(--color-ns-border)] hover:bg-[var(--color-ns-border-strong)]"
                    }`}
                  />
                ))}
            </div>
          </div>
          <button
            type="button"
            onClick={() => setShapeIndex((i) => (i + 1) % shapeCount)}
            className="flex h-6 w-6 items-center justify-center rounded-full text-sm font-bold text-[var(--color-ns-muted)] hover:bg-[var(--color-ns-raised)] hover:text-[var(--color-ns-text)]"
            aria-label="Next voicing"
          >
            ›
          </button>
        </div>
      )}

      {/* Notes in their tone colours: C, E and G each keep their colour on every card. */}
      <p className="flex flex-wrap items-center justify-center gap-x-2 gap-y-0.5 font-mono text-[0.6875rem] text-[var(--color-ns-muted)]">
        {model.notes.map((n, i) => {
          const pc = notePc(n);
          return (
            <span key={`${n}${i}`} className="inline-flex items-center gap-1">
              <span aria-hidden className="h-1.5 w-1.5 rounded-full" style={{ background: pc === null ? "var(--color-ns-dim)" : toneVar(pc) }} />
              {pretty(n)}
            </span>
          );
        })}
      </p>
      <p className="mt-0.5 text-center font-mono text-[0.625rem] text-[var(--color-ns-dim)]">
        {model.formula}
        {showInversion && ` · ${model.inversionLabel}`}
      </p>

      <div className="mt-3 flex w-full flex-wrap items-center justify-center gap-1.5 border-t border-[var(--color-ns-border)]/60 pt-3">
        <button
          type="button"
          onClick={handlePlayAudio}
          aria-label={`Play ${chord.label} chord audio`}
          className={`flex h-8 min-w-[5.5rem] flex-1 items-center justify-center gap-1.5 rounded-full text-[0.6875rem] font-semibold transition-colors ${
            isPlaying
              ? "bg-[var(--tone)] text-[var(--tone-ink)]"
              : "border border-[var(--color-ns-border)] bg-[var(--color-ns-raised)] text-[var(--color-ns-text)] hover:border-[var(--tone)]"
          }`}
        >
          {/* Same size and label whether idle or playing, so the button never shifts. */}
          <span className="flex h-2.5 w-2.5 items-center justify-center">
            {isPlaying ? (
              <span className="h-2 w-2 rounded-full bg-current" />
            ) : (
              <svg width="10" height="10" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">
                <polygon points="5 3 19 12 5 21 5 3" />
              </svg>
            )}
          </span>
          <span>Play</span>
        </button>
        {onExplore && (
          <button type="button" onClick={() => onExplore(chord)} className={subtleBtn}>
            Explore
          </button>
        )}
        {usesSynthVoice(definition.id) && (
          <button type="button" onClick={() => playback.run(() => playModelArpeggio(model, shapeIndex))} aria-label={`Play ${chord.label} one note at a time`} className={subtleBtn}>
            One by one
          </button>
        )}
        {model.kind === "bass" && (
          <button type="button" onClick={() => playback.run(() => playArpeggio(model))} aria-label={`Play ${chord.label} arpeggio`} className={subtleBtn}>
            Play arpeggio
          </button>
        )}
      </div>
    </article>
  );
}
