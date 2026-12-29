/** Input bar (4 sources), live HUD (key, chord, strum, BPM) and the instrument switcher for the Timeline page. */
import { useRef, useState } from "react";
import type { DragEvent, FormEvent } from "react";
import { INSTRUMENT_NAMES } from "../../lib/timeline/model";
import type { InstrumentView, StrumInfo } from "../../lib/timeline/types";

const btn =
  "inline-flex h-9 items-center justify-center gap-2 rounded-xl border border-[var(--color-ns-border)] bg-[var(--color-ns-raised)] px-3 text-xs font-semibold text-[var(--color-ns-text)] transition-all hover:border-[var(--color-ns-border-strong)] hover:bg-[var(--color-ns-hover)] disabled:cursor-not-allowed disabled:opacity-40";
const btnActive = "border-[var(--color-ns-purple)] bg-[color-mix(in_srgb,var(--color-ns-purple)_22%,transparent)]";

export type InputKind = "microphone" | "browser_tab" | "url" | "file";

export interface InputBarProps {
  busy: boolean;
  live: InputKind | null;
  onLive: (source: "microphone" | "browser_tab") => void;
  onStopLive: () => void;
  onUrl: (url: string) => void;
  onFile: (file: File) => void;
  /** Off in public mode. */
  links?: boolean;
  tabAudio?: boolean;
  /** Off until the user has ticked that they may use the file. */
  filesReady?: boolean;
}

export function InputBar({ busy, live, onLive, onStopLive, onUrl, onFile, links = true, tabAudio = true, filesReady = true }: InputBarProps) {
  const [url, setUrl] = useState("");
  const [dragging, setDragging] = useState(false);
  const fileRef = useRef<HTMLInputElement | null>(null);

  const submit = (e: FormEvent) => {
    e.preventDefault();
    if (url.trim()) onUrl(url.trim());
  };
  const drop = (e: DragEvent) => {
    e.preventDefault();
    setDragging(false);
    const file = e.dataTransfer.files?.[0];
    if (file) onFile(file);
  };

  return (
    <div className="grid gap-3 lg:grid-cols-[auto_auto_1fr_auto]" aria-label="Audio source">
      {live === "microphone" ? (
        <button type="button" className={`${btn} ${btnActive}`} onClick={onStopLive}>
          <span className="h-2 w-2 animate-pulse rounded-full bg-[var(--color-ns-red)]" /> Stop mic
        </button>
      ) : (
        <button type="button" className={btn} disabled={busy || live !== null} onClick={() => onLive("microphone")}>
          🎙 Live mic
        </button>
      )}
      {live === "browser_tab" ? (
        <button type="button" className={`${btn} ${btnActive}`} onClick={onStopLive}>
          <span className="h-2 w-2 animate-pulse rounded-full bg-[var(--color-ns-red)]" /> Stop tab capture
        </button>
      ) : tabAudio && (
        <button type="button" className={btn} disabled={busy || live !== null} onClick={() => onLive("browser_tab")}>
          🗔 Browser tab audio
        </button>
      )}
      {links && <form onSubmit={submit} className="flex min-w-0 gap-2">
        <input
          type="url"
          inputMode="url"
          value={url}
          onChange={(e) => setUrl(e.target.value)}
          placeholder="YouTube, Instagram, TikTok or media link"
          aria-label="Media link"
          disabled={busy || live !== null}
          className="h-9 min-w-0 flex-1 rounded-xl border border-[var(--color-ns-border)] bg-[var(--color-ns-bg-2)] px-3 text-xs text-[var(--color-ns-text)] placeholder:text-[var(--color-ns-muted)] focus:border-[var(--color-ns-purple)] focus:outline-none"
        />
        <button type="submit" className={btn} disabled={busy || live !== null || !url.trim()}>
          Analyze link
        </button>
      </form>}
      <div
        onDragOver={(e) => {
          e.preventDefault();
          setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={drop}
        className={`flex h-9 items-center justify-center rounded-xl border border-dashed px-3 text-xs transition-colors ${
          dragging ? "border-[var(--color-ns-purple)] bg-[var(--color-ns-hover)]" : "border-[var(--color-ns-border-strong)]"
        }`}
      >
        <button type="button" className="font-semibold text-[var(--color-ns-text)] disabled:opacity-40" disabled={busy || live !== null || !filesReady} onClick={() => fileRef.current?.click()}>
          Drop or choose a file
        </button>
        <input
          ref={fileRef}
          type="file"
          accept=".mp3,.wav,.flac,.m4a,.aiff,.aif,.ogg,.mp4,.webm,.mov,audio/*,video/*"
          className="hidden"
          aria-label="Audio file"
          onChange={(e) => {
            const file = e.target.files?.[0];
            if (file) onFile(file);
            e.target.value = "";
          }}
        />
      </div>
    </div>
  );
}

export interface HudProps {
  keyName: string | null;
  keyHint?: string | null;
  modulated: boolean;
  chord: string | null;
  passing: boolean;
  passingFunction?: string | null;
  /** The shape to play with the capo on (shown when a capo is recommended). */
  capoChord?: string | null;
  capo?: number | null;
  capoKey?: string | null;
  meter?: string | null;
  strum: (StrumInfo & { time: number }) | null;
  bpm: number | null;
  tuningHz: number | null;
  levelDb?: number | null;
}

const PASSING_NAMES: Record<string, string> = {
  bass_walk: "bass walk",
  chromatic_approach: "chromatic",
  secondary_dominant: "sec. dominant",
  suspension: "suspension",
};

function Badge({ label, value, accent, pulse }: { label: string; value: string; accent?: string; pulse?: boolean }) {
  return (
    <div
      className={`min-w-[96px] rounded-xl border px-3 py-2 transition-colors ${pulse ? "animate-pulse" : ""}`}
      style={{ borderColor: accent ?? "var(--color-ns-border)", background: "var(--color-ns-raised)" }}
    >
      <div className="text-[10px] font-semibold uppercase tracking-wider text-[var(--color-ns-muted)]">{label}</div>
      <div className="font-heading text-lg font-bold leading-tight text-[var(--color-ns-text)]" aria-live="polite">
        {value}
      </div>
    </div>
  );
}

export function LiveHud({ keyName, keyHint, modulated, chord, passing, passingFunction, capoChord, capo, capoKey, meter, strum, bpm, tuningHz, levelDb }: HudProps) {
  const chordLabel = passing ? `Chord · ${passingFunction ? (PASSING_NAMES[passingFunction] ?? "passing") : "passing"}` : "Chord";
  const chordValue = chord ? (capoChord && capoChord !== chord ? `${chord} (${capoChord})` : chord) : "…";
  const arrow = strum ? (strum.direction === "down" ? "↓" : strum.direction === "up" ? "↑" : "•") : "–";
  const strumLabel = strum ? `${arrow} ${Math.round(strum.strength * 100)}%` : "–";
  return (
    <div className="flex flex-wrap items-stretch gap-2" aria-label="Live analysis">
      <Badge label={modulated ? "Key · modulated" : "Key"} value={keyName ?? "…"} accent={modulated ? "var(--color-ns-amber)" : undefined} pulse={modulated} />
      {keyHint && <Badge label="Mode" value={keyHint.split(" ").slice(1).join(" ")} />}
      <Badge label={chordLabel} value={chordValue} accent={passing ? "var(--color-ns-amber)" : "var(--color-ns-purple)"} />
      <div key={strum?.time ?? "none"}>
        <Badge
          label={strum ? strum.articulation.replace("_", " ") : "Strum"}
          value={strumLabel}
          accent={strum ? (strum.direction === "up" ? "var(--color-ns-red)" : "var(--color-ns-cyan)") : undefined}
        />
      </div>
      <Badge label={meter ? `BPM · ${meter}` : "BPM"} value={bpm ? String(Math.round(bpm)) : "–"} />
      {capo !== undefined && capo !== null && (
        <Badge label={capo > 0 && capoKey ? `Capo · ${capoKey.split(" ")[0]} shapes` : "Capo"} value={capo > 0 ? `Fret ${capo}` : "None"} />
      )}
      <Badge label="Tuning" value={tuningHz ? `A=${tuningHz.toFixed(1)}` : "–"} />
      {levelDb !== undefined && levelDb !== null && (
        <div className="flex min-w-[96px] flex-col justify-center rounded-xl border border-[var(--color-ns-border)] bg-[var(--color-ns-raised)] px-3 py-2">
          <div className="text-[10px] font-semibold uppercase tracking-wider text-[var(--color-ns-muted)]">Input</div>
          <div className="mt-1 h-2 overflow-hidden rounded-full bg-[var(--color-ns-bg-2)]" role="meter" aria-label="Input level" aria-valuemin={-60} aria-valuemax={0} aria-valuenow={Math.round(levelDb)}>
            <div className="h-full bg-[var(--color-ns-mint)] transition-[width]" style={{ width: `${Math.max(0, Math.min(100, ((levelDb + 60) / 60) * 100))}%` }} />
          </div>
        </div>
      )}
    </div>
  );
}

export function InstrumentSwitcher({ value, onChange }: { value: InstrumentView; onChange: (v: InstrumentView) => void }) {
  const options: InstrumentView[] = ["guitar", "bass", "ukulele", "piano", "all"];
  return (
    <div role="radiogroup" aria-label="Instrument" className="flex flex-wrap gap-1.5">
      {options.map((o) => (
        <button key={o} type="button" role="radio" aria-checked={value === o} onClick={() => onChange(o)} className={`${btn} ${value === o ? btnActive : ""}`}>
          {INSTRUMENT_NAMES[o]}
        </button>
      ))}
    </div>
  );
}

export function Legend() {
  const item = (color: string, label: string) => (
    <span className="inline-flex items-center gap-1.5">
      <span className="h-2.5 w-2.5 rounded-full" style={{ background: color }} /> {label}
    </span>
  );
  return (
    <div className="flex flex-wrap gap-4 text-[11px] text-[var(--color-ns-muted)]">
      {item("#ff6578", "Melody")}
      {item("#8b5cf6", "Chord tone")}
      {item("#4da3ff", "Bass / root")}
      {item("#f5b84b", "Passing chord")}
      {item("#22c7d9", "Downstroke ↓")}
      {item("#ff6578", "Upstroke ↑")}
      {item("#55d69a", "Pluck •")}
    </div>
  );
}
