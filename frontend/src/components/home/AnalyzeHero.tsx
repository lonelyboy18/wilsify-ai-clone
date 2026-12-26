import { useEffect, useRef, useState } from "react";
import { chordFill } from "../../lib/chordSync";
import { useSettings } from "../../lib/settings/settingsContext";
import { ICON, Icon } from "./icons";

const FORMATS = "MP3, WAV, M4A, FLAC, MP4, MOV or WEBM, up to 100 MB";

interface AnalyzeHeroProps {
  onPickFile: () => void;
  onDropFile: (file: File) => void;
  onTrySample: () => void;
}

/** A short progression, coloured the way Wilsify colours a real song. */
const PREVIEW = [
  { symbol: "G", notes: "G, B, D", kind: "Major chord", start: 0, beats: 3 },
  { symbol: "Em", notes: "E, G, B", kind: "Minor chord", start: 3, beats: 3 },
  { symbol: "Cadd9", notes: "C, E, G, D", kind: "Major with an added note", start: 6, beats: 3 },
  { symbol: "Am7", notes: "A, C, E, G", kind: "Minor with a 7th", start: 9, beats: 3 },
  { symbol: "Dsus4", notes: "D, G, A", kind: "Quick passing chord", start: 12, beats: 1 },
  { symbol: "D", notes: "D, F#, A", kind: "Major chord", start: 13, beats: 3 },
];
const BEATS = 16;
const SWEEP_MS = 12_000;
const chordAt = (beat: number) => Math.max(0, PREVIEW.findLastIndex((c) => c.start <= beat));

const BARS_PER_BEAT = 6;
/** Repeatable "randomness", so the drawing is the same on every visit. */
const wobble = (i: number, seed: number) => Math.abs(Math.sin(i * 12.9898 + seed * 78.233) * 43758.5453) % 1;

/** Each part is drawn the way it behaves: drums hit on the beat, bass and keys follow the chords, the voice sings in phrases. */
const PARTS: { name: string; color: string; level: (beat: number, i: number) => number }[] = [
  {
    name: "Vocals",
    color: "light-dark(#1456e0, #5b93ff)",
    level: (beat, i) => Math.max(0.06, Math.sin((beat % 5.5) * 0.66) * (0.55 + 0.45 * wobble(i, 1)) * (beat % 5.5 < 4.7 ? 1 : 0)),
  },
  {
    name: "Guitar",
    color: "light-dark(#2f9fe0, #7fdcff)",
    level: (beat, i) => (0.85 - 0.6 * ((beat * 2) % 1)) * (0.6 + 0.4 * wobble(i, 2)),
  },
  {
    name: "Keys",
    color: "light-dark(#0b2f86, #a9c5ff)",
    level: (beat, i) => 0.62 * Math.exp(-(beat - PREVIEW[chordAt(beat)].start) * 0.35) + 0.16 * wobble(i, 3) + 0.08,
  },
  {
    name: "Bass",
    color: "light-dark(#6f9bf5, #3f78ee)",
    level: (beat, i) => 0.75 * Math.exp(-(beat % 1.5) * 0.7) + 0.1 * wobble(i, 4),
  },
  {
    name: "Drums",
    color: "#ffb423",
    level: (beat, i) => (Math.floor(beat) % 2 ? 1 : 0.8) * Math.exp(-(beat % 1) * 5) + 0.28 * Math.exp(-((beat + 0.5) % 1) * 7) + 0.05 * wobble(i, 5),
  },
];

const WAVES = PARTS.map((part) =>
  Array.from({ length: BEATS * BARS_PER_BEAT }, (_, i) => {
    const half = Math.max(1, Math.min(1, part.level(i / BARS_PER_BEAT, i)) * 14);
    return `M${i * 4 + 2} ${(15 - half).toFixed(1)}V${(15 + half).toFixed(1)}`;
  }).join("")
);

function Wave({ d, className }: { d: string; className?: string }) {
  return (
    <svg viewBox={`0 0 ${BEATS * BARS_PER_BEAT * 4} 30`} preserveAspectRatio="none" className={`absolute inset-0 h-full w-full ${className ?? ""}`} aria-hidden="true">
      <path d={d} stroke="currentColor" strokeWidth={2.4} fill="none" />
    </svg>
  );
}

/** One song with its chords and every instrument. The line keeps playing through it until paused or a chord is picked. */
function SongPreview({ playing, setPlaying }: { playing: boolean; setPlaying: (on: boolean) => void }) {
  const { reduceMotion } = useSettings();
  const [picked, setPicked] = useState(0);
  const [muted, setMuted] = useState<string[]>([]);
  const song = useRef<HTMLDivElement>(null);
  const at = useRef(0);
  const chord = PREVIEW[picked];

  function moveTo(beat: number) {
    at.current = beat;
    const el = song.current;
    if (!el) return;
    el.style.setProperty("--at", `${(beat / BEATS) * 100}%`);
    PARTS.forEach((part, i) => el.style.setProperty(`--level-${i}`, Math.min(1, part.level(beat, Math.floor(beat * BARS_PER_BEAT))).toFixed(2)));
  }

  useEffect(() => {
    if (!playing || reduceMotion) {
      moveTo(at.current);
      return;
    }
    let frame = 0;
    let before = performance.now();
    const step = (now: number) => {
      // A hidden tab stops the frames; the cap keeps the line from jumping when it comes back.
      const beat = (at.current + (Math.min(100, Math.max(0, now - before)) / SWEEP_MS) * BEATS) % BEATS;
      before = now;
      moveTo(beat);
      setPicked(chordAt(beat));
      frame = requestAnimationFrame(step);
    };
    frame = requestAnimationFrame(step);
    return () => cancelAnimationFrame(frame);
  }, [playing, reduceMotion]);

  function pick(i: number) {
    setPlaying(false);
    setPicked(i);
    moveTo(PREVIEW[i].start + PREVIEW[i].beats / 2);
  }

  return (
    <div className="min-w-0 rounded-[24px] bg-[var(--color-ns-card)] p-5 shadow-[0_24px_48px_-28px_rgba(5,20,70,0.45)] @min-[1000px]:p-6">
      <div className="flex items-end justify-between gap-4">
        <p key={picked} className="hero-chord font-heading text-[3rem] font-extrabold leading-none text-[var(--color-ns-text)]" style={{ letterSpacing: "-0.05em" }}>
          {chord.symbol}
        </p>
        <p className="text-right text-[0.8125rem] leading-snug text-[var(--color-ns-muted)]">
          {chord.kind}
          <span className="block text-[0.9375rem] font-bold text-[var(--color-ns-text)]">{chord.notes}</span>
        </p>
      </div>

      <div className="mt-5 grid grid-cols-[52px_1fr] gap-x-2" style={{ gridTemplateRows: "44px auto" }}>
        {!reduceMotion && (
          <button
            type="button"
            onClick={() => setPlaying(!playing)}
            aria-label={playing ? "Pause the animation" : "Play the animation"}
            className="motion-press flex h-11 w-11 items-center justify-center rounded-full bg-[var(--color-ns-raised)] text-[var(--color-ns-text)] hover:bg-[var(--color-ns-hover)] focus-visible:outline-2 focus-visible:outline-offset-2"
          >
            <svg width="15" height="15" viewBox="0 0 16 16" fill="currentColor" aria-hidden="true">
              {playing ? <path d="M3 2h3.4v12H3zM9.6 2H13v12H9.6z" /> : <path d="M4 1.8v12.4L14 8z" />}
            </svg>
          </button>
        )}
        <div role="group" aria-label="Example song. Pick a chord" className="col-start-2 flex gap-[3px]">
          {PREVIEW.map((c, i) => {
            const quick = c.beats === 1;
            const block = chordFill(c.symbol, quick);
            return (
              <button
                key={c.symbol}
                type="button"
                onClick={() => pick(i)}
                aria-pressed={i === picked}
                aria-label={`${c.symbol}: ${c.notes}`}
                className="flex min-w-0 items-center justify-center rounded-[9px] font-heading text-xs font-extrabold tracking-tight transition-shadow duration-150 hover:brightness-110 focus-visible:outline-2 focus-visible:outline-offset-2 @min-[1000px]:text-sm"
                style={{
                  flex: `${c.beats} 1 0`,
                  background: block.bg,
                  color: block.fg,
                  boxShadow: i === picked ? "0 0 0 2px var(--color-ns-card), 0 0 0 4px var(--color-ns-text)" : undefined,
                }}
              >
                <span className={quick ? "text-[0.625rem] [writing-mode:vertical-rl]" : undefined}>{c.symbol}</span>
              </button>
            );
          })}
        </div>

        <div className="row-start-2 mt-3 flex flex-col gap-1">
          {PARTS.map((part) => {
            const off = muted.includes(part.name);
            return (
              <button
                key={part.name}
                type="button"
                aria-pressed={!off}
                onClick={() => setMuted((m) => (off ? m.filter((n) => n !== part.name) : [...m, part.name]))}
                className={`h-8 rounded-md text-left text-[0.8125rem] font-semibold hover:text-[var(--color-ns-text)] focus-visible:outline-2 ${
                  off ? "text-[var(--color-ns-dim)] line-through" : "text-[var(--color-ns-muted)]"
                }`}
              >
                {part.name}
              </button>
            );
          })}
        </div>

        <div ref={song} className="relative row-start-2 mt-3 flex flex-col gap-1" style={{ ["--at" as string]: "0%" }}>
          {PARTS.map((part, i) => (
            <div key={part.name} className="hero-lane relative h-8 transition-opacity duration-200" style={{ animationDelay: `${250 + i * 90}ms`, color: part.color, opacity: muted.includes(part.name) ? 0.12 : 1 }}>
              <Wave d={WAVES[i]} className="opacity-30" />
              <Wave d={WAVES[i]} className="[clip-path:inset(0_calc(100%-var(--at))_0_0)]" />
              <span
                aria-hidden="true"
                className="absolute top-1/2 z-10 -ml-1.5 -mt-1.5 h-3 w-3 rounded-full border-2 border-[var(--color-ns-card)] bg-current"
                style={{ left: "var(--at)", transform: `scale(calc(0.7 + var(--level-${i}, 0) * 0.9))` }}
              />
            </div>
          ))}
          <span aria-hidden="true" className="absolute -bottom-1 -top-2 w-0.5 -translate-x-1/2 rounded-full bg-[var(--color-ns-text)]" style={{ left: "var(--at)" }} />
        </div>
      </div>
    </div>
  );
}

/** Five strings swinging behind the banner. Each one repeats every 400 units, so sliding by 400 loops cleanly. */
const STRINGS = [0, 1, 2, 3, 4].map((n) => {
  const y = 60 + n * 34;
  const swing = 16 + n * 5;
  return { d: `M0 ${y}q100 ${-swing} 200 0t200 0t200 0t200 0t200 0t200 0t200 0t200 0`, seconds: 11 + n * 3 };
});

function Strings({ playing }: { playing: boolean }) {
  return (
    <svg viewBox="0 0 1200 260" preserveAspectRatio="none" className="pointer-events-none absolute inset-x-0 bottom-0 h-4/5 w-full" aria-hidden="true">
      {STRINGS.map((string, i) => (
        <path
          key={i}
          d={string.d}
          className="hero-string"
          style={{ animationDuration: `${string.seconds}s`, animationPlayState: playing ? "running" : "paused" }}
          fill="none"
          stroke="light-dark(#8db6ff, #3b62c4)"
          strokeOpacity={0.55 - i * 0.07}
          strokeWidth={1 + i * 0.45}
          vectorEffect="non-scaling-stroke"
        />
      ))}
    </svg>
  );
}

export function AnalyzeHero({ onPickFile, onDropFile, onTrySample }: AnalyzeHeroProps) {
  const [dragging, setDragging] = useState(false);
  const [playing, setPlaying] = useState(true);

  return (
    <section
      aria-labelledby="analyze-hero-title"
      className="@container relative overflow-hidden rounded-[28px] bg-[var(--hero-bg)]"
      onDragOver={(e) => {
        e.preventDefault();
        setDragging(true);
      }}
      onDragLeave={(e) => {
        if (!e.currentTarget.contains(e.relatedTarget as Node | null)) setDragging(false);
      }}
      onDrop={(e) => {
        e.preventDefault();
        setDragging(false);
        const file = e.dataTransfer.files?.[0];
        if (file) onDropFile(file);
      }}
    >
      <Strings playing={playing} />

      <div className="relative grid gap-8 p-6 @min-[760px]:grid-cols-[1fr_1.05fr] @min-[760px]:items-center @min-[760px]:gap-10 @min-[760px]:p-10">
        <div>
          <h2
            id="analyze-hero-title"
            className="font-heading text-[2.5rem] font-extrabold leading-[1.02] text-[var(--color-ns-text)] @min-[1000px]:text-[3.375rem]"
            style={{ letterSpacing: "-0.045em" }}
          >
            <span className="hero-line">Hear a song.</span> <span className="hero-line [animation-delay:120ms]">See every chord.</span>
          </h2>
          <p className="mt-4 max-w-[400px] text-[1.0625rem] leading-relaxed text-[var(--color-ns-muted)]">
            Give Wilsify a song and it shows the key, the tempo and which chord to play at every second.
          </p>
          <div className="mt-6 flex flex-wrap gap-2.5">
            <button type="button" onClick={onPickFile} className="ns-btn-primary motion-press min-h-[50px] px-6 text-base">
              Upload a song
            </button>
            <button
              type="button"
              onClick={onTrySample}
              className="motion-press min-h-[50px] rounded-[14px] bg-[var(--color-ns-card)] px-5 text-base font-bold text-[var(--color-ns-text)] hover:bg-[var(--color-ns-raised)]"
            >
              Try a sample
            </button>
          </div>
          <p className="mt-4 text-[0.8125rem] leading-relaxed text-[var(--color-ns-muted)]">Or drop a file here: {FORMATS}</p>
        </div>

        <SongPreview playing={playing} setPlaying={setPlaying} />
      </div>

      {dragging && (
        <div
          className="pointer-events-none absolute inset-2 z-30 flex items-center justify-center rounded-[22px] border-2 border-dashed border-[var(--color-ns-purple-light)] bg-[var(--color-ns-bg)]/95"
          role="status"
        >
          <p className="flex items-center gap-2 font-heading text-lg font-bold text-[var(--color-ns-text)]">
            <Icon size={20} className="text-[var(--color-ns-purple-light)]">
              {ICON.upload}
            </Icon>
            Drop audio or video to start analysis
          </p>
        </div>
      )}
    </section>
  );
}
