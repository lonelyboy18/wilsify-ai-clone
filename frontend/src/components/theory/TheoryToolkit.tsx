import { useDeferredValue, useEffect, useRef, useState, type PointerEvent as ReactPointerEvent } from "react";
import { audioEngine, playSynth, recipeForInstrument } from "../../lib/audio";
import { playSampledChord } from "../../lib/audio/soundfontPlayer";
import { stringVoiceFor, usesSynthVoice } from "../../lib/chords/play";
import { chordInstruments } from "../../lib/instruments/definitions";
import { KeyboardChord } from "../chords/KeyboardChord";
import { InstrumentPicker } from "../instruments/InstrumentPicker";
import { TheoryExplorer, type TheoryExplorerProps } from "./TheoryExplorer";
import {
  CIRCLE,
  PROGRESSIONS,
  chordMidis,
  indexAtTop,
  keyAt,
  rotationFor,
  keyName,
  parallelName,
  pretty,
  progressionChords,
  relativeName,
  signature,
  spell,
  type Mode,
  type ScaleNote,
} from "../../lib/theory/toolkit";
import type { KeyDefinition } from "../../lib/theory/keys";

type Tab = "circle" | "scales" | "chords" | "progressions" | "more";
const TABS: [Tab, string][] = [
  ["circle", "Circle of Fifths"],
  ["scales", "Scales"],
  ["chords", "Chords"],
  ["progressions", "Progressions"],
  ["more", "More tools"],
];

type Play = (midis: number[], arpeggio?: boolean) => void;

/**
 * Plays notes on the chosen instrument: sampled when its soundfont loads, otherwise (offline) the
 * instrument's synth recipe or plucked-string model — the same chain the chord cards use.
 */
async function playOn(instrumentId: string, midis: number[], arpeggio = false) {
  const voice = stringVoiceFor(instrumentId);
  const notes = !usesSynthVoice(instrumentId) && voice === "bass" ? midis.map((m) => m - 24) : midis;
  try {
    if (await playSampledChord(instrumentId, notes, { arpeggio })) return;
  } catch {
    // fall through to the offline voices
  }
  const recipe = recipeForInstrument(instrumentId);
  if (usesSynthVoice(instrumentId) && recipe) {
    await playSynth(recipe, notes, arpeggio ? "arpeggio" : "chord", 0.3);
    return;
  }
  const strings = { frets: notes.map(() => 0), tuningMidi: notes, instrument: voice };
  await (arpeggio ? audioEngine.playArpeggio({ ...strings, speed: "normal" }) : audioEngine.playChord({ ...strings, direction: "down" }));
}

const card = "rounded-2xl border border-[var(--color-ns-border)] bg-[var(--color-ns-card)] p-4 sm:p-5";
const label = "text-[0.6562rem] font-semibold uppercase tracking-wider text-[var(--color-ns-muted)]";

/* ─── Circle of fifths wheel ─── */

function point(r: number, deg: number): string {
  const a = (deg * Math.PI) / 180;
  return `${(160 + r * Math.sin(a)).toFixed(2)} ${(160 - r * Math.cos(a)).toFixed(2)}`;
}

function sector(r0: number, r1: number, i: number): string {
  const a0 = i * 30 - 15;
  const a1 = i * 30 + 15;
  return `M ${point(r1, a0)} A ${r1} ${r1} 0 0 1 ${point(r1, a1)} L ${point(r0, a1)} A ${r0} ${r0} 0 0 0 ${point(r0, a0)} Z`;
}

/** Rotation (deg) the wheel is showing right now, even mid-animation. */
function shownRotation(el: SVGGElement, target: number): number {
  const m = new DOMMatrix(getComputedStyle(el).transform);
  const deg = (Math.atan2(m.b, m.a) * 180) / Math.PI;
  return target + ((((deg - target) % 360) + 540) % 360) - 180;
}

interface Drag {
  last: number;
  moved: number;
  samples: [number, number][]; // [time ms, rotation deg]
  target: Element | null;
  /** Wheel centre on screen, measured once per drag so moves never force a layout. */
  cx: number;
  cy: number;
}

/**
 * The circle of fifths as a wheel you turn: drag it round (it keeps gliding a little when let go) and it
 * settles with the key under the marker on top. Tapping a key turns it to the top. Rotation is written to a
 * CSS variable, not React state, so dragging never re-renders the wheel and stays at full frame rate;
 * the labels counter-rotate so they always read upright.
 */
function Wheel({ index, mode, onPick }: { index: number; mode: Mode; onPick: (i: number, m: Mode, sound: boolean) => void }) {
  const key = keyAt(index, mode);
  const svg = useRef<SVGSVGElement | null>(null);
  const spin = useRef<SVGGElement>(null);
  const rot = useRef(0);
  const live = useRef(index);
  const drag = useRef<Drag | null>(null);

  const apply = (deg: number, ms = 0) => {
    rot.current = deg;
    const el = svg.current;
    if (!el) return;
    el.style.setProperty("--spin", ms ? `transform ${ms}ms cubic-bezier(.22,.9,.3,1)` : "none");
    el.style.setProperty("--rot", `${deg}deg`);
  };

  const settle = (i: number, m: Mode) => {
    const to = rotationFor(i, rot.current);
    apply(to, 280 + Math.min(Math.abs(to - rot.current), 240) * 1.6);
    live.current = i;
    onPick(i, m, true);
  };

  const angle = (e: ReactPointerEvent, cx: number, cy: number) => (Math.atan2(e.clientX - cx, cy - e.clientY) * 180) / Math.PI;

  const down = (e: ReactPointerEvent<SVGSVGElement>) => {
    if (e.button !== 0) return;
    try {
      e.currentTarget.setPointerCapture(e.pointerId);
    } catch {
      // synthetic or already-released pointer: dragging still works while it stays over the wheel
    }
    const now = spin.current ? shownRotation(spin.current, rot.current) : rot.current;
    apply(now);
    const r = e.currentTarget.getBoundingClientRect();
    const cx = r.left + r.width / 2;
    const cy = r.top + (r.height * (160 + 16)) / 336; // viewBox starts at y = −16 to make room for the marker
    drag.current = { last: angle(e, cx, cy), moved: 0, samples: [[e.timeStamp, now]], target: e.target as Element, cx, cy };
  };

  const move = (e: ReactPointerEvent<SVGSVGElement>) => {
    const d = drag.current;
    if (!d) return;
    const a = angle(e, d.cx, d.cy);
    const step = ((((a - d.last) % 360) + 540) % 360) - 180;
    d.last = a;
    d.moved += Math.abs(step);
    apply(rot.current + step);
    d.samples.push([e.timeStamp, rot.current]);
    if (d.samples.length > 6) d.samples.shift();
    const top = indexAtTop(rot.current);
    if (top !== live.current) {
      live.current = top;
      onPick(top, mode, false);
    }
  };

  const up = (e: ReactPointerEvent<SVGSVGElement>, cancelled = false) => {
    const d = drag.current;
    drag.current = null;
    if (!d) return;
    if (d.moved < 4 && !cancelled) {
      const hit = d.target?.closest<SVGGElement>("[data-i]");
      if (hit) return settle(Number(hit.dataset.i), hit.dataset.m as Mode);
    }
    // Fling: carry on at the release speed for a moment, then snap to the nearest key.
    // No movement in the last 90 ms means the finger stopped before letting go: no glide.
    const recent = d.samples.find(([t]) => e.timeStamp - t < 90);
    const speed = recent && e.timeStamp > recent[0] ? (rot.current - recent[1]) / (e.timeStamp - recent[0]) : 0; // deg per ms
    const glide = Math.max(-150, Math.min(150, speed * 200));
    settle(indexAtTop(rot.current + glide), mode);
  };

  const ring = (m: Mode, r0: number, r1: number, textR: number) =>
    CIRCLE.map((c, i) => {
      const active = i === index && m === mode;
      const name = m === "major" ? c.major : c.minor;
      const [x, y] = point(textR, i * 30).split(" ").map(Number);
      return (
        <g
          key={`${m}${i}`}
          data-i={i}
          data-m={m}
          role="button"
          tabIndex={0}
          aria-pressed={active}
          aria-label={`${name.replace(/m$/, " minor")}${m === "major" ? " major" : ""}`}
          className="cursor-pointer outline-none [&:focus-visible>path]:stroke-[var(--color-ns-amber)]"
          onKeyDown={(e) => (e.key === "Enter" || e.key === " ") && (e.preventDefault(), settle(i, m))}
        >
          <path
            d={sector(r0, r1, i)}
            fill={active ? "var(--color-ns-purple)" : m === "major" ? "var(--color-ns-raised)" : "var(--color-ns-bg)"}
            stroke="var(--color-ns-border)"
            strokeWidth={1.5}
            className="transition-colors duration-200"
          />
          <text
            x={x}
            y={y}
            textAnchor="middle"
            dominantBaseline="central"
            fontSize={m === "major" ? 17 : 12}
            fontWeight={active ? 800 : 700}
            fill={active ? "#fff" : m === "major" ? "var(--color-ns-text)" : "var(--color-ns-muted)"}
            pointerEvents="none"
            style={{ transform: "rotate(calc(var(--rot) * -1))", transformBox: "fill-box", transformOrigin: "center", transition: "var(--spin)" }}
          >
            {name}
          </text>
        </g>
      );
    });

  return (
    <div className={card}>
      <svg
        ref={(el) => {
          if (el && svg.current !== el) {
            svg.current = el;
            apply(-index * 30);
          }
        }}
        viewBox="0 -16 320 336"
        className="mx-auto h-auto w-full max-w-[340px] cursor-grab touch-none select-none active:cursor-grabbing"
        role="group"
        aria-label="Circle of fifths. Drag to turn, or use the left and right arrow keys."
        tabIndex={-1}
        onPointerDown={down}
        onPointerMove={move}
        onPointerUp={(e) => up(e)}
        onPointerCancel={(e) => up(e, true)}
        onKeyDown={(e) => {
          if (e.key === "ArrowRight") settle((index + 1) % 12, mode);
          if (e.key === "ArrowLeft") settle((index + 11) % 12, mode);
        }}
      >
        <g ref={spin} style={{ transform: "rotate(var(--rot))", transformOrigin: "160px 160px", transition: "var(--spin)" }}>
          {ring("major", 104, 156, 130)}
          {ring("minor", 62, 104, 83)}
        </g>
        <path d="M 151 -14 L 169 -14 L 160 0 Z" fill="var(--color-ns-amber)" aria-hidden />
        <circle cx={160} cy={160} r={58} fill="var(--color-ns-card)" stroke="var(--color-ns-border)" strokeWidth={1.5} pointerEvents="none" />
        <circle cx={160} cy={160} r={58} fill="var(--color-ns-card)" stroke="var(--color-ns-border)" strokeWidth={1.5} />
        <text x={160} y={152} pointerEvents="none" textAnchor="middle" fontSize={26} fontWeight={800} fill="var(--color-ns-text)">
          {pretty(key.tonic)}
        </text>
        <text x={160} y={176} pointerEvents="none" textAnchor="middle" fontSize={11} fill="var(--color-ns-muted)">
          {key.mode}
        </text>
      </svg>
      <p className="mt-2 text-center text-[0.6875rem] text-[var(--color-ns-dim)]">Turn the wheel or tap a key to hear it. Outer ring major, inner ring minor.</p>
    </div>
  );
}

/* ─── Staff ─── */

const STEP_E4 = 30; // bottom line of the treble staff
const GAP = 8; // half the distance between staff lines

function Staff({ notes }: { notes: ScaleNote[] }) {
  const bottom = 92;
  const y = (step: number) => bottom - (step - STEP_E4) * GAP;
  const x0 = 64;
  const dx = 40;
  const width = x0 + notes.length * dx + 10;
  return (
    <svg viewBox={`0 0 ${width} 132`} className="h-auto w-full rounded-xl bg-[#f8fafc]" role="img" aria-label={`Scale on the staff: ${notes.map((n) => n.name).join(" ")}`}>
      {[0, 2, 4, 6, 8].map((s) => (
        <line key={s} x1={6} x2={width - 6} y1={y(STEP_E4 + s)} y2={y(STEP_E4 + s)} stroke="#1e293b" strokeWidth={1.2} />
      ))}
      <text x={10} y={bottom + 12} fontSize={70} fill="#1e293b">
        𝄞
      </text>
      {notes.map((n, i) => {
        const x = x0 + i * dx + dx / 2;
        const ledgers: number[] = [];
        for (let s = STEP_E4 - 2; s >= n.step; s -= 2) ledgers.push(s);
        for (let s = STEP_E4 + 10; s <= n.step; s += 2) ledgers.push(s);
        return (
          <g key={i}>
            {ledgers.map((s) => (
              <line key={s} x1={x - 12} x2={x + 12} y1={y(s)} y2={y(s)} stroke="#1e293b" strokeWidth={1.2} />
            ))}
            {n.accidental && (
              <text x={x - 15} y={y(n.step) + 5} fontSize={16} textAnchor="middle" fill="#1e293b">
                {n.accidental}
              </text>
            )}
            <ellipse cx={x} cy={y(n.step)} rx={7.5} ry={5.5} fill="none" stroke="#1e293b" strokeWidth={2} transform={`rotate(-20 ${x} ${y(n.step)})`} />
          </g>
        );
      })}
    </svg>
  );
}

/* ─── Panels ─── */

function KeyCard({ keyDef }: { keyDef: KeyDefinition }) {
  return (
    <div className={card}>
      <p className="font-heading text-3xl font-extrabold text-[var(--color-ns-text)]">{keyName(keyDef)}</p>
      <dl className="mt-3 grid grid-cols-1 gap-2 text-sm sm:grid-cols-3">
        {[
          ["Key signature", signature(keyDef)],
          ["Relative key", relativeName(keyDef)],
          ["Parallel key", parallelName(keyDef)],
        ].map(([k, v]) => (
          <div key={k} className="rounded-xl border border-[var(--color-ns-border)] bg-[var(--color-ns-bg)] px-3 py-2">
            <dt className={label}>{k}</dt>
            <dd className="mt-0.5 font-semibold text-[var(--color-ns-text)]">{v}</dd>
          </div>
        ))}
      </dl>
      <p className="mt-3 text-xs leading-relaxed text-[var(--color-ns-muted)]">
        The relative key uses the same notes but starts somewhere else, so it feels {keyDef.mode === "major" ? "sadder" : "brighter"}. Keys next to each other on the
        wheel share all but one note, which is why songs often move between them.
      </p>
    </div>
  );
}

function ScalePanel({ keyDef, play }: { keyDef: KeyDefinition; play: Play }) {
  const notes = spell(keyDef.scaleNotes, 4, true);
  return (
    <div className={card}>
      <div className="flex items-center justify-between gap-3">
        <p className="font-heading text-lg font-bold text-[var(--color-ns-text)]">
          {keyName(keyDef)} scale
        </p>
        <button type="button" className="btn-primary rounded-full px-4 py-1.5 text-xs font-bold" onClick={() => void play(notes.map((n) => n.midi), true)}>
          ▶ Play scale
        </button>
      </div>
      <p className="mt-1 text-xs text-[var(--color-ns-muted)]">{notes.slice(0, 7).map((n) => n.name).join("  ·  ")}</p>
      <div className="mt-3 space-y-3">
        <Staff notes={notes} />
        <KeyboardChord keys={notes.map((n) => ({ midi: n.midi, name: n.name }))} caption={`${keyName(keyDef)} scale on the keys`} />
      </div>
    </div>
  );
}

/** The chord a playing progression is on: its scale degree (0 = I) and whether it's the 4-note version. */
interface Following {
  degree: number;
  sevenths: boolean;
}

function ChordsPanel({ keyDef, play, onExplore, follow }: { keyDef: KeyDefinition; play: Play; onExplore?: (symbol: string) => void; follow?: Following | null }) {
  const [ownSevenths, setSevenths] = useState(false);
  const [ownPicked, setPicked] = useState(0);
  // While a progression plays, this panel shows the chord being played; afterwards it returns to your own pick.
  const sevenths = follow ? follow.sevenths : ownSevenths;
  const picked = follow ? follow.degree : ownPicked;
  const set = sevenths ? keyDef.diatonicSevenths : keyDef.diatonicTriads;
  const chord = set[picked];
  return (
    <div className={card}>
      <div className="flex flex-wrap items-center justify-between gap-3">
        <p className="font-heading text-lg font-bold text-[var(--color-ns-text)]">
          Chords in {keyName(keyDef)}
          {follow && (
            <span className="ml-2 inline-flex items-center gap-1 rounded-full bg-[var(--color-ns-purple)]/15 px-2 py-0.5 align-middle text-[0.625rem] font-semibold text-[var(--color-ns-purple-light)]" role="status">
              <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-current" />
              Following the progression
            </span>
          )}
        </p>
        <div className="flex gap-1 rounded-full border border-[var(--color-ns-border)] bg-[var(--color-ns-bg)] p-1 text-[0.6875rem] font-semibold">
          {[false, true].map((s) => (
            <button
              key={String(s)}
              type="button"
              aria-pressed={sevenths === s}
              onClick={() => setSevenths(s)}
              className={`rounded-full px-3 py-1 ${sevenths === s ? "bg-[var(--color-ns-purple)] text-white" : "text-[var(--color-ns-muted)]"}`}
            >
              {s ? "4-note (7th)" : "3-note"}
            </button>
          ))}
        </div>
      </div>
      <div className="mt-3 grid grid-cols-4 gap-2 sm:grid-cols-7">
        {set.map((c, i) => (
          <button
            key={c.degree}
            type="button"
            aria-pressed={picked === i}
            onClick={() => {
              setPicked(i);
              void play(chordMidis(c.notes));
            }}
            className={`flex flex-col items-center rounded-xl border px-1 py-2.5 transition-colors ${
              picked === i
                ? "border-[var(--color-ns-purple)] bg-[var(--color-ns-purple)] text-white"
                : "border-[var(--color-ns-border)] bg-[var(--color-ns-raised)] text-[var(--color-ns-text)] hover:border-[var(--color-ns-purple)]/60"
            }`}
          >
            <span className="text-[0.625rem] font-semibold opacity-80">{c.romanNumeral}</span>
            <span className="font-heading text-sm font-extrabold">{pretty(c.chordSymbol)}</span>
          </button>
        ))}
      </div>
      <div className="mt-4 flex flex-wrap items-center justify-between gap-3 rounded-xl border border-[var(--color-ns-border)] bg-[var(--color-ns-bg)] p-3">
        <div>
          <p className="font-heading text-base font-bold text-[var(--color-ns-text)]">{pretty(chord.chordSymbol)}</p>
          <p className="text-xs text-[var(--color-ns-muted)]">Notes: {chord.notes.map(pretty).join(" · ")}</p>
        </div>
        {onExplore && (
          <button type="button" onClick={() => onExplore(chord.chordSymbol.replace(/♯/g, "#").replace(/♭/g, "b"))} className="rounded-full border border-[var(--color-ns-border)] px-3 py-1.5 text-[0.6875rem] font-semibold text-[var(--color-ns-muted)] hover:text-[var(--color-ns-text)]">
            How to play it →
          </button>
        )}
      </div>
      <div className="mt-3">
        <KeyboardChord keys={chordMidis(chord.notes).map((midi, i) => ({ midi, name: pretty(chord.notes[i]) }))} caption={`${pretty(chord.chordSymbol)} on the keys`} />
      </div>
      <p className="mt-2 text-[0.6875rem] text-[var(--color-ns-dim)]">Capital numerals are major chords, small ones are minor, ° means diminished.</p>
    </div>
  );
}

function ProgressionsPanel({ keyDef, mode, play, onChord }: { keyDef: KeyDefinition; mode: Mode; play: Play; onChord?: (f: Following | null) => void }) {
  const [now, setNow] = useState<{ p: number; c: number } | null>(null);
  const timers = useRef<number[]>([]);
  const stop = () => {
    timers.current.forEach(clearTimeout);
    timers.current = [];
    setNow(null);
    onChord?.(null);
  };
  useEffect(
    () => () => {
      timers.current.forEach(clearTimeout);
      onChord?.(null);
    },
    [onChord],
  );

  const start = (p: number) => {
    stop();
    const chords = progressionChords(keyDef, PROGRESSIONS[mode][p]);
    chords.forEach((c, i) =>
      timers.current.push(
        window.setTimeout(() => {
          setNow({ p, c: i });
          onChord?.({ degree: PROGRESSIONS[mode][p].degrees[i], sevenths: !!PROGRESSIONS[mode][p].sevenths });
          void play(chordMidis(c.notes));
        }, i * 1100),
      ),
    );
    timers.current.push(
      window.setTimeout(() => {
        setNow(null);
        onChord?.(null);
      }, chords.length * 1100 + 600),
    );
  };

  return (
    <div className={card}>
      <p className="font-heading text-lg font-bold text-[var(--color-ns-text)]">Progressions in {keyName(keyDef)}</p>
      <p className="mt-1 text-xs text-[var(--color-ns-muted)]">Chord patterns thousands of songs use. Press play to hear them in this key.</p>
      <div className="mt-3 space-y-2">
        {PROGRESSIONS[mode].map((prog, p) => {
          const chords = progressionChords(keyDef, prog);
          const playing = now?.p === p;
          return (
            <div key={prog.name} className="flex items-center gap-3 rounded-xl border border-[var(--color-ns-border)] bg-[var(--color-ns-raised)] px-4 py-3">
              <div className="min-w-0 flex-1">
                <p className="text-xs font-bold text-[var(--color-ns-text)]">
                  {prog.name} <span className="ml-1 font-normal text-[var(--color-ns-muted)]">{chords.map((c) => c.romanNumeral).join(" – ")}</span>
                </p>
                <p className="mt-1 flex flex-wrap gap-x-3 font-heading text-base font-extrabold">
                  {chords.map((c, i) => (
                    <span key={i} className={playing && now?.c === i ? "text-[var(--color-ns-purple-light)]" : "text-[var(--color-ns-text)]"}>
                      {pretty(c.chordSymbol)}
                    </span>
                  ))}
                </p>
              </div>
              <button
                type="button"
                aria-label={playing ? `Stop ${prog.name}` : `Play ${prog.name}`}
                onClick={() => (playing ? (stop(), audioEngine.stop()) : start(p))}
                className="flex h-9 w-9 shrink-0 items-center justify-center rounded-full bg-[var(--color-ns-purple)] text-white"
              >
                {playing ? "■" : "▶"}
              </button>
            </div>
          );
        })}
      </div>
    </div>
  );
}

/**
 * Theory Toolkit: the circle of fifths drives everything — pick a key and see its scale, its seven chords and
 * common progressions, all playable. The older theory lab tools live on under "More tools".
 */
export function TheoryToolkit({
  currentInstrumentId = "piano",
  onNavigateToTab,
  onInstrumentChange,
}: TheoryExplorerProps & { onInstrumentChange?: (id: string) => void }) {
  const [tab, setTab] = useState<Tab>("circle");
  const [index, setIndex] = useState(0);
  const [mode, setMode] = useState<Mode>("major");
  const [following, setFollowing] = useState<Following | null>(null);
  // The wheel follows the drag live; the panels beside it catch up at low priority so turning never stutters.
  const shownIndex = useDeferredValue(index);
  const shownMode = useDeferredValue(mode);
  const keyDef = keyAt(shownIndex, shownMode);
  const play: Play = (midis, arpeggio) => void playOn(currentInstrumentId, midis, arpeggio);

  const pick = (i: number, m: Mode, sound = true) => {
    setIndex(i);
    setMode(m);
    if (sound) play(chordMidis(keyAt(i, m).diatonicTriads[0].notes));
  };
  const explore = (s: string) => onNavigateToTab?.("explorer", s);

  return (
    <div className="space-y-4">
      <div className={card}>
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div>
            <h2 className="font-heading text-xl font-bold text-[var(--color-ns-text)] sm:text-2xl">Theory Toolkit</h2>
            <p className="mt-0.5 text-xs text-[var(--color-ns-muted)]">Turn the circle of fifths to a key, then hear its scale, chords and progressions.</p>
          </div>
          {onInstrumentChange && (
            <div className="w-full sm:w-56">
              <InstrumentPicker label="Sound" variant="field" value={currentInstrumentId} definitions={chordInstruments()} onChange={onInstrumentChange} />
            </div>
          )}
        </div>
        <div className="mt-3 flex flex-wrap gap-1.5" role="tablist" aria-label="Theory Toolkit sections">
          {TABS.map(([t, name]) => (
            <button
              key={t}
              type="button"
              role="tab"
              aria-selected={tab === t}
              onClick={() => setTab(t)}
              className={`rounded-full px-4 py-1.5 text-xs font-semibold transition-colors ${
                tab === t ? "bg-[var(--color-ns-purple)] text-white" : "border border-[var(--color-ns-border)] text-[var(--color-ns-muted)] hover:text-[var(--color-ns-text)]"
              }`}
            >
              {name}
            </button>
          ))}
        </div>
      </div>

      {tab === "more" ? (
        <TheoryExplorer currentInstrumentId={currentInstrumentId} onNavigateToTab={onNavigateToTab} />
      ) : (
        <div className="grid grid-cols-1 gap-4 lg:grid-cols-[minmax(0,360px)_minmax(0,1fr)]">
          <div className="space-y-3 self-start lg:sticky lg:top-4">
            <div className="flex w-fit gap-1 rounded-full border border-[var(--color-ns-border)] bg-[var(--color-ns-bg)] p-1 text-xs font-semibold">
              {(["major", "minor"] as Mode[]).map((m) => (
                <button
                  key={m}
                  type="button"
                  aria-pressed={mode === m}
                  onClick={() => pick(index, m)}
                  className={`rounded-full px-4 py-1 capitalize ${mode === m ? "bg-[var(--color-ns-purple)] text-white" : "text-[var(--color-ns-muted)]"}`}
                >
                  {m}
                </button>
              ))}
            </div>
            <Wheel index={index} mode={mode} onPick={pick} />
          </div>
          <div className="min-w-0 space-y-4">
            {tab === "circle" && <KeyCard keyDef={keyDef} />}
            {(tab === "circle" || tab === "scales") && <ScalePanel keyDef={keyDef} play={play} />}
            {(tab === "circle" || tab === "chords") && <ChordsPanel keyDef={keyDef} play={play} onExplore={explore} follow={following} />}
            {(tab === "circle" || tab === "progressions") && <ProgressionsPanel key={`${shownIndex}${shownMode}`} keyDef={keyDef} mode={shownMode} play={play} onChord={setFollowing} />}
          </div>
        </div>
      )}
    </div>
  );
}
