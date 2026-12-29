/** Where notes sit on a guitar in standard tuning. The server solves the whole song; this only moves what the user changes. */
import type { SheetModel, SheetNote } from "../sheetEdit";

/** String number (1 = high E) → open-string MIDI pitch. */
export const OPEN: Record<number, number> = { 6: 40, 5: 45, 4: 50, 3: 55, 2: 59, 1: 64 };
export const STRINGS = [1, 2, 3, 4, 5, 6];
export const MAX_FRET = 22;
/** Onsets this close are plucked together, so each needs its own string (backend guitar_tab.SIMULTANEOUS_S). */
export const TOGETHER_S = 0.035;

const onNeck = (fret: number) => fret >= 0 && fret <= MAX_FRET;
export const isPlaced = (n: SheetNote) => n.string !== undefined && n.fret !== undefined && OPEN[n.string] + n.fret === n.midi;

/** The free string that keeps the hand nearest to fret `near`, or null when no string can play it. */
export function findString(midi: number, taken: ReadonlySet<number>, near: number): number | null {
  const options = STRINGS.filter((s) => !taken.has(s) && onNeck(midi - OPEN[s]));
  return options.sort((a, b) => Math.abs(midi - OPEN[a] - near) - Math.abs(midi - OPEN[b] - near))[0] ?? null;
}

export interface PlayedNote {
  /** Index in the saved model's notes. */
  index: number;
  start: number;
  end: number;
  midi: number;
  string: number;
  fret: number;
  /** Strings 4-6 are usually the thumb's in fingerstyle. A guess: nobody can hear which finger played. */
  thumb: boolean;
  velocity: number;
  edited: boolean;
}

/** Quarter notes from bar 1 → seconds, along the song's own beats. */
export function secondsAt(model: SheetModel, quarter: number): number {
  const b = model.beatTimes ?? [];
  if (b.length < 2) return (quarter * 60) / model.bpm;
  let i = b.findIndex(([q]) => q > quarter);
  i = i < 0 ? b.length - 1 : Math.max(1, i);
  const [[q0, t0], [q1, t1]] = [b[i - 1], b[i]];
  return t0 + ((quarter - q0) / (q1 - q0 || 1)) * (t1 - t0);
}

/** Every note plucked together on its own string: the way that moves the fewest notes off their string, or an octave. */
function assign<T extends { n: SheetNote }>(slice: T[], shift: number, near: number): [T, number, number][] {
  let best: { cost: number; at: [T, number, number][] } = { cost: Infinity, at: [] };
  const seek = (k: number, taken: number, cost: number, at: [T, number, number][]) => {
    if (cost >= best.cost) return;
    if (k === slice.length) {
      best = { cost, at };
      return;
    }
    const x = slice[k];
    const target = x.n.midi + shift;
    for (const octave of [0, 12, -12]) {
      for (const s of STRINGS) {
        const fret = target + octave - OPEN[s];
        if (taken & (1 << s) || !onNeck(fret)) continue;
        const stays = s === x.n.string && isPlaced(x.n) && !octave;
        seek(k + 1, taken | (1 << s), cost + (stays ? 0 : 10 + Math.abs(fret - near)) + (octave ? 100 : 0), [...at, [x, s, target + octave]]);
      }
    }
    seek(k + 1, taken, cost + 1000, at); // more notes at once than the guitar can hold
  };
  seek(0, 0, 0, []);
  return best.at;
}

/**
 * The model's notes in the recording's seconds, as played `shift` semitones away (transpose up, capo down). A note stays
 * on its string when the fret still exists, else it moves to the nearest free one; off the guitar's range it folds back by
 * an octave, as the sheet does.
 */
export function playedNotes(model: SheetModel, shift = 0): PlayedNote[] {
  const notes = model.notes
    .map((n, index) => ({ n, index, start: n.t0 ?? secondsAt(model, n.start), end: n.t1 ?? secondsAt(model, n.end) }))
    .sort((a, b) => a.start - b.start || a.n.midi - b.n.midi);
  const out: PlayedNote[] = [];
  let near = 2;
  for (let i = 0; i < notes.length; ) {
    let j = i;
    while (j < notes.length && notes[j].start - notes[i].start <= TOGETHER_S) j++;
    const slice = notes.slice(i, j);
    for (const [x, string, midi] of assign(slice, shift, near)) {
      const fret = midi - OPEN[string];
      if (fret > 0) near = fret;
      out.push({
        index: x.index, start: x.start, end: Math.max(x.end, x.start + 0.05), midi, string, fret,
        thumb: x.n.rightFinger ? x.n.rightFinger === "p" : (x.n.string ?? string) >= 4,
        velocity: x.n.velocity ?? 1, edited: Boolean(x.n.edited),
      });
    }
    i = j;
  }
  return out;
}

// ── corrections (each returns a new model) ─────────────────────────────────

const change = (model: SheetModel, index: number, patch: Partial<SheetNote>): SheetModel => ({
  ...model,
  notes: model.notes.map((n, i) => (i === index ? { ...n, leftFinger: undefined, technique: null, ...patch, edited: true } : n)),
});

/** One semitone up or down on the same string when it has that fret, else on the nearest one. */
export function moveFret(model: SheetModel, index: number, by: number): SheetModel {
  const n = model.notes[index];
  const midi = n.midi + by;
  if (midi < OPEN[6] || midi > OPEN[1] + MAX_FRET) return model;
  const string = n.string !== undefined && onNeck(midi - OPEN[n.string]) ? n.string : findString(midi, new Set(), n.fret ?? 0);
  return string === null ? model : change(model, index, { midi, string, fret: midi - OPEN[string] });
}

/** The same pitch on the next string that has it: by = -1 towards the high E, +1 towards the low E. */
export function moveString(model: SheetModel, index: number, by: 1 | -1): SheetModel {
  const n = model.notes[index];
  const string = (n.string ?? 1) + by;
  if (!OPEN[string] || !onNeck(n.midi - OPEN[string])) return model;
  return change(model, index, { string, fret: n.midi - OPEN[string] });
}

export const removeNote = (model: SheetModel, index: number): SheetModel => ({ ...model, notes: model.notes.filter((_, i) => i !== index) });

// ── moving a phrase along the neck ─────────────────────────────────────────

/** A silence of this many beats between two plucks ends a phrase (never less than PAUSE_S). */
const PAUSE_BEATS = 1.6;
const PAUSE_S = 0.7;
/** Frets the hand covers without moving. */
const BOX = 4;

/** The phrase around a note: up to the next pause on both sides, and no further than the bar before and the bar after. */
export function phraseAround(played: PlayedNote[], index: number, bars: number[], bpm: number): number[] {
  const at = played.findIndex((n) => n.index === index);
  if (at < 0) return [];
  const pause = Math.max(PAUSE_S, (PAUSE_BEATS * 60) / (bpm || 120));
  const bar = bars.filter((b) => b <= played[at].start + 0.09).length - 1;
  const [from, to] = [bars[bar - 1] ?? -Infinity, bars[bar + 2] ?? Infinity];
  const inside = (n: PlayedNote) => n.start >= from - 0.09 && n.start < to - 0.09;
  let [a, b] = [at, at];
  while (a > 0 && played[a].start - played[a - 1].start < pause && inside(played[a - 1])) a--;
  while (b < played.length - 1 && played[b + 1].start - played[b].start < pause && inside(played[b + 1])) b++;
  return played.slice(a, b + 1).map((n) => n.index);
}

/** A slice on free strings with the hand at fret `hand`: what it costs, and the string of each note. Null = can't be played. */
function inBox(slice: { shown: number; own: number }[], hand: number, up: boolean): { cost: number; strings: number[] } | null {
  let best: { cost: number; strings: number[] } | null = null;
  const seek = (k: number, cost: number, strings: number[]) => {
    if (best && cost >= best.cost) return;
    if (k === slice.length) {
      best = { cost, strings };
      return;
    }
    for (const s of STRINGS) {
      const fret = slice[k].shown - OPEN[s];
      if (strings.includes(s) || !onNeck(fret) || !onNeck(slice[k].own - OPEN[s])) continue;
      const out = Math.max(hand - fret, fret - (hand + BOX - 1), 0);
      seek(k + 1, cost + (fret === 0 ? (up ? 1.5 : 0.2) : out === 0 ? 0 : 1 + out), [...strings, s]);
    }
  };
  seek(0, 0, []);
  return best;
}

/**
 * The same notes, played lower (-1, towards the nut) or higher (+1) on the neck: the nearest place where the hand can hold
 * them. Null when there is none. Only strings and frets change.
 */
export function movePhrase(model: SheetModel, played: PlayedNote[], phrase: number[], by: 1 | -1): SheetModel | null {
  const notes = played.filter((n) => phrase.includes(n.index));
  if (!notes.length) return null;
  const slices: PlayedNote[][] = [];
  for (const n of notes) {
    const last = slices[slices.length - 1];
    if (last && n.start - last[0].start <= TOGETHER_S) last.push(n);
    else slices.push([n]);
  }
  const height = (frets: number[]) => frets.reduce((a, b) => a + b, 0) / frets.length;
  const now = height(notes.map((n) => n.fret));
  let best: { cost: number; strings: number[][] } | null = null;
  for (let hand = 1; hand <= MAX_FRET - BOX + 1; hand++) {
    const placed = slices.map((s) => inBox(s.map((n) => ({ shown: n.midi, own: model.notes[n.index].midi })), hand, by > 0));
    if (placed.some((p) => p === null)) continue;
    const strings = placed.map((p) => p!.strings);
    const moved = height(slices.flatMap((s, i) => s.map((n, j) => n.midi - OPEN[strings[i][j]]))) - now;
    const strain = placed.reduce((a, p) => a + p!.cost, 0) / notes.length;
    if (moved * by < 0.75 || strain > 1.5) continue;
    const cost = strain * 6 + Math.abs(moved);
    if (!best || cost < best.cost) best = { cost, strings };
  }
  if (!best) return null;
  const at = new Map<number, number>();
  slices.forEach((s, i) => s.forEach((n, j) => at.set(n.index, best!.strings[i][j])));
  return {
    ...model,
    notes: model.notes.map((n, i) => {
      const string = at.get(i);
      return string === undefined || string === n.string ? n : { ...n, string, fret: n.midi - OPEN[string], leftFinger: undefined, technique: null, moved: true };
    }),
  };
}
