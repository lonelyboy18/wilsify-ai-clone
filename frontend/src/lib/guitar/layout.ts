/** Where everything stands along a scrolling TAB: time runs from left to right, and stretches where notes come too fast to be read. */
import { TOGETHER_S, type PlayedNote } from "./fretting";

/** A bar line this close to a note is that note's bar line: it stands just before the number, not on it. */
const ON_THE_BAR_S = 0.09;
/** Half a character of a fret number or note name, the free space around it, and the space a bar line takes. */
const CHAR_HALF = 4.6;
const AIR = 4;
const BAR_ROOM = 12;
const CHORD_CHAR = 8.2;
const CHORD_AIR = 10;

export interface TabLayout {
  /** Seconds in the recording → pixels from the left. Never runs backwards. */
  x: (t: number) => number;
  /** Start of the column a note stands in, by its index in the model. */
  column: Map<number, number>;
  bars: number[];
  width: number;
}

interface Item {
  t: number;
  half: number;
  note?: number[];
  chord?: number;
  bar?: boolean;
}

/**
 * @param notes in time order @param text what is written for a note @param chords start and drawn text of every chord name
 * @param bars seconds where bars start @param pps pixels per second where there is room
 */
export function layoutTab(notes: PlayedNote[], text: (n: PlayedNote) => string, chords: { start: number; text: string }[], bars: number[], length: number, pps: number): TabLayout {
  const columns: Item[] = [];
  for (const n of notes) {
    const last = columns[columns.length - 1];
    const half = text(n).length * CHAR_HALF + AIR;
    if (last && n.start - last.t <= TOGETHER_S) {
      last.note!.push(n.index);
      last.half = Math.max(last.half, half);
    } else columns.push({ t: n.start, half, note: [n.index] });
  }
  const items: Item[] = [...columns, ...chords.map((c) => ({ t: c.start, half: 0, chord: c.text.length * CHORD_CHAR + CHORD_AIR }))];
  const barOf = new Set<Item>();
  let k = 0;
  for (const b of bars) {
    while (k < columns.length && columns[k].t < b - ON_THE_BAR_S) k++;
    if (k < columns.length && Math.abs(columns[k].t - b) <= ON_THE_BAR_S) barOf.add(columns[k]);
    else items.push({ t: b, half: BAR_ROOM / 2, bar: true });
  }
  items.sort((a, b) => a.t - b.t);

  const ts: number[] = [0];
  const xs: number[] = [0];
  const column = new Map<number, number>();
  const barX: number[] = [];
  let [at, x] = [0, 0];
  let lastMark = { x: -Infinity, half: 0 };
  let lastChord = { x: -Infinity, wide: 0 };
  for (const it of items) {
    const t = Math.max(it.t, at);
    let next = x + (t - at) * pps;
    const before = barOf.has(it) ? BAR_ROOM : 0;
    if (it.half) next = Math.max(next, lastMark.x + lastMark.half + it.half + before);
    if (it.chord !== undefined) next = Math.max(next, lastChord.x + lastChord.wide);
    [at, x] = [t, next];
    ts.push(t);
    xs.push(x);
    if (it.half) lastMark = { x, half: it.half };
    if (it.chord !== undefined) lastChord = { x, wide: it.chord };
    if (it.note) for (const i of it.note) column.set(i, x);
    if (before) barX.push(x - it.half - BAR_ROOM / 2 + 1);
    else if (it.bar) barX.push(x);
  }
  const toX = (t: number) => {
    let [lo, hi] = [0, ts.length - 1];
    if (t >= ts[hi]) return xs[hi] + (t - ts[hi]) * pps;
    while (hi - lo > 1) {
      const mid = (lo + hi) >> 1;
      if (ts[mid] <= t) lo = mid;
      else hi = mid;
    }
    const span = ts[hi] - ts[lo];
    return span > 0 ? xs[lo] + ((t - ts[lo]) / span) * (xs[hi] - xs[lo]) : xs[hi];
  };
  return { x: toX, column, bars: barX, width: Math.max(toX(length), x) };
}
