/**
 * Theory Toolkit (Chords page): turns a key from keys.ts into playable notes —
 * the scale on a staff and a piano, the seven chords of the key, and common progressions.
 */

import { CIRCLE_OF_FIFTHS_MAJOR, MAJOR_KEYS, getKeyDefinition, type KeyDefinition } from "./keys";

export type Mode = "major" | "minor";

const LETTERS = ["C", "D", "E", "F", "G", "A", "B"];
const LETTER_PC = [0, 2, 4, 5, 7, 9, 11];

/** "F#" → "F♯", "Bb" → "B♭" for display. */
export const pretty = (name: string) => name.replace(/#/g, "♯").replace(/(?<=[A-G])b/g, "♭");

/** Key on the circle: index 0 = C (or A minor), clockwise by fifths. */
export function keyAt(index: number, mode: Mode): KeyDefinition {
  const major = MAJOR_KEYS[CIRCLE_OF_FIFTHS_MAJOR[index]];
  return mode === "major" ? major : getKeyDefinition(major.relativeKey.replace(/m$/, ""), "minor")!;
}

/** Ring labels: outer major keys, inner their relative minors. */
export const CIRCLE = CIRCLE_OF_FIFTHS_MAJOR.map((t) => ({ major: pretty(t), minor: pretty(MAJOR_KEYS[t].relativeKey) }));

/** Wheel turned by `deg` (clockwise) → the circle index sitting at the top. */
export const indexAtTop = (deg: number) => (((Math.round(-deg / 30) % 12) + 12) % 12);

/** Rotation that brings `index` to the top with the shortest turn from `deg` (never spins the long way round). */
export function rotationFor(index: number, deg: number): number {
  const turn = ((((-index * 30 - deg) % 360) + 540) % 360) - 180;
  return Math.round(deg + turn);
}

/** One-line summary, e.g. "1 flat: B♭" or "No sharps or flats". */
export function signature(key: KeyDefinition): string {
  const { count, type, alteredNotes } = key.accidentals;
  if (!count) return "No sharps or flats";
  return `${count} ${type === "♯" ? "sharp" : "flat"}${count > 1 ? "s" : ""}: ${alteredNotes.map(pretty).join(" ")}`;
}

export const relativeName = (key: KeyDefinition) =>
  key.mode === "major" ? `${pretty(key.relativeKey.replace(/m$/, ""))} minor` : `${pretty(key.relativeKey)} major`;
export const parallelName = (key: KeyDefinition) => `${pretty(key.tonic)} ${key.mode === "major" ? "minor" : "major"}`;
export const keyName = (key: KeyDefinition) => `${pretty(key.tonic)} ${key.mode}`;

function parse(name: string): { letter: number; alter: number } {
  const letter = LETTERS.indexOf(name[0]);
  let alter = 0;
  for (const ch of name.slice(1)) alter += ch === "♯" || ch === "#" ? 1 : ch === "♭" || ch === "b" ? -1 : 0;
  return { letter, alter };
}

export interface ScaleNote {
  name: string;
  midi: number;
  /** Diatonic staff position: octave * 7 + letter (C4 = 28). Keeps B♭ on the B line, not on A♯. */
  step: number;
  accidental: "" | "♯" | "♭" | "𝄪" | "𝄫";
}

/** Notes rising from `octave`, each letter above the last; one extra note repeats the first an octave up when `closeOctave`. */
export function spell(notes: string[], octave = 4, closeOctave = false): ScaleNote[] {
  const list = closeOctave ? [...notes, notes[0]] : notes;
  const out: ScaleNote[] = [];
  let oct = octave;
  let prevLetter = -1;
  for (const name of list) {
    const { letter, alter } = parse(name);
    if (prevLetter >= 0 && letter <= prevLetter) oct++;
    prevLetter = letter;
    const accidental = (["𝄫", "♭", "", "♯", "𝄪"] as const)[alter + 2];
    out.push({ name: pretty(name), midi: 12 * (oct + 1) + LETTER_PC[letter] + alter, step: oct * 7 + letter, accidental });
  }
  return out;
}

/** Chord notes in a comfortable middle range (root between F#3 and F4). */
export function chordMidis(notes: string[]): number[] {
  const root = parse(notes[0]);
  const rootPc = (LETTER_PC[root.letter] + root.alter + 12) % 12;
  return spell(notes, rootPc >= 6 ? 3 : 4).map((n) => n.midi);
}

export interface Progression {
  name: string;
  /** Scale degrees, 0 = I. */
  degrees: number[];
  sevenths?: boolean;
}

export const PROGRESSIONS: Record<Mode, Progression[]> = {
  major: [
    { name: "Pop", degrees: [0, 4, 5, 3] },
    { name: "Fifties", degrees: [0, 5, 3, 4] },
    { name: "Jazz ii–V–I", degrees: [1, 4, 0], sevenths: true },
    { name: "Primary chords", degrees: [0, 3, 4, 0] },
  ],
  minor: [
    { name: "Epic", degrees: [0, 5, 2, 6] },
    { name: "Sad pop", degrees: [0, 3, 6, 2] },
    { name: "Minor ii–v–i", degrees: [1, 4, 0], sevenths: true },
    { name: "Primary chords", degrees: [0, 3, 4, 0] },
  ],
};

export function progressionChords(key: KeyDefinition, p: Progression) {
  const set = p.sevenths ? key.diatonicSevenths : key.diatonicTriads;
  return p.degrees.map((d) => set[d]);
}
